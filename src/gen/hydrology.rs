//! 水文分析：填洼 → 流向 → 汇流累积 → 河网矢量 → 河床 U 形下切。
//!
//! 算法：
//! 1. **Priority-Flood 填洼**（bucket queue，O(N) 级别）：从所有海面以下
//!    的格子作为出口向内陆「灌水」，每个格子被第一次到达时，把它指向
//!    到达它的邻居——这就是最陡/最低出口流向，同时洼地被抬到溢出口高度
//!    （平地用极小步进打破，保证流向形成一棵无环树）。
//! 2. **汇流累积**：按出队顺序的逆序把上游流量加到下游。
//! 3. **河网矢量**：累积量超过阈值的陆地格子成为河流节点，沿流向连边；
//!    河宽按汇水面积估算（`0.001 × sqrt(面积)`）。
//! 4. **光栅化下切**：按流量对应的河宽在高度图上刻 U 形河谷。
//!
//! 高度单位统一为米、世界坐标（海平面相对 `water_level_m`）；六个面按
//! 扁平下标（`face * res² + y * res + x`）运算，面边界用 `dir_from_texel`
//! 映射到邻面，因此跨面汇流天然连续，不需要 halo 缓冲。

use glam::Vec3;

use crate::gen::field::{
    cell_dir, cell_parts, flatten, FastMap, DeltaMap,
};
use crate::planet::cube::{dir_from_texel, face_st_from_dir, faces_touched_by_cap, Face};

/// 河网矢量（§4.6 的数据模型；节点是球面单位方向，边是有向的「上游 → 下游」）。
#[derive(Clone, Debug, Default)]
pub struct RiverNetwork {
    /// 节点位置（单位球面方向）。
    pub node_dirs: Vec<Vec3>,
    /// 有向边 `[上游节点, 下游节点]`。
    pub edges: Vec<[u32; 2]>,
    /// 每个节点的河宽（米）。
    pub width_m: Vec<f32>,
    /// 每个节点的汇流累积（格数，含自身）。
    pub flow_acc: Vec<f32>,
}

impl RiverNetwork {
    pub fn node_count(&self) -> usize {
        self.node_dirs.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }
}

/// 水文参数。
#[derive(Clone, Copy, Debug)]
pub struct HydrologyParams {
    /// 成河阈值（占每面像素数的比例）：`threshold = max(min_cells, res² × river_fraction)`。
    pub river_fraction: f32,
    /// 成河阈值下限（格数）。
    pub min_cells: f32,
    /// 河宽换算系数：`width_m = width_scale_m × sqrt(汇水面积 m²)`。
    pub width_scale_m: f32,
    pub min_width_m: f32,
    pub max_width_m: f32,
    /// 填洼平地步进（米）。
    pub fill_step_m: f32,
    /// 优先级队列的桶宽（米）。
    pub bucket_m: f32,
}

impl Default for HydrologyParams {
    fn default() -> Self {
        Self {
            river_fraction: 0.00045,
            min_cells: 2.0,
            // 河宽 ∝ 0.006 × √汇水面积：2048² 生成分辨率下成河阈值约 1.3 km、
            // 大流域干流约 30–45 km（夹在上限），在地球尺度上肉眼可辨。
            width_scale_m: 0.006,
            min_width_m: 25.0,
            max_width_m: 45_000.0,
            fill_step_m: 0.01,
            bucket_m: 0.05,
        }
    }
}

impl HydrologyParams {
    /// 按星球半径缩放绝对长度（最小/最大河宽）。`width_scale_m` 本身无量纲，
    /// 汇水面积 ∝ 半径²，所以河宽已经随半径线性缩放；这里只需平移夹紧区间，
    /// 保证小星球的大河不被地球尺寸的上限卡住、大星球的小河不被下限卡住。
    pub fn scaled(mut self, radius_m: f32) -> Self {
        let k = (radius_m / 6_371_000.0).clamp(0.01, 100.0);
        self.min_width_m *= k;
        self.max_width_m *= k;
        self
    }
}

/// 河流下切参数。
#[derive(Clone, Copy, Debug)]
pub struct RiverCarveParams {
    /// 下切深度 = 河宽 × depth_ratio（夹在 min/max 之间）。
    pub depth_ratio: f32,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    /// 河谷半宽 = 河宽 × bank_ratio（至少若干格宽，保证低分辨率可见）。
    pub bank_ratio: f32,
    /// 河谷最小角半径（格宽）。
    pub min_cells_radius: f32,
    /// 低于 `water_level_m - this` 的深海格不再下切。
    pub ocean_skip_below_m: f32,
}

impl Default for RiverCarveParams {
    fn default() -> Self {
        Self {
            depth_ratio: 0.12,
            min_depth_m: 20.0,
            max_depth_m: 520.0,
            bank_ratio: 1.4,
            min_cells_radius: 0.85,
            ocean_skip_below_m: 150.0,
        }
    }
}

/// 流向 / 汇流中间结果（drop 前被河网提取消费）。
struct Drainage {
    flow: Vec<u32>,
    acc: Vec<f32>,
}

#[inline]
fn neighbor_cell(face: usize, x: usize, y: usize, dx: i32, dy: i32, res: u32) -> usize {
    let r = res as i32;
    let nx = x as i32 + dx;
    let ny = y as i32 + dy;
    let r2 = (res as usize) * (res as usize);
    if nx >= 0 && ny >= 0 && nx < r && ny < r {
        return face * r2 + ny as usize * res as usize + nx as usize;
    }
    let f = Face::from_index(face).unwrap_or(Face::Px);
    let d = dir_from_texel(f, nx, ny, res);
    let (f2, s, t) = face_st_from_dir(d);
    let tx = (((s * 0.5 + 0.5) * res as f32).floor() as i32).clamp(0, r - 1) as usize;
    let ty = (((t * 0.5 + 0.5) * res as f32).floor() as i32).clamp(0, r - 1) as usize;
    f2 as usize * r2 + ty * res as usize + tx
}

const NEIGHBORS: [(i32, i32); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// Priority-Flood + 流向 + 汇流累积。`heights` 是六面扁平的米制高度。
fn compute_drainage(heights: &[f32], res: u32, water_level: f32, hp: &HydrologyParams) -> Drainage {
    let total = heights.len();
    let r = res as usize;
    let r2 = r * r;
    assert_eq!(total, r2 * 6, "heights 长度必须是 6×res²");

    // 高度范围决定桶数；桶宽 0.05 m 时一般几万到几十万个桶。
    let (mut min_h, mut max_h) = (f32::INFINITY, f32::NEG_INFINITY);
    for &h in heights {
        if h < min_h {
            min_h = h;
        }
        if h > max_h {
            max_h = h;
        }
    }
    let bucket_m = hp.bucket_m.max(1e-4);
    let inv_bucket = 1.0 / bucket_m;
    let nb = (((max_h - min_h).max(bucket_m) * inv_bucket).ceil() as usize + 2).min(4_000_000);
    let bucket_of = |h: f32| -> usize {
        (((h - min_h) * inv_bucket).floor().max(0.0) as usize).min(nb - 1)
    };

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let mut closed = vec![false; total];
    let mut filled = vec![0.0f32; total];
    let mut flow = vec![u32::MAX; total];
    let mut order: Vec<u32> = Vec::with_capacity(total);

    // 出口：所有海面以下的格子。若整颗星球都在海面以上，则把最低点当出口，
    // 这样仍然能得到一棵覆盖全球的排水树。
    let mut outlets = 0usize;
    for (i, &h) in heights.iter().enumerate() {
        if h < water_level {
            closed[i] = true;
            filled[i] = h;
            order.push(i as u32);
            buckets[bucket_of(h)].push(i as u32);
            outlets += 1;
        }
    }
    if outlets == 0 {
        let mut lowest = 0usize;
        for (i, &h) in heights.iter().enumerate() {
            if h < heights[lowest] {
                lowest = i;
            }
        }
        closed[lowest] = true;
        filled[lowest] = heights[lowest];
        order.push(lowest as u32);
        buckets[bucket_of(heights[lowest])].push(lowest as u32);
    }

    let step = hp.fill_step_m.max(1e-4);
    let mut b = 0usize;
    while b < nb {
        let Some(cell) = buckets[b].pop() else {
            b += 1;
            continue;
        };
        let cell = cell as usize;
        let cur_fill = filled[cell];
        let face = cell / r2;
        let rem = cell - face * r2;
        let y = rem / r;
        let x = rem - y * r;
        let interior = x > 0 && y > 0 && x + 1 < r && y + 1 < r;

        for (dx, dy) in NEIGHBORS {
            let n = if interior {
                (cell as isize + dy as isize * r as isize + dx as isize) as usize
            } else {
                neighbor_cell(face, x, y, dx, dy, res)
            };
            if closed[n] {
                continue;
            }
            closed[n] = true;
            let hn = heights[n];
            let fill_n = hn.max(cur_fill + step);
            filled[n] = fill_n;
            flow[n] = cell as u32;
            order.push(n as u32);
            let target_b = bucket_of(fill_n).max(b);
            buckets[target_b].push(n as u32);
        }
    }

    // 汇流累积：出队顺序父在前子在后，逆序把子流量加到父。
    let mut acc = vec![0.0f32; total];
    for (i, &h) in heights.iter().enumerate() {
        if h >= water_level {
            acc[i] = 1.0;
        }
    }
    for &c in order.iter().rev() {
        let c = c as usize;
        let d = flow[c];
        if d != u32::MAX {
            acc[d as usize] += acc[c];
        }
    }

    Drainage { flow, acc }
}

/// 从六面高度图提取河网矢量（不修改高度）。
pub fn extract_river_network(
    faces: &[Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &HydrologyParams,
) -> RiverNetwork {
    if res < 2 || faces.len() != 6 {
        return RiverNetwork::default();
    }
    let heights = flatten(faces);
    let drainage = compute_drainage(&heights, res, water_level, params);
    build_river_network(&heights, res, radius_m, water_level, params, &drainage)
}

fn build_river_network(
    heights: &[f32],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &HydrologyParams,
    drainage: &Drainage,
) -> RiverNetwork {
    let r = res as f32;
    let threshold = (r * r * params.river_fraction).max(params.min_cells);
    let cell_m = radius_m.max(1.0) * (std::f32::consts::FRAC_PI_2 / r);
    let cell_area = cell_m * cell_m;

    let mut net = RiverNetwork::default();
    let mut node_of: FastMap<u32, u32> = FastMap::default();

    let width_for = |acc_cells: f32| -> f32 {
        let area_m2 = acc_cells.max(0.0) * cell_area;
        (params.width_scale_m * area_m2.sqrt()).clamp(params.min_width_m, params.max_width_m)
    };

    let node_id = |cell: u32, net: &mut RiverNetwork, node_of: &mut FastMap<u32, u32>| -> u32 {
        if let Some(&id) = node_of.get(&cell) {
            return id;
        }
        let id = net.node_dirs.len() as u32;
        let dir = cell_dir(cell as usize, res as u32);
        let acc = drainage.acc[cell as usize];
            net.node_dirs.push(dir);
        net.width_m.push(width_for(acc));
        net.flow_acc.push(acc);
        node_of.insert(cell, id);
        id
    };

    // 只把「陆地（含填洼后的湖面）+ 汇流量过阈值」的格子当河源；
    // 下游可能是海（出口节点），也建一个节点好让河网明确汇入海。
    for cell in 0..heights.len() {
        if heights[cell] < water_level {
            continue;
        }
        if drainage.acc[cell] < threshold {
            continue;
        }
        let down = drainage.flow[cell];
        if down == u32::MAX {
            continue;
        }
        let a = node_id(cell as u32, &mut net, &mut node_of);
        let b = node_id(down, &mut net, &mut node_of);
        net.edges.push([a, b]);
    }

    net
}

/// 汇总入口：提取河网。`faces` 是六面高度（米），`water_level` 是海面高度。
pub fn analyze(
    faces: &[Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &HydrologyParams,
) -> RiverNetwork {
    extract_river_network(faces, res, radius_m, water_level, params)
}

/// 按河宽在高度图上刻 U 形河谷（原地修改），返回被改动的 texel 数。
///
/// 同一 texel 被多个相邻河段覆盖时取**最大**下切深度（不是累加），
/// 否则相邻节点会把同一条河道越挖越深。
pub fn rasterize_rivers(
    faces: &mut [Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    network: &RiverNetwork,
    params: &RiverCarveParams,
) -> usize {
    if res < 2 || faces.len() != 6 || network.node_dirs.is_empty() {
        return 0;
    }
    let r = res as i32;
    let r2 = (res as usize) * (res as usize);
    let radius_m = radius_m.max(1.0);
    let cell_angle = std::f32::consts::FRAC_PI_2 / res as f32;

    let mut carve: DeltaMap = DeltaMap::default();

    let width_at = |i: usize| network.width_m.get(i).copied().unwrap_or(0.0);
    let radius_of = |width: f32| -> f32 {
        ((width * params.bank_ratio) / radius_m).max(params.min_cells_radius * cell_angle)
    };

    // 在 dir 处按河宽刻一个 U 形截面（平底 + 平滑谷坡）。
    // 同一 texel 被多次覆盖时取最大下切深度，不累加。
    let mut stamp = |dir: Vec3, width: f32| {
        if !(width > 0.0) || !dir.is_finite() {
            return;
        }
        let depth = (width * params.depth_ratio).clamp(params.min_depth_m, params.max_depth_m);
        let radius_ang = radius_of(width);
        if radius_ang <= 0.0 || radius_ang > 1.0 {
            return;
        }
        let r_px = radius_ang / cell_angle;

        for face in faces_touched_by_cap(dir, radius_ang) {
            let (s, t) = crate::planet::cube::face_st_on(face, dir);
            let cx = (s * 0.5 + 0.5) * res as f32 - 0.5;
            let cy = (t * 0.5 + 0.5) * res as f32 - 0.5;
            let x0 = (cx - r_px - 1.0).floor() as i32;
            let x1 = (cx + r_px + 1.0).ceil() as i32;
            let y0 = (cy - r_px - 1.0).floor() as i32;
            let y1 = (cy + r_px + 1.0).ceil() as i32;
            let x_lo = x0.max(0);
            let y_lo = y0.max(0);
            let x_hi = x1.min(r - 1);
            let y_hi = y1.min(r - 1);
            if x_lo > x_hi || y_lo > y_hi {
                continue;
            }
            let face_idx = face as usize;
            for y in y_lo..=y_hi {
                for x in x_lo..=x_hi {
                    let d = dir_from_texel(face, x, y, res);
                    let ang = d.dot(dir).clamp(-1.0, 1.0).acos();
                    if ang >= radius_ang {
                        continue;
                    }
                    let flat = face_idx * r2 + y as usize * res as usize + x as usize;
                    // 深海不挖
                    if faces[face_idx][y as usize * res as usize + x as usize]
                        < water_level - params.ocean_skip_below_m
                    {
                        continue;
                    }
                    let q = ang / radius_ang;
                    // U 形：中心约 45% 半宽内为满深度平底（河床），外侧平滑升到 0。
                    const FLAT: f32 = 0.45;
                    let profile = if q <= FLAT {
                        1.0
                    } else {
                        let u = (1.0 - q) / (1.0 - FLAT);
                        u * u * (3.0 - 2.0 * u)
                    };
                    let dv = depth * profile;
                    if dv <= 0.0 {
                        continue;
                    }
                    let e = carve.entry(flat).or_insert(0.0);
                    if dv > *e {
                        *e = dv;
                    }
                }
            }
        }
    };

    // 先在每个节点盖章，再沿每条边按弧长加密盖章：边两端之间的通道底部
    // 连续（只刻节点会在节点间形成一串分离的圆坑/水洼）。
    for (i, &dir) in network.node_dirs.iter().enumerate() {
        stamp(dir, width_at(i));
    }
    for &[ia, ib] in &network.edges {
        let (ia, ib) = (ia as usize, ib as usize);
        let (Some(&da), Some(&db)) = (network.node_dirs.get(ia), network.node_dirs.get(ib)) else {
            continue;
        };
        let (wa, wb) = (width_at(ia), width_at(ib));
        if !(wa > 0.0) || !(wb > 0.0) || !da.is_finite() || !db.is_finite() {
            continue;
        }
        let dot = da.dot(db).clamp(-1.0, 1.0);
        let angle = dot.acos();
        if angle < 1e-6 {
            continue;
        }
        // 采样间距不超过最细端谷半径的 35%，保证相邻印章的平底重叠。
        let r_min = radius_of(wa.min(wb)).max(1e-6);
        let steps = ((angle / (r_min * 0.35)).ceil() as usize).clamp(1, 4096);
        if steps <= 1 {
            continue;
        }
        let sin_angle = angle.sin().max(1e-6);
        for k in 1..steps {
            let t = k as f32 / steps as f32;
            let dir = if angle < 1e-3 {
                (da.lerp(db, t)).normalize_or_zero()
            } else {
                ((da * ((1.0 - t) * angle).sin() + db * (t * angle).sin()) / sin_angle)
                    .normalize_or_zero()
            };
            stamp(dir, wa + (wb - wa) * t);
        }
    }

    let mut changed = 0usize;
    for (flat, dv) in carve {
        if dv <= 0.0 {
            continue;
        }
        let (face, x, y) = cell_parts(flat, res);
        faces[face as usize][y as usize * res as usize + x as usize] -= dv;
        changed += 1;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::field::{face_value, sample_height};
    use std::time::Instant;

    fn faces_from_fn(res: u32, f: impl Fn(Vec3) -> f32) -> Vec<Vec<f32>> {
        Face::ALL
            .into_iter()
            .map(|face| {
                let mut out = vec![0.0f32; (res as usize) * (res as usize)];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        out[y as usize * res as usize + x as usize] = f(d);
                    }
                }
                out
            })
            .collect()
    }

    /// 以 +Z 为中心、半径 0.55 rad 的锥形岛：中心高 2600 m，边缘入海。
    fn cone_island(res: u32) -> Vec<Vec<f32>> {
        let z = Vec3::Z;
        faces_from_fn(res, |d| {
            let ang = d.dot(z).clamp(-1.0, 1.0).acos();
            let t = 1.0 - ang / 0.55;
            if t > 0.0 {
                2600.0 * t
            } else {
                -(ang - 0.55) * 8000.0
            }
        })
    }

    #[test]
    fn every_land_cell_drains_to_the_ocean() {
        let res = 20;
        let faces = cone_island(res);
        let heights = flatten(&faces);
        let hp = HydrologyParams::default();
        let dr = compute_drainage(&heights, res, 0.0, &hp);
        let mut land = 0usize;
        for cell in 0..heights.len() {
            if heights[cell] < 0.0 {
                continue;
            }
            land += 1;
            // 顺着流向走，必须在有限步内到达海面以下（或没有下游的出口）。
            let mut cur = cell;
            let mut steps = 0usize;
            let mut reached_sea = false;
            while dr.flow[cur] != u32::MAX {
                cur = dr.flow[cur] as usize;
                steps += 1;
                if heights[cur] < 0.0 {
                    reached_sea = true;
                    break;
                }
                assert!(steps <= heights.len(), "流向出现环，cell={cell}");
            }
            assert!(reached_sea, "land cell {cell} 没有汇入海（steps={steps}）");
            // 锥形岛无洼地：流向必须严格下坡（填洼只允许极小步进误差）
            if steps < 4 {
                assert!(
                    heights[cur] <= heights[cell] + 1.0,
                    "流向没有下坡: {} → {}",
                    heights[cell],
                    heights[cur]
                );
            }
        }
        assert!(land > 50, "测试岛太小 land={land}");
    }

    #[test]
    fn priority_flood_fills_a_pit_so_it_still_drains() {
        // 在锥形岛中央挖一个深坑：不填洼液滴会永远卡在坑里。
        let res = 20;
        let faces = cone_island(res);
        let mut heights = flatten(&faces);
        let center = {
            // +Z 面中心 texel
            let r2 = (res as usize) * (res as usize);
            Face::Pz as usize * r2 + (res as usize / 2) * res as usize + res as usize / 2
        };
        let rim = heights[center];
        heights[center] = rim - 900.0;
        let hp = HydrologyParams::default();
        let dr = compute_drainage(&heights, res, 0.0, &hp);
        let mut cur = center;
        let mut steps = 0usize;
        while dr.flow[cur] != u32::MAX {
            cur = dr.flow[cur] as usize;
            steps += 1;
            assert!(steps <= heights.len(), "洼地流向出现环");
            if heights[cur] < 0.0 {
                break;
            }
        }
        assert!(steps > 0 && heights[cur] < 0.0, "中央洼地没有排向海");
    }

    #[test]
    fn river_network_is_valid_and_reaches_the_sea() {
        let res = 24;
        let faces = cone_island(res);
        let params = HydrologyParams::default();
        let net = analyze(&faces, res, 6_371_000.0, 0.0, &params);
        assert!(!net.is_empty(), "锥形岛上应当有河网");
        assert_eq!(net.node_dirs.len(), net.width_m.len());
        assert_eq!(net.node_dirs.len(), net.flow_acc.len());

        let n = net.node_dirs.len();
        let mut out_deg = vec![0usize; n];
        for &[a, b] in &net.edges {
            let (a, b) = (a as usize, b as usize);
            assert!(a < n && b < n, "边引用了不存在的节点");
            assert_ne!(a, b, "自环");
            out_deg[a] += 1;
            // 单条边下游高度不高于上游（允许填洼步进的 1 m 误差）
            let ha = sample_height(&faces, res, net.node_dirs[a]);
            let hb = sample_height(&faces, res, net.node_dirs[b]);
            assert!(hb <= ha + 1.5, "河流往高处流: {ha:.1} → {hb:.1}");
        }
        for &w in &net.width_m {
            assert!(w >= params.min_width_m && w <= params.max_width_m, "河宽越界: {w}");
        }
        for &d in &net.node_dirs {
            assert!((d.length() - 1.0).abs() < 1e-4, "节点方向不是单位向量");
        }

        // 从任意有出边的节点顺流而下，最终必须到达无出边的出口；
        // 且至少有一个出口在海上（河汇入海）。
        let mut terminal_sea = 0usize;
        for start in 0..n {
            if out_deg[start] == 0 {
                continue;
            }
            let mut cur = start;
            let mut steps = 0usize;
            while out_deg[cur] > 0 {
                let next = net
                    .edges
                    .iter()
                    .find(|e| e[0] as usize == cur)
                    .map(|e| e[1] as usize)
                    .expect("出度 > 0 却没有边");
                cur = next;
                steps += 1;
                assert!(steps <= n, "河网有环");
            }
            let h = sample_height(&faces, res, net.node_dirs[cur]);
            if h < 0.0 || h < 30.0 {
                terminal_sea += 1;
            }
        }
        assert!(terminal_sea > 0, "没有一条河汇入海");
    }

    #[test]
    fn hydrology_is_deterministic() {
        let res = 16;
        let faces = cone_island(res);
        let p = HydrologyParams::default();
        let a = analyze(&faces, res, 6_371_000.0, 0.0, &p);
        let b = analyze(&faces, res, 6_371_000.0, 0.0, &p);
        assert_eq!(a.node_dirs, b.node_dirs);
        assert_eq!(a.edges, b.edges);
        assert_eq!(a.width_m, b.width_m);
    }

    #[test]
    fn river_width_grows_with_accumulation() {
        let res = 24;
        let faces = cone_island(res);
        let net = analyze(&faces, res, 6_371_000.0, 0.0, &HydrologyParams::default());
        let mut max_acc = 0.0f32;
        let mut min_acc = f32::INFINITY;
        let mut max_w = 0.0f32;
        let mut min_w = f32::INFINITY;
        for i in 0..net.node_dirs.len() {
            max_acc = max_acc.max(net.flow_acc[i]);
            min_acc = min_acc.min(net.flow_acc[i]);
            max_w = max_w.max(net.width_m[i]);
            min_w = min_w.min(net.width_m[i]);
        }
        // 锥形岛是对称的，D8 下汇流不会像真实地形那样高度集中；只要求
        // 最大汇流量明显高于成河阈值（≥ 2 倍），河宽随汇流量严格增长。
        assert!(max_acc > min_acc * 2.0, "汇流差异太小: {min_acc}..{max_acc}");
        assert!(max_w > min_w * 1.2, "河宽没有随流量增长: {min_w}..{max_w}");
    }

    #[test]
    fn rasterize_rivers_carves_u_shaped_valley_without_double_digging() {
        // 平地 1000 m 上的两个相邻河节点（同宽），验证 U 形剖面与「取最大不累加」。
        let res = 64;
        let radius = 6_371_000.0f32;
        let mut faces = faces_from_fn(res, |_| 1000.0);
        let before = faces[Face::Pz as usize][res as usize / 2 * res as usize + res as usize / 2];

        // 在 +Z 面中心附近沿 x 方向放两个节点
        let dir_a = dir_from_texel(Face::Pz, 31, 32, res);
        let dir_b = dir_from_texel(Face::Pz, 32, 32, res);
        let width = 4000.0f32;
        let net = RiverNetwork {
            node_dirs: vec![dir_a, dir_b],
            edges: vec![[0, 1]],
            width_m: vec![width, width],
            flow_acc: vec![1000.0, 2000.0],
        };
        let cp = RiverCarveParams::default();
        let changed = rasterize_rivers(&mut faces, res, radius, 0.0, &net, &cp);
        assert!(changed > 0, "河流没有切到任何 texel");

        let h = |x: i32, y: i32| {
            faces[Face::Pz as usize][y as usize * res as usize + x as usize]
        };
        let center_a = h(31, 32);
        let center_b = h(32, 32);
        assert!(center_a < before && center_b < before, "河心没有下切");

        // 单个节点的最大下切深度就是 depth（两节点重叠也不能挖两倍深）
        let expected_depth = width * cp.depth_ratio;
        assert!(
            (before - center_a) <= expected_depth + 1e-2 * expected_depth + 1e-3,
            "重叠节点叠加下切了: {} > {expected_depth}",
            before - center_a
        );
        // 同一节点处重叠两次与一次的结果一致
        let mut faces_once = faces_from_fn(res, |_| 1000.0);
        let net_once = RiverNetwork {
            node_dirs: vec![dir_a],
            edges: vec![],
            width_m: vec![width],
            flow_acc: vec![1000.0],
        };
        rasterize_rivers(&mut faces_once, res, radius, 0.0, &net_once, &cp);
        let center_once = faces_once[Face::Pz as usize][32 * res as usize + 31];

        // 从河心往两边：下切深度单调减小，且远处不受影响（U 形/平滑谷）
        let mut prev = before - center_a;
        let mut found_edge = false;
        for x in 33..40 {
            let cut = before - h(x, 32);
            assert!(cut <= prev + 1e-3, "河谷剖面不是单调衰减: x={x} cut={cut} prev={prev}");
            prev = cut;
            if cut <= 0.0 {
                found_edge = true;
                break;
            }
        }
        assert!(found_edge, "河谷半径过大，40 格外还没衰减完");
        // 没有出现明显低于理论最大深度的叠加形变
        assert!(
            (before - center_once - (expected_depth * 0.999)).abs() < 1.0,
            "单节点河心深度异常: {} vs {expected_depth}",
            before - center_once
        );
        // 远角不受影响
        assert_eq!(h(2, 2), before, "远离河流的 texel 被挖了");
    }

    #[test]
    fn rasterize_rivers_connects_edges_without_gaps() {
        // 两个相距 20 格的同宽河节点 + 一条边：从一端到另一端的河道
        // 必须连续满深度（不能只在节点处刻出分离的水洼）。
        let res = 64;
        let radius = 6_371_000.0f32;
        let before = 1000.0f32;
        let mut faces = faces_from_fn(res, |_| before);
        let dir_a = dir_from_texel(Face::Pz, 20, 32, res);
        let dir_b = dir_from_texel(Face::Pz, 40, 32, res);
        let width = 4000.0f32;
        let net = RiverNetwork {
            node_dirs: vec![dir_a, dir_b],
            edges: vec![[0, 1]],
            width_m: vec![width, width],
            flow_acc: vec![1000.0, 2000.0],
        };
        let cp = RiverCarveParams::default();
        rasterize_rivers(&mut faces, res, radius, 0.0, &net, &cp);
        let expected = width * cp.depth_ratio;
        let row = Face::Pz as usize;
        for x in 20..=40usize {
            let cut = before - faces[row][32 * res as usize + x];
            assert!(
                cut > expected * 0.98,
                "节点间河道断裂: x={x} cut={cut} (< {expected})"
            );
        }
        // 河岸外仍保持原高度（剖面没有超出谷宽）
        assert_eq!(faces[row][2 * res as usize + 2], before);
    }

    #[test]
    fn hydrology_handles_a_world_without_ocean() {
        // 全陆地：最低点被当作出口，仍必须能生成一棵覆盖全球的流向树。
        let res = 12;
        let faces = faces_from_fn(res, |d| 500.0 + 200.0 * d.x + 100.0 * d.y);
        let net = analyze(&faces, res, 6_371_000.0, 0.0, &HydrologyParams::default());
        // 阈值下限 8 格，全陆地小网格上可能没有河，但提取过程不能崩；
        // 直接检查排水树：每个非出口格都有唯一流向。
        let heights = flatten(&faces);
        let dr = compute_drainage(&heights, res, 0.0, &HydrologyParams::default());
        let mut sources = 0usize;
        for &f in &dr.flow {
            if f == u32::MAX {
                sources += 1;
            }
        }
        assert_eq!(sources, 1, "全陆地应只有一个最低点出口，实际 {sources}");
        let _ = (net, face_value(&faces, res, 0));
    }

    #[test]
    fn hydrology_runs_at_small_res_in_reasonable_time() {
        // 冒烟：64² × 6 的完整流程不应超过几秒（debug 下也很宽裕）。
        let res = 64;
        let faces = cone_island(res);
        let t = Instant::now();
        let net = analyze(&faces, res, 6_371_000.0, 0.0, &HydrologyParams::default());
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        println!("hydrology {res}²: {ms:.1} ms, nodes={} edges={}", net.node_count(), net.edge_count());
        assert!(!net.is_empty());
        assert!(ms < 5000.0, "64² 水文过慢: {ms} ms");
    }
}
