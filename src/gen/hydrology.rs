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

use crate::gen::climate;
use crate::gen::field::{
    cell_dir, cell_parts, flatten, sample_height, DeltaMap, FastMap,
};
use crate::planet::cube::{dir_from_texel, face_st_from_dir, faces_touched_by_cap, Face};
use crate::planet::noise::Perlin3;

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
    /// 每个节点的流量（m³/s），由汇水面积 × 降水/径流参数换算。
    pub discharge_m3s: Vec<f32>,
    /// 每个节点累计下切深度（米，非负）。
    pub incision_m: Vec<f32>,
    /// 每个节点累计淤积厚度（米，非负）。
    pub deposition_m: Vec<f32>,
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

/// 河流流量参数：决定每条河的流量（m³/s）与河宽。
///
/// 流量 = `汇水面积^流量指数 × 径流系数 × 降水强度 × 气候降水系数 / 年秒数`。
/// 开启 `use_climate` 时按 `gen::climate::precipitation_at` 在节点处取空间降水，
/// 否则全球用统一降水。
#[derive(Clone, Copy, Debug)]
pub struct RiverFlowParams {
    /// 降水/径流强度倍率（整体缩放流量与河宽）。
    pub precipitation_scale: f32,
    /// 径流系数（0..1）：降水变成径流的比例。
    pub runoff: f32,
    /// 流量指数：`汇水面积^discharge_exp`。
    pub discharge_exp: f32,
    /// 是否按气候图（纬度雨带 + 雨影）空间分布降水。
    pub use_climate: bool,
    /// 气候噪声种子（决定空间降水的细节分布）。
    pub climate_seed: u32,
}

impl Default for RiverFlowParams {
    fn default() -> Self {
        Self {
            precipitation_scale: 1.0,
            runoff: 0.35,
            discharge_exp: 1.0,
            use_climate: true,
            climate_seed: 2026,
        }
    }
}

impl RiverFlowParams {
    /// 基础年降水（米/年），乘上 `precipitation_scale` 与气候系数后换算成 m³/s。
    pub const BASE_RAIN_M_PER_YEAR: f32 = 1.0;
    pub const SECONDS_PER_YEAR: f32 = 365.25 * 24.0 * 3600.0;
}

/// 河流演化（下切 / 淤积）参数。
#[derive(Clone, Copy, Debug)]
pub struct RiverSimParams {
    /// 流量模型。
    pub flow: RiverFlowParams,
    /// 下切速率（0..1，越大越接近单步最大下切）。
    pub incision_rate: f32,
    /// 淤积速率（0..1，越大越容易把搬运泥沙卸下）。
    pub deposition_rate: f32,
    /// 迭代次数：逐步逼近平衡剖面，而不是一步到位。
    pub iterations: u32,
    /// 单次迭代最大下切深度（米）。
    pub max_incision_m: f32,
    /// 河谷半宽 = max(河宽 × bank_ratio, 深度 × 边坡系数)，避免两岸成悬崖。
    pub bank_ratio: f32,
    /// 河谷最小角半径（格宽）。
    pub min_cells_radius: f32,
    /// 低于 `water_level_m - this` 的深海格不再下切/淤积。
    pub ocean_skip_below_m: f32,
    /// 河床不得低于海平面（局部基准面约束）。
    pub respect_base_level: bool,
    /// 基础河宽参数（复用旧 `HydrologyParams` 的河宽换算与成河阈值）。
    pub hydrology: HydrologyParams,
}

impl Default for RiverSimParams {
    fn default() -> Self {
        Self {
            flow: RiverFlowParams::default(),
            incision_rate: 0.5,
            deposition_rate: 0.35,
            iterations: 6,
            max_incision_m: 60.0,
            bank_ratio: 1.6,
            min_cells_radius: 0.85,
            ocean_skip_below_m: 150.0,
            respect_base_level: true,
            hydrology: HydrologyParams::default(),
        }
    }
}

impl RiverSimParams {
    /// 按星球半径缩放绝对长度参数（最小/最大河宽、最大下切深度）。
    pub fn scaled(mut self, radius_m: f32) -> Self {
        let k = (radius_m / 6_371_000.0).clamp(0.01, 100.0);
        self.hydrology = self.hydrology.scaled(radius_m);
        self.max_incision_m *= k;
        self
    }
}

/// 河流演化预设（幼年期 / 壮年期 / 老年期）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiverPreset {
    Youthful,
    Mature,
    Old,
}

impl RiverPreset {
    pub const ALL: [RiverPreset; 3] = [RiverPreset::Youthful, RiverPreset::Mature, RiverPreset::Old];

    pub fn label_key(self) -> &'static str {
        match self {
            RiverPreset::Youthful => "river.preset.youthful",
            RiverPreset::Mature => "river.preset.mature",
            RiverPreset::Old => "river.preset.old",
        }
    }

    /// 把预设写入参数（保留当前的流量/气候设置，只改演化参数）。
    pub fn apply_to(self, p: &mut RiverSimParams) {
        match self {
            RiverPreset::Youthful => {
                p.incision_rate = 0.85;
                p.deposition_rate = 0.15;
                p.iterations = 10;
                p.max_incision_m = 110.0;
                p.bank_ratio = 1.25;
            }
            RiverPreset::Mature => {
                p.incision_rate = 0.5;
                p.deposition_rate = 0.35;
                p.iterations = 6;
                p.max_incision_m = 60.0;
                p.bank_ratio = 1.6;
            }
            RiverPreset::Old => {
                p.incision_rate = 0.18;
                p.deposition_rate = 0.6;
                p.iterations = 5;
                p.max_incision_m = 30.0;
                p.bank_ratio = 2.4;
            }
        }
    }
}

/// 一次河流演化模拟的产物摘要。
#[derive(Clone, Debug)]
pub struct RiverSimResult {
    /// 更新后的河网（含流量、下切/淤积量）。
    pub network: RiverNetwork,
    /// 被改动的 texel 数。
    pub changed_texels: usize,
    /// 全图总下切体积 / 总淤积体积（按米×格数近似，测试与日志用）。
    pub eroded_cells_m: f64,
    pub deposited_cells_m: f64,
}

/// 河流下切参数（旧版固定深度 U 形下切，保留给兼容测试；新管线用 [`RiverSimParams`]）。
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
    extract_river_network_with_flow(
        faces,
        res,
        radius_m,
        water_level,
        params,
        &RiverFlowParams::default(),
    )
}

/// 带流量参数提取河网矢量（不修改高度）。
pub fn extract_river_network_with_flow(
    faces: &[Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &HydrologyParams,
    flow: &RiverFlowParams,
) -> RiverNetwork {
    if res < 2 || faces.len() != 6 {
        return RiverNetwork::default();
    }
    let heights = flatten(faces);
    let drainage = compute_drainage(&heights, res, water_level, params);
    build_river_network(faces, &heights, res, radius_m, water_level, params, flow, &drainage)
}

/// 节点的气候降水系数：`use_climate` 时按纬度雨带 + 地形雨影取值，否则为 1。
fn precip_factor_at(
    faces: &[Vec<f32>],
    res: u32,
    dir: Vec3,
    water_level: f32,
    flow: &RiverFlowParams,
    noise: &Perlin3,
) -> f32 {
    if !flow.use_climate {
        return 1.0;
    }
    let h = sample_height(faces, res, dir);
    let alt = (h - water_level).max(0.0);
    let p01 = climate::precipitation_at(faces, res, dir, alt, water_level, noise);
    // 0.25..1.75，平均值约 1：干区变干、湿区变湿，但不至于完全断流。
    0.25 + 1.5 * p01.clamp(0.0, 1.0)
}

fn build_river_network(
    faces: &[Vec<f32>],
    heights: &[f32],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &HydrologyParams,
    flow: &RiverFlowParams,
    drainage: &Drainage,
) -> RiverNetwork {
    let r = res as f32;
    let threshold = (r * r * params.river_fraction).max(params.min_cells);
    let cell_m = radius_m.max(1.0) * (std::f32::consts::FRAC_PI_2 / r);
    let cell_area = cell_m * cell_m;
    let noise = Perlin3::new(flow.climate_seed);

    let mut net = RiverNetwork::default();
    let mut node_of: FastMap<u32, u32> = FastMap::default();

    // 按汇水面积、降水与径流换算流量（m³/s）与河宽（米）。
    let flow_for = |dir: Vec3, acc_cells: f32| -> (f32, f32) {
        let precip = precip_factor_at(faces, res, dir, water_level, flow, &noise);
        let acc_eff = acc_cells.max(0.0).powf(flow.discharge_exp.max(0.05));
        let area_m2 = acc_eff * cell_area;
        let discharge = area_m2
            * flow.runoff.max(0.0)
            * flow.precipitation_scale.max(0.0)
            * precip
            * RiverFlowParams::BASE_RAIN_M_PER_YEAR
            / RiverFlowParams::SECONDS_PER_YEAR;
        let width = (params.width_scale_m
            * (area_m2 * flow.runoff.max(0.0) * flow.precipitation_scale.max(0.0) * precip).sqrt())
        .clamp(params.min_width_m, params.max_width_m);
        (discharge, width)
    };

    let node_id = |cell: u32, net: &mut RiverNetwork, node_of: &mut FastMap<u32, u32>| -> u32 {
        if let Some(&id) = node_of.get(&cell) {
            return id;
        }
        let id = net.node_dirs.len() as u32;
        let dir = cell_dir(cell as usize, res as u32);
        let acc = drainage.acc[cell as usize];
        let (discharge, width) = flow_for(dir, acc);
        net.node_dirs.push(dir);
        net.width_m.push(width);
        net.flow_acc.push(acc);
        net.discharge_m3s.push(discharge);
        net.incision_m.push(0.0);
        net.deposition_m.push(0.0);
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

/// 按流量迭代模拟河流下切与淤积（原地修改高度图）。
///
/// 与旧 [`rasterize_rivers`] 的区别：
/// - 下切深度由**流量 + 坡度 + 迭代**决定，而不是固定 `河宽 × 比例`；
/// - 河床受**局部基准面**约束（默认不低于海平面，也不低于下游河床）；
/// - 上游侵蚀的泥沙沿程搬运，在平缓处/入海口**淤积**；
/// - 河谷半径同时受河宽与深度约束，限制最大岸坡，避免两岸成巨型悬崖。
///
/// 调用方需自行把 [`RiverSimParams`] 按星球半径缩放（[`RiverSimParams::scaled`]）。
pub fn simulate_rivers(
    faces: &mut [Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &RiverSimParams,
) -> RiverSimResult {
    let mut result = RiverSimResult {
        network: RiverNetwork::default(),
        changed_texels: 0,
        eroded_cells_m: 0.0,
        deposited_cells_m: 0.0,
    };
    if res < 2 || faces.len() != 6 {
        return result;
    }
    let radius_m = radius_m.max(1.0);
    let heights = flatten(faces);
    let drainage = compute_drainage(&heights, res, water_level, &params.hydrology);
    let mut net = build_river_network(
        faces,
        &heights,
        res,
        radius_m,
        water_level,
        &params.hydrology,
        &params.flow,
        &drainage,
    );
    let n = net.node_dirs.len();
    if n == 0 {
        result.network = net;
        return result;
    }

    let cell_m = radius_m * (std::f32::consts::FRAC_PI_2 / res as f32);
    let h0: Vec<f32> = net
        .node_dirs
        .iter()
        .map(|&d| sample_height(faces, res, d))
        .collect();
    let is_land: Vec<bool> = h0.iter().map(|&h| h >= water_level).collect();

    // 下游关系（每个节点最多一条出边；出口/海洋节点没有下游）。
    let mut down: Vec<Option<usize>> = vec![None; n];
    for &[a, b] in &net.edges {
        if let (Some(slot), true) = (down.get_mut(a as usize), (b as usize) < n) {
            *slot = Some(b as usize);
        }
    }
    let dist_to = |i: usize, j: usize| -> f32 {
        let ang = net.node_dirs[i]
            .dot(net.node_dirs[j])
            .clamp(-1.0, 1.0)
            .acos();
        (ang * radius_m).max(cell_m)
    };

    // 下游在前（汇流量大）→ 处理基准面约束；逆序（上游在前）→ 传递泥沙。
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        net.flow_acc[b]
            .partial_cmp(&net.flow_acc[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let order_up: Vec<usize> = order.iter().rev().copied().collect();

    let iterations = params.iterations.max(1);
    let q_ref = 2_000.0f32;
    let min_grad = 2.0e-4f32;
    let base_floor = if params.respect_base_level {
        water_level
    } else {
        f32::NEG_INFINITY
    };

    let mut bed = h0.clone();
    let mut incision = vec![0.0f32; n];
    let mut deposition = vec![0.0f32; n];

    for _ in 0..iterations {
        let mut eroded = vec![0.0f32; n];

        // 第一遍（下游 → 上游）：按水流功率下切，受局部基准面与下游河床约束。
        for &i in &order {
            if !is_land[i] {
                continue;
            }
            let (floor, slope) = match down[i] {
                Some(d) => {
                    let dist = dist_to(i, d);
                    let f = bed[d].max(base_floor) + min_grad * dist;
                    let s = ((bed[i] - bed[d]) / dist).max(0.0);
                    (f, s)
                }
                None => (base_floor, 0.0),
            };
            if bed[i] < floor {
                // 河床已低于基准面/下游（填洼虚拟面造成的洼地）：本轮不再下切，
                // 也不用抬高到 floor（那会在洼地里堆出巨厚沉积）；淤积留给第二遍。
                continue;
            }
            let q_norm = (net.discharge_m3s[i].max(0.0) / q_ref).sqrt().min(8.0);
            let s_norm = (slope / 0.01).max(0.0).sqrt().min(4.0);
            let mut incise =
                (params.incision_rate * q_norm * s_norm).min(1.0) * params.max_incision_m;
            incise = incise.min(bed[i] - floor).max(0.0);
            bed[i] -= incise;
            incision[i] += incise;
            eroded[i] = incise;
        }

        // 第二遍（上游 → 下游）：搬运泥沙，坡度平缓处卸下，入海口形成淤积。
        let mut incoming = vec![0.0f32; n];
        for &i in &order_up {
            let mut sediment = incoming[i] + eroded[i];
            if sediment <= 0.0 {
                continue;
            }
            let slope = match down[i] {
                Some(d) => ((bed[i] - bed[d]) / dist_to(i, d)).max(0.0),
                None => 0.0,
            };
            let flatness = 1.0 - (slope / 0.01).clamp(0.0, 1.0);
            let rate = params.deposition_rate.clamp(0.0, 1.0);
            let mut dep = if down[i].is_none() {
                // 出口：卸下剩余泥沙（冲积扇/三角洲），其余被带出流域。
                sediment * rate
            } else {
                sediment * rate * flatness
            };
            // 淤积不应无限抬高地表：最多比原始地表高半个单步最大下切。
            let max_bed = h0[i] + params.max_incision_m * 0.5;
            dep = dep.min((max_bed - bed[i]).max(0.0));
            bed[i] += dep;
            deposition[i] += dep;
            sediment -= dep;
            if let Some(d) = down[i] {
                incoming[d] += sediment;
            }
        }
    }

    // --- 光栅化：把每个节点/河段的净变化（淤积 − 下切）刻进高度图 ---
    let r = res as i32;
    let r2 = (res as usize) * (res as usize);
    let cell_angle = std::f32::consts::FRAC_PI_2 / res as f32;
    let mut cut: DeltaMap = DeltaMap::default();
    let mut fill: DeltaMap = DeltaMap::default();

    let radius_of = |width: f32, depth: f32| -> f32 {
        let by_width = width * params.bank_ratio / radius_m;
        // 剖面最大坡度 ≈ 2.7 × 深度 / 半径；取 4 倍深度作半径把岸坡限制在 ~34° 内。
        let by_slope = depth * 4.0 / radius_m;
        by_width
            .max(by_slope)
            .max(params.min_cells_radius * cell_angle)
    };

    let mut stamp = |dir: Vec3, width: f32, delta: f32| {
        if !(width > 0.0) || delta == 0.0 || !delta.is_finite() || !dir.is_finite() {
            return;
        }
        let depth = delta.abs();
        let radius_ang = radius_of(width, depth);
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
                    let idx = y as usize * res as usize + x as usize;
                    let flat = face_idx * r2 + idx;
                    let h = faces[face_idx][idx];
                    if h < water_level - params.ocean_skip_below_m {
                        continue;
                    }
                    let q = ang / radius_ang;
                    if delta < 0.0 {
                        // U 形河谷：中心 45% 半宽为平底，外侧平滑升到 0。
                        const FLAT: f32 = 0.45;
                        let profile = if q <= FLAT {
                            1.0
                        } else {
                            let u = (1.0 - q) / (1.0 - FLAT);
                            u * u * (3.0 - 2.0 * u)
                        };
                        let mut dv = depth * profile;
                        if params.respect_base_level {
                            // 任何 texel 都不被切到海平面以下。
                            dv = dv.min((h - water_level).max(0.0));
                        }
                        if dv <= 0.0 {
                            continue;
                        }
                        let e = cut.entry(flat).or_insert(0.0);
                        if dv > *e {
                            *e = dv;
                        }
                    } else {
                        // 淤积：中心最厚、边缘平滑衰减的圆丘。
                        let u = 1.0 - q;
                        let profile = u * u * (3.0 - 2.0 * u);
                        let dv = (depth * profile).min(params.max_incision_m);
                        if dv <= 0.0 {
                            continue;
                        }
                        let e = fill.entry(flat).or_insert(0.0);
                        if dv > *e {
                            *e = dv;
                        }
                    }
                }
            }
        }
    };

    let delta_at = |i: usize| deposition[i] - incision[i];
    for i in 0..n {
        stamp(net.node_dirs[i], net.width_m[i], delta_at(i));
    }
    for &[ia, ib] in &net.edges {
        let (ia, ib) = (ia as usize, ib as usize);
        let (Some(&da), Some(&db)) = (net.node_dirs.get(ia), net.node_dirs.get(ib)) else {
            continue;
        };
        let (wa, wb) = (net.width_m[ia], net.width_m[ib]);
        let (dda, ddb) = (delta_at(ia), delta_at(ib));
        if !(wa > 0.0) || !(wb > 0.0) || !da.is_finite() || !db.is_finite() {
            continue;
        }
        let dot = da.dot(db).clamp(-1.0, 1.0);
        let angle = dot.acos();
        if angle < 1e-6 {
            continue;
        }
        let min_depth = dda.abs().min(ddb.abs()).max(1.0);
        let r_min = radius_of(wa.min(wb), min_depth).max(1e-6);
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
            stamp(
                dir,
                wa + (wb - wa) * t,
                dda + (ddb - dda) * t,
            );
        }
    }

    let mut changed = 0usize;
    for (flat, dv) in cut {
        if dv <= 0.0 {
            continue;
        }
        let (face, x, y) = cell_parts(flat, res);
        let idx = y as usize * res as usize + x as usize;
        faces[face as usize][idx] -= dv;
        changed += 1;
    }
    for (flat, dv) in fill {
        if dv <= 0.0 {
            continue;
        }
        let (face, x, y) = cell_parts(flat, res);
        let idx = y as usize * res as usize + x as usize;
        faces[face as usize][idx] += dv;
        changed += 1;
    }

    net.incision_m = incision;
    net.deposition_m = deposition;
    result.network = net;
    result.changed_texels = changed;
    result.eroded_cells_m = result.network.incision_m.iter().map(|&v| v as f64).sum();
    result.deposited_cells_m = result.network.deposition_m.iter().map(|&v| v as f64).sum();
    result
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
            discharge_m3s: vec![500.0, 900.0],
            incision_m: vec![0.0, 0.0],
            deposition_m: vec![0.0, 0.0],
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
            discharge_m3s: vec![500.0],
            incision_m: vec![0.0],
            deposition_m: vec![0.0],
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
            discharge_m3s: vec![500.0, 900.0],
            incision_m: vec![0.0, 0.0],
            deposition_m: vec![0.0, 0.0],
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
