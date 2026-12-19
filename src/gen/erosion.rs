//! 粒子水力侵蚀（rayon 并行）。
//!
//! 经典「液滴」模型：大量液滴从陆地随机位置出发，沿坡度往下走；速度快时
//! 搬运泥沙（侵蚀），变慢或上坡时把泥沙卸下（沉积）——结果是山峰被磨圆、
//! 坡面出现沟壑、低洼处被填平，地形从「纯噪声」变成有水文逻辑的地表。
//!
//! 坐标直接用球面单位方向，每一步通过 `gen::field` 的双线性采样跨面取高度，
//! 所以立方球接缝天然连续，不需要额外 halo 缓冲。
//!
//! 并行方式：把液滴按固定大小分成 64 块，每块内部顺序执行、各自维护一张
//! 稀疏增量表（块内后面的液滴能看到前面液滴造成的改动），最后按块序合并。
//! 固定分块保证结果**逐位确定**，不随线程数变化。

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::field::{add_height_delta, cell_parts, sample_height_delta, DeltaMap};
use crate::gen::terrain::TerrainParams;
use crate::planet::noise::{hash01, hash3};

/// 侵蚀参数（内部调参用；对外只需要 `TerrainParams.seed / radius_m / sea_level`）。
#[derive(Clone, Copy, Debug)]
pub struct ErosionParams {
    /// 液滴数量 = `res² × droplets_per_res2`（按每面口径），上限见 [`MAX_DROPLETS`]。
    pub droplets_per_res2: f32,
    /// 单个液滴最多走多少步。
    pub max_steps: u32,
    /// 速度保留比例：越大越「重」、越沿直线冲。
    pub inertia: f32,
    /// 重力系数（坡度 → 每步速度增量，单位：格/步）。
    pub gravity: f32,
    /// 液滴最大速度（格/步）。
    pub max_speed_cells: f32,
    /// 携沙能力倍率。
    pub capacity_factor: f32,
    /// 侵蚀速率（每步搬走携沙余量的比例）。
    pub erode_speed: f32,
    /// 沉积速率。
    pub deposit_speed: f32,
    /// 每步蒸发比例。
    pub evaporate: f32,
    /// 最小坡度（比例），让平地也有基础携沙能力。
    pub min_slope: f32,
    /// 单步最大侵蚀深度（格宽的倍数，按米换算）。
    pub max_erode_cells: f32,
    /// 单步最大沉积厚度（格宽的倍数，按米换算）。
    pub max_deposit_cells: f32,
}

impl Default for ErosionParams {
    fn default() -> Self {
        Self {
            droplets_per_res2: 0.08,
            max_steps: 28,
            inertia: 0.30,
            gravity: 5.0,
            max_speed_cells: 2.0,
            capacity_factor: 0.9,
            erode_speed: 0.18,
            deposit_speed: 0.25,
            evaporate: 0.015,
            min_slope: 0.0015,
            max_erode_cells: 0.0035,
            max_deposit_cells: 0.004,
        }
    }
}

/// 液滴数量上限，防止超分辨率时并行块内存失控。
const MAX_DROPLETS: usize = 320_000;
/// 固定分块数（保证确定性）。
const CHUNKS: usize = 64;

/// 对六面高度图（米）做一次水力侵蚀，原地修改。
pub fn erode_faces(
    faces: &mut [Vec<f32>],
    res: u32,
    params: &TerrainParams,
    ep: &ErosionParams,
) -> usize {
    if res < 2 || faces.len() != 6 {
        return 0;
    }
    // 液滴总数按六面总格数算（`res²` 是一面的格数）。
    let total = (6.0 * res as f32 * res as f32 * ep.droplets_per_res2).round() as usize;
    let droplets = total.clamp(64, MAX_DROPLETS);
    let chunk_len = droplets.div_ceil(CHUNKS);
    let radius_m = params.radius_m.max(1.0);
    let water_level = params.sea_level;

    let chunk_maps: Vec<DeltaMap> = (0..CHUNKS)
        .into_par_iter()
        .map(|chunk| {
            let mut delta = DeltaMap::default();
            let start = chunk * chunk_len;
            let end = (start + chunk_len).min(droplets);
            for idx in start..end {
                simulate_droplet(
                    faces,
                    res,
                    params.seed,
                    radius_m,
                    water_level,
                    ep,
                    idx,
                    &mut delta,
                );
            }
            delta
        })
        .collect();

    // 按固定的块顺序合并：浮点加法顺序确定 → 结果确定。
    let mut merged = DeltaMap::default();
    for map in chunk_maps {
        for (cell, dv) in map {
            *merged.entry(cell).or_insert(0.0) += dv;
        }
    }

    let mut changed = 0usize;
    for (cell, dv) in merged {
        if dv == 0.0 || !dv.is_finite() {
            continue;
        }
        let (face, x, y) = cell_parts(cell, res);
        let h = &mut faces[face as usize][y as usize * res as usize + x as usize];
        *h += dv;
        changed += 1;
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn simulate_droplet(
    faces: &[Vec<f32>],
    res: u32,
    seed: u32,
    radius_m: f32,
    water_level: f32,
    ep: &ErosionParams,
    droplet: usize,
    delta: &mut DeltaMap,
) {
    // 确定性随机起点（均匀球面）。
    let h0 = hash3(droplet as i32, 0, 0, seed);
    let h1 = hash3(droplet as i32, 1, 0, seed);
    let z = 1.0 - 2.0 * hash01(h0);
    let phi = std::f32::consts::TAU * hash01(h1);
    let r = (1.0 - z * z).max(0.0).sqrt();
    let mut pos = Vec3::new(r * phi.cos(), z, r * phi.sin()).normalize();

    let cell_angle = std::f32::consts::FRAC_PI_2 / res as f32;
    let cell_m = radius_m * cell_angle;
    let max_erode_m = ep.max_erode_cells * cell_m;
    let max_deposit_m = ep.max_deposit_cells * cell_m;
    let inertia = ep.inertia.clamp(0.0, 1.0);

    let mut h_old = sample_height_delta(faces, res, pos, delta);
    // 只从水面以上的陆地出发；水面按世界高度 `water_level` 判定。
    if h_old < water_level {
        return;
    }

    let mut vel = Vec3::ZERO;
    let mut water = 1.0f32;
    let mut sediment = 0.0f32;

    for _ in 0..ep.max_steps {
        // 在采样点切平面取两个正交方向，用中心差分求坡度。
        let up = if pos.y.abs() < 0.98 { Vec3::Y } else { Vec3::X };
        let e1 = pos.cross(up).normalize_or_zero();
        let e2 = pos.cross(e1).normalize_or_zero();
        if e1.length_squared() < 0.5 || e2.length_squared() < 0.5 {
            break;
        }
        let eps = cell_angle;
        let hp1 = sample_height_delta(faces, res, (pos + e1 * eps).normalize(), delta);
        let hm1 = sample_height_delta(faces, res, (pos - e1 * eps).normalize(), delta);
        let hp2 = sample_height_delta(faces, res, (pos + e2 * eps).normalize(), delta);
        let hm2 = sample_height_delta(faces, res, (pos - e2 * eps).normalize(), delta);
        let grad = e1 * ((hp1 - hm1) / (2.0 * cell_m)) + e2 * ((hp2 - hm2) / (2.0 * cell_m));

        // 沿下坡加速（速度单位：格/步）
        vel = vel * inertia - grad * (ep.gravity * (1.0 - inertia));
        let speed = vel.length();
        if !speed.is_finite() || speed < 1e-4 {
            break;
        }
        if speed > ep.max_speed_cells {
            vel *= ep.max_speed_cells / speed;
        }
        let speed = speed.min(ep.max_speed_cells);

        let new_pos = (pos + vel * cell_angle).normalize();
        let h_new = sample_height_delta(faces, res, new_pos, delta);
        // 冲进海里就停（不在水下继续挖）。
        if h_new < water_level {
            break;
        }
        let dh = h_new - h_old;

        let min_drop = ep.min_slope * cell_m * speed;
        let capacity = (-dh).max(min_drop) * water * ep.capacity_factor;

        if dh > 0.0 || sediment > capacity {
            // 上坡或携沙超载 → 沉积
            let deposit = if dh > 0.0 {
                dh.min(sediment)
            } else {
                (sediment - capacity) * ep.deposit_speed
            };
            let deposit = deposit.clamp(0.0, max_deposit_m);
            if deposit > 0.0 {
                sediment = (sediment - deposit).max(0.0);
                add_height_delta(delta, res, new_pos, deposit);
            }
        } else {
            // 携沙不足 → 侵蚀脚下
            let erode = ((capacity - sediment) * ep.erode_speed)
                .min(-dh)
                .min(max_erode_m);
            if erode > 0.0 {
                sediment += erode;
                add_height_delta(delta, res, pos, -erode);
            }
        }

        water *= 1.0 - ep.evaporate;
        if water < 0.02 {
            break;
        }
        pos = new_pos;
        h_old = h_new;
    }
}

/// 把一组面按「局部粗糙度」统计一下（侵蚀前后对比测试用）。
#[cfg(test)]
fn roughness(faces: &[Vec<f32>], res: u32) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for face in faces {
        let mut max_diff = 0.0f32;
        for y in 1..res - 1 {
            for x in 1..res - 1 {
                let h = face[y as usize * res as usize + x as usize];
                let hx = face[y as usize * res as usize + x as usize + 1];
                let hy = face[(y as usize + 1) * res as usize + x as usize];
                max_diff = max_diff.max((hx - h).abs()).max((hy - h).abs());
            }
        }
        sum += max_diff as f64;
        n += 1;
    }
    (sum / n as f64) as f32
}

/// 某个面内小邻域最大高差（更稳定的粗糙度指标）。
#[cfg(test)]
fn mean_abs_slope(faces: &[Vec<f32>], res: u32) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for face in faces {
        for y in 0..res {
            for x in 0..res {
                let h = face[y as usize * res as usize + x as usize];
                let hx = if x + 1 < res {
                    face[y as usize * res as usize + x as usize + 1]
                } else {
                    h
                };
                let hy = if y + 1 < res {
                    face[(y as usize + 1) * res as usize + x as usize]
                } else {
                    h
                };
                sum += ((hx - h).abs() + (hy - h).abs()) as f64;
                n += 1;
            }
        }
    }
    (sum / n as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::terrain::generate_faces;

    fn land_stats(faces: &[Vec<f32>]) -> (usize, f32) {
        let mut n = 0usize;
        let mut sum = 0.0f64;
        for f in faces {
            for &h in f {
                if h > 0.0 {
                    n += 1;
                    sum += h as f64;
                }
            }
        }
        (n, (sum / n.max(1) as f64) as f32)
    }

    #[test]
    fn erosion_is_deterministic() {
        let p = TerrainParams::default();
        let base = generate_faces(32, &p);
        let mut a = base.clone();
        let mut b = base;
        let ep = ErosionParams::default();
        erode_faces(&mut a, 32, &p, &ep);
        erode_faces(&mut b, 32, &p, &ep);
        assert_eq!(a, b, "侵蚀结果必须逐位确定");
    }

    #[test]
    fn erosion_smooths_and_lowers_land_relief() {
        // 用一个陡峭的合成地形：整球都是山（高度 = 3000 - 1500*噪声?）
        // 直接生成默认地形并比较陆地平均高度与粗糙度。
        let p = TerrainParams::default();
        let res = 48;
        let base = generate_faces(res, &p);
        let mut eroded = base.clone();
        let ep = ErosionParams::default();
        let changed = erode_faces(&mut eroded, res, &p, &ep);
        assert!(changed > 10, "侵蚀没有改动任何 texel（changed={changed}）");

        let (n0, mean0) = land_stats(&base);
        let (n1, mean1) = land_stats(&eroded);
        assert!(n0 > 100 && n1 > 100);
        let rough0 = mean_abs_slope(&base, res);
        let rough1 = mean_abs_slope(&eroded, res);
        println!(
            "侵蚀前：陆地均值 {mean0:.1} m，平均坡度差 {rough0:.1} m；\
             侵蚀后：{mean1:.1} m，{rough1:.1} m"
        );
        assert!(rough1 < rough0, "侵蚀应让地表更平滑: {rough0} → {rough1}");
        assert!(
            mean1 < mean0,
            "侵蚀应把陆地物质搬往低处/海里: {mean0} → {mean1}"
        );
        assert!(roughness(&eroded, res).is_finite());
    }

    #[test]
    fn erosion_never_produces_nan_or_extreme_values() {
        let p = TerrainParams::default();
        let res = 32;
        let mut faces = generate_faces(res, &p);
        erode_faces(&mut faces, res, &p, &ErosionParams::default());
        for f in &faces {
            for &h in f {
                assert!(h.is_finite(), "侵蚀产生了 NaN/Inf");
                assert!((-15_000.0..=12_000.0).contains(&h), "侵蚀后高度异常: {h}");
            }
        }
    }

    #[test]
    fn droplets_cap_and_min_work_at_tiny_res() {
        let p = TerrainParams::default();
        let res = 8;
        let base = generate_faces(res, &p);
        let mut faces = base.clone();
        erode_faces(&mut faces, res, &p, &ErosionParams::default());
        // 极小分辨率也必须能跑完且不崩
        assert_eq!(faces.len(), 6);
    }
}
