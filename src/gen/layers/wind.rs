//! 风蚀（风成搬运）图层：迎风坡削低、背风坡堆积。
//!
//! 模型（基础版，确定性、按迭代推进）：
//! - 全球风向向量固定（在赤道平面内，`direction_deg` 为方位角，0° = +X）；
//!   每个 texel 把风向投影到当地切平面得到实际吹拂方向 `w`；
//! - 沿 `w` 取上游/下游各一格的高度 `h_up` / `h_dn`：
//!   - 迎风坡（`h > h_up`）：被风削低 `k × (h - h_up)`；
//!   - 背风坡（`h > h_dn`）：堆积 `0.6 k × (h - h_dn)`；
//! - 单次迭代每格变化量受 `max_change_m` 限制，且不把陆地削到海面以下；
//! - 用 `seed` 生成空间变化的强度系数，避免整颗星球被均匀「熨平」。
//!
//! 只修改传入的六面高度（米），跨面采样复用 `gen::field::sample_height`。

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::field::sample_height;
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{fbm, Fbm, Perlin3};

/// 风蚀图层参数。
#[derive(Clone, Copy, Debug)]
pub struct WindParams {
    /// 全球风向方位角（度）：0° = +X，90° = +Z；风沿该方向吹。
    pub direction_deg: f32,
    /// 风蚀强度（0..1）。
    pub intensity: f32,
    /// 迭代次数。
    pub iterations: u32,
    /// 单次迭代每格最大高度变化（米）。
    pub max_change_m: f32,
    /// 空间变化噪声种子。
    pub seed: u32,
}

impl Default for WindParams {
    fn default() -> Self {
        Self {
            direction_deg: 45.0,
            intensity: 0.5,
            iterations: 3,
            // 地形起伏是千米量级：默认上限要足以在全局尺度看出迎风坡/背风坡改形。
            max_change_m: 1_000.0,
            seed: 2026,
        }
    }
}

/// 风蚀执行摘要。
#[derive(Clone, Debug, Default)]
pub struct WindResult {
    /// 发生变化的 texel 数（各次迭代去重前按最后一次统计）。
    pub changed_texels: usize,
    /// 搬运总量（米 × 格，绝对变化之和）。
    pub moved_cells_m: f64,
}

/// 在六面高度图（米）上原地执行风蚀。
pub fn simulate_wind(
    faces: &mut [Vec<f32>],
    res: u32,
    radius_m: f32,
    sea_level_m: f32,
    params: &WindParams,
) -> WindResult {
    let mut result = WindResult::default();
    if res < 2 || faces.len() != 6 {
        return result;
    }
    let _ = radius_m;
    let intensity = params.intensity.clamp(0.0, 1.0);
    if intensity <= 0.0 || params.iterations == 0 {
        return result;
    }
    let res = res.max(2);
    let r = res as usize;
    let step = std::f32::consts::FRAC_PI_2 / res as f32;
    let az = params.direction_deg.to_radians();
    let wind = Vec3::new(az.cos(), 0.0, az.sin());
    let noise = Perlin3::new(params.seed ^ 0x51ED_2701);
    let fbm_cfg = Fbm {
        octaves: 2,
        lacunarity: 2.0,
        gain: 0.5,
    };
    let cap = (params.max_change_m.max(0.0) * 0.5).max(0.0);
    // 单格高差（米）乘以输沙系数得到本次迭代的削/积量；默认参数下
    // 山地坡面每轮可移动几十到上百米，避免默认模拟在全局尺度上不可见。
    let k_base = intensity * 12.0;
    let sea = sea_level_m;

    for _ in 0..params.iterations {
        let deltas: Vec<Vec<f32>> = Face::ALL
            .par_iter()
            .enumerate()
            .map(|(fi, &face)| {
                let src = &faces[fi];
                let mut out = vec![0.0f32; r * r];
                out.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
                    for x in 0..r {
                        let h = src[y * r + x];
                        if h < sea {
                            continue;
                        }
                        let dir = dir_from_texel(face, x as i32, y as i32, res);
                        // 风向投影到当地切平面
                        let w = wind - dir * wind.dot(dir);
                        let len = w.length();
                        if len < 1e-4 {
                            continue;
                        }
                        let w = w / len;
                        let dir_up = (dir - w * step).normalize();
                        let dir_dn = (dir + w * step).normalize();
                        let h_up = sample_height(faces, res, dir_up);
                        let h_dn = sample_height(faces, res, dir_dn);

                        let n = fbm(&noise, dir * 4.0 + Vec3::new(3.1, 7.7, 1.3), fbm_cfg);
                        let k = k_base * (0.7 + 0.6 * (0.5 + 0.5 * n));
                        let erode = (h - h_up).max(0.0) * k;
                        let deposit = (h - h_dn).max(0.0) * k * 0.6;
                        let mut d = (deposit - erode).clamp(-cap, cap);
                        // 不把陆地削到海面以下
                        if h + d < sea {
                            d = sea - h;
                        }
                        row[x] = d;
                    }
                });
                out
            })
            .collect();

        for (fi, d) in deltas.iter().enumerate() {
            let dst = &mut faces[fi];
            for (h, dv) in dst.iter_mut().zip(d.iter()) {
                if *dv != 0.0 {
                    result.changed_texels += 1;
                    result.moved_cells_m += (*dv).abs() as f64;
                    *h += *dv;
                }
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn land_faces(res: u32) -> Vec<Vec<f32>> {
        Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; (res * res) as usize];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        // 一个朝 +X 倾斜的大陆 + 起伏，保证大部分是陆地
                        let h = 600.0 + 900.0 * d.x + 260.0 * (d.z * 3.0).sin() * (d.y * 2.5).cos();
                        data[(y * res + x) as usize] = h;
                    }
                }
                data
            })
            .collect()
    }

    fn diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> (usize, f64, f32) {
        let mut changed = 0usize;
        let mut moved = 0.0f64;
        let mut max_abs = 0.0f32;
        for (fa, fb) in a.iter().zip(b) {
            for (&x, &y) in fa.iter().zip(fb) {
                let d = (y - x).abs();
                if d > 0.0 {
                    changed += 1;
                    moved += d as f64;
                    max_abs = max_abs.max(d);
                }
            }
        }
        (changed, moved, max_abs)
    }

    #[test]
    fn wind_changes_terrain_deterministically_and_respects_cap() {
        let res = 48;
        let mut a = land_faces(res);
        let mut b = land_faces(res);
        let before = a.clone();
        let p = WindParams {
            iterations: 3,
            max_change_m: 20.0,
            ..Default::default()
        };
        simulate_wind(&mut a, res, 6_371_000.0, 0.0, &p);
        simulate_wind(&mut b, res, 6_371_000.0, 0.0, &p);
        assert_eq!(a, b, "风蚀必须逐位确定");
        let (changed, moved, max_abs) = diff(&before, &a);
        assert!(changed > 100, "风蚀没有改动足够多的格子: {changed}");
        assert!(moved > 0.0);
        // 每次迭代上限 0.5 × max_change_m，3 次迭代不超过 1.5 × max_change_m
        assert!(max_abs <= 20.0 * 0.5 * 3.0 + 1e-3, "单格变化超限: {max_abs}");
        // 不应把陆地削到海面以下（原本就在海面以下的格子不参与风蚀）
        for (fa, fb) in before.iter().zip(&a) {
            for (&x, &y) in fa.iter().zip(fb) {
                if x >= 0.0 {
                    assert!(y >= -1e-3, "风蚀把陆地削到了海面以下: {x} -> {y}");
                }
            }
        }
    }

    #[test]
    fn stronger_wind_moves_more_material_and_direction_matters() {
        let res = 40;
        let mut a = land_faces(res);
        let mut b = land_faces(res);
        let mut c = land_faces(res);
        let before = a.clone();
        let weak = WindParams {
            intensity: 0.15,
            ..Default::default()
        };
        let strong = WindParams {
            intensity: 0.9,
            ..Default::default()
        };
        let other_dir = WindParams {
            direction_deg: 200.0,
            ..Default::default()
        };
        simulate_wind(&mut a, res, 6_371_000.0, 0.0, &weak);
        simulate_wind(&mut b, res, 6_371_000.0, 0.0, &strong);
        simulate_wind(&mut c, res, 6_371_000.0, 0.0, &other_dir);
        let (_, moved_weak, _) = diff(&before, &a);
        let (_, moved_strong, _) = diff(&before, &b);
        assert!(
            moved_strong > moved_weak,
            "更强的风应搬运更多物质: {moved_weak} -> {moved_strong}"
        );
        assert_ne!(b, c, "不同风向应产生不同结果");
    }

    #[test]
    fn zero_intensity_is_noop() {
        let res = 24;
        let mut a = land_faces(res);
        let before = a.clone();
        let p = WindParams {
            intensity: 0.0,
            ..Default::default()
        };
        simulate_wind(&mut a, res, 6_371_000.0, 0.0, &p);
        assert_eq!(a, before);
    }
}
