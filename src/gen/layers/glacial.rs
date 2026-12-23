//! 冰川侵蚀图层：雪线以上削平山脊、展宽并加深谷底，形成 U 形谷。
//!
//! 模型（基础版，确定性、按迭代推进）：
//! - 有效雪线随纬度降低：`snow_alt = snowline_m × (1 - lat_falloff × |dir.y|)`；
//! - 对雪线以上、海面以上的陆地格，取四邻域平均 `hm`：
//!   - 山脊（`h > hm`）向局部均值削低；
//!   - 谷底（`h < hm`）向下加深，`valley_widen` 越大加深越强（配合山脊削低形成更宽的 U 形谷）；
//! - 每个 texel 的累计下切不超过 `max_incision_m`；
//! - 用 `seed` 生成细微的雪线扰动，避免雪线成为生硬的等高线。

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::field::sample_height;
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{fbm, Fbm, Perlin3};

/// 冰川侵蚀参数。
#[derive(Clone, Copy, Debug)]
pub struct GlacialParams {
    /// 赤道处的雪线高度（相对海平面，米）。
    pub snowline_m: f32,
    /// 冰川侵蚀强度（0..1）。
    pub intensity: f32,
    /// 谷底展宽系数（0..1）：越大谷底越宽、越深。
    pub valley_widen: f32,
    /// 每个 texel 的累计最大下切深度（米）。
    pub max_incision_m: f32,
    /// 纬度衰减（0..1）：极地雪线比赤道低多少。
    pub lat_falloff: f32,
    /// 迭代次数。
    pub iterations: u32,
    /// 雪线扰动噪声种子。
    pub seed: u32,
}

impl Default for GlacialParams {
    fn default() -> Self {
        Self {
            snowline_m: 1_700.0,
            intensity: 0.5,
            valley_widen: 0.5,
            // 默认上限配合更快的削脊/展谷速率，让冰蚀在高山带上清晰可见。
            max_incision_m: 900.0,
            lat_falloff: 0.6,
            iterations: 3,
            seed: 2026,
        }
    }
}

/// 冰川侵蚀执行摘要。
#[derive(Clone, Debug, Default)]
pub struct GlacialResult {
    pub changed_texels: usize,
    /// 总下切量（米 × 格）。
    pub eroded_cells_m: f64,
}

/// 在六面高度图（米）上原地执行冰川侵蚀。
pub fn simulate_glacial(
    faces: &mut [Vec<f32>],
    res: u32,
    radius_m: f32,
    sea_level_m: f32,
    params: &GlacialParams,
) -> GlacialResult {
    let mut result = GlacialResult::default();
    if res < 2 || faces.len() != 6 {
        return result;
    }
    let _ = radius_m;
    let intensity = params.intensity.clamp(0.0, 1.0);
    if intensity <= 0.0 || params.iterations == 0 || params.max_incision_m <= 0.0 {
        return result;
    }
    let res = res.max(2);
    let r = res as usize;
    let len = r * r;
    let step = std::f32::consts::FRAC_PI_2 / res as f32;
    let noise = Perlin3::new(params.seed ^ 0x6C8E_9CF5);
    let fbm_cfg = Fbm {
        octaves: 2,
        lacunarity: 2.0,
        gain: 0.5,
    };
    let sea = sea_level_m;
    let snowline = params.snowline_m.max(0.0);
    let lat_falloff = params.lat_falloff.clamp(0.0, 1.0);
    let widen = params.valley_widen.clamp(0.0, 1.0);
    let ridge_k = intensity * 10.0;
    let valley_k = intensity * (2.5 + 3.0 * widen);
    let max_inc = params.max_incision_m.max(0.0);

    // 每个 texel 已累计的下切量（六面扁平成一张表）。
    let mut incised = vec![0.0f32; len * 6];

    for _ in 0..params.iterations {
        let deltas: Vec<Vec<f32>> = Face::ALL
            .par_iter()
            .enumerate()
            .map(|(fi, &face)| {
                let src = &faces[fi];
                let mut out = vec![0.0f32; len];
                out.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
                    for x in 0..r {
                        let h = src[y * r + x];
                        if h <= sea {
                            continue;
                        }
                        let dir = dir_from_texel(face, x as i32, y as i32, res);
                        let lat = dir.y.abs();
                        let mut snow_alt = snowline * (1.0 - lat_falloff * lat);
                        let n = fbm(&noise, dir * 3.0 + Vec3::new(4.2, 1.9, 8.6), fbm_cfg);
                        snow_alt *= 1.0 + 0.10 * n;
                        if h - sea < snow_alt {
                            continue;
                        }
                        // 四邻域平均（面内直接读，跨面走球面采样）
                        let hm = local_mean_4(faces, fi, face, x, y, res, r, dir, step);
                        let ridge = (h - hm).max(0.0) * ridge_k;
                        let valley = (hm - h).max(0.0) * valley_k;
                        let want = ridge + valley;
                        if want <= 0.0 {
                            continue;
                        }
                        let used = incised[fi * len + y * r + x];
                        let allowed = (max_inc - used).max(0.0);
                        let d = -want.min(allowed);
                        if d < 0.0 {
                            // 不把谷底削到海面以下
                            let d = d.max(sea - h);
                            row[x] = d;
                        }
                    }
                });
                out
            })
            .collect();

        for (fi, d) in deltas.iter().enumerate() {
            let dst = &mut faces[fi];
            for (i, (h, dv)) in dst.iter_mut().zip(d.iter()).enumerate() {
                if *dv < 0.0 {
                    *h += *dv;
                    incised[fi * len + i] += -*dv;
                    result.changed_texels += 1;
                    result.eroded_cells_m += (-*dv) as f64;
                }
            }
        }
    }

    result
}

#[inline]
fn local_mean_4(
    faces: &[Vec<f32>],
    fi: usize,
    face: Face,
    x: usize,
    y: usize,
    res: u32,
    r: usize,
    dir: Vec3,
    step: f32,
) -> f32 {
    let interior = x > 0 && y > 0 && x + 1 < r && y + 1 < r;
    if interior {
        let d = &faces[fi];
        let i = y * r + x;
        let sum = d[i - 1] + d[i + 1] + d[i - r] + d[i + r];
        return sum * 0.25;
    }
    // 边界：沿面内切向基取四个球面邻点（跨面连续）
    let hint = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let e = hint.cross(dir).normalize_or_zero();
    let n = dir.cross(e).normalize_or_zero();
    let a = sample_height(faces, res, (dir + e * step).normalize());
    let b = sample_height(faces, res, (dir - e * step).normalize());
    let c = sample_height(faces, res, (dir + n * step).normalize());
    let d = sample_height(faces, res, (dir - n * step).normalize());
    let _ = face;
    (a + b + c + d) * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mountain_faces(res: u32) -> Vec<Vec<f32>> {
        Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; (res * res) as usize];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        // 高耸的山地（大多在雪线以上）+ 尖锐起伏
                        let ridge = 1.0 - (d.x * 2.2).cos() * (d.z * 2.2).cos();
                        let h = 3200.0 + 1400.0 * ridge + 600.0 * d.y.abs();
                        data[(y * res + x) as usize] = h;
                    }
                }
                data
            })
            .collect()
    }

    fn diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> (usize, f64, f32) {
        let mut changed = 0usize;
        let mut eroded = 0.0f64;
        let mut max_cut = 0.0f32;
        for (fa, fb) in a.iter().zip(b) {
            for (&x, &y) in fa.iter().zip(fb) {
                let d = x - y;
                if d.abs() > 0.0 {
                    changed += 1;
                    if d > 0.0 {
                        eroded += d as f64;
                        max_cut = max_cut.max(d);
                    }
                }
            }
        }
        (changed, eroded, max_cut)
    }

    #[test]
    fn glacial_erodes_ridges_deterministically_and_respects_max_incision() {
        let res = 48;
        let mut a = mountain_faces(res);
        let mut b = mountain_faces(res);
        let before = a.clone();
        let p = GlacialParams {
            snowline_m: 1500.0,
            max_incision_m: 120.0,
            iterations: 3,
            ..Default::default()
        };
        simulate_glacial(&mut a, res, 6_371_000.0, 0.0, &p);
        simulate_glacial(&mut b, res, 6_371_000.0, 0.0, &p);
        assert_eq!(a, b, "冰川侵蚀必须逐位确定");
        let (changed, eroded, max_cut) = diff(&before, &a);
        assert!(changed > 100, "冰川没有改动足够多的格子: {changed}");
        assert!(eroded > 0.0);
        assert!(max_cut <= 120.0 + 1e-3, "累计下切超过上限: {max_cut}");
        // 只降不升（基础版）
        for (fa, fb) in before.iter().zip(&a) {
            for (&x, &y) in fa.iter().zip(fb) {
                assert!(y <= x + 1e-4, "冰川侵蚀不应抬升地形");
            }
        }
    }

    #[test]
    fn snowline_controls_where_glacial_acts() {
        let res = 32;
        let mut high = mountain_faces(res);
        let mut none = mountain_faces(res);
        let before = high.clone();
        let p_high = GlacialParams {
            snowline_m: 1200.0,
            ..Default::default()
        };
        let p_none = GlacialParams {
            snowline_m: 9000.0,
            lat_falloff: 0.0,
            ..Default::default()
        };
        simulate_glacial(&mut high, res, 6_371_000.0, 0.0, &p_high);
        simulate_glacial(&mut none, res, 6_371_000.0, 0.0, &p_none);
        let (changed_high, _, _) = diff(&before, &high);
        let (changed_none, _, _) = diff(&before, &none);
        assert!(changed_high > 0, "低雪线应有侵蚀");
        assert_eq!(changed_none, 0, "雪线高于所有山峰时不应有侵蚀");
    }

    #[test]
    fn zero_intensity_is_noop() {
        let res = 24;
        let mut a = mountain_faces(res);
        let before = a.clone();
        let p = GlacialParams {
            intensity: 0.0,
            ..Default::default()
        };
        simulate_glacial(&mut a, res, 6_371_000.0, 0.0, &p);
        assert_eq!(a, before);
    }
}
