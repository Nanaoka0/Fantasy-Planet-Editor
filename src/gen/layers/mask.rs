//! 图层蒙版采样与权重网格。
//!
//! `weight_at` 是单点纯函数（测试、蒙版视图预览用）；
//! `weight_grid` 在给定显示分辨率上并行计算「图层强度 × 蒙版权重」六面网格，
//! 执行图层时用它把增量逐 texel 缩放：权重为 0 的 texel 增量严格为 0。

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::layers::{Layer, LayerMask, MaskSource};
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::region::RegionMask;

/// 单点蒙版采样所需的上下文（都相对当前地形）。
#[derive(Clone, Copy)]
pub struct MaskSampleCtx<'a> {
    pub dir: Vec3,
    /// 相对海平面的高度（米）：`h - sea_level_m`。
    pub height_above_sea_m: f32,
    /// 地表坡度（度）。
    pub slope_deg: f32,
    /// 当前通用选区（`MaskSource::Selection` 时使用）。
    pub selection: Option<&'a RegionMask>,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 计算某个球面方向处的蒙版权重（已含 `invert`，未乘图层 `strength`），值域 `[0, 1]`。
pub fn weight_at(mask: &LayerMask, ctx: &MaskSampleCtx) -> f32 {
    let soft = mask.softness.clamp(0.0, 1.0);
    let w = match mask.source {
        MaskSource::None => 1.0,
        MaskSource::Selection => match ctx.selection {
            Some(sel) => {
                if soft <= 0.0 {
                    if sel.contains(ctx.dir) {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let feather = (soft * sel.short_side_rad() * 0.5).max(1e-5);
                    let d = sel.edge_distance(ctx.dir);
                    smoothstep(0.0, feather, d)
                }
            }
            None => 0.0,
        },
        MaskSource::Painted => match &mask.painted {
            Some(p) => p.sample(ctx.dir).clamp(0.0, 1.0),
            None => 0.0,
        },
        MaskSource::Elevation => {
            let lo = mask.elevation_min_m.min(mask.elevation_max_m);
            let hi = mask.elevation_min_m.max(mask.elevation_max_m);
            let h = ctx.height_above_sea_m;
            let feather = (hi - lo).max(1.0) * soft * 0.5;
            if feather <= 0.0 {
                if h >= lo && h <= hi {
                    1.0
                } else {
                    0.0
                }
            } else {
                smoothstep(lo - feather, lo, h) * (1.0 - smoothstep(hi, hi + feather, h))
            }
        }
        MaskSource::Slope => {
            let lo = mask.slope_min_deg.min(mask.slope_max_deg);
            let hi = mask.slope_min_deg.max(mask.slope_max_deg);
            let s = ctx.slope_deg;
            let feather = (hi - lo).max(0.1) * soft * 0.5;
            if feather <= 0.0 {
                if s >= lo && s <= hi {
                    1.0
                } else {
                    0.0
                }
            } else {
                smoothstep(lo - feather, lo, s) * (1.0 - smoothstep(hi, hi + feather, s))
            }
        }
        MaskSource::LandSea => {
            // 过渡带：softness = 1 时约 400 m。
            let band = (soft * 400.0).max(0.0);
            let h = ctx.height_above_sea_m;
            if mask.land_only {
                if band <= 0.0 {
                    if h > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    smoothstep(-band, band, h)
                }
            } else if band <= 0.0 {
                if h <= 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - smoothstep(-band, band, h)
            }
        }
    };
    let w = if mask.invert { 1.0 - w } else { w };
    w.clamp(0.0, 1.0)
}

/// 在六面 `faces`（米，显示分辨率）上计算某图层的最终权重网格
/// `layer.strength × 蒙版权重`（六面，行优先）。
///
/// 蒙版规则（海拔/坡度）读取的是**图层执行前**的地形，与增量叠加顺序无关。
pub fn weight_grid(
    layer: &Layer,
    faces: &[Vec<f32>],
    res: u32,
    radius_m: f32,
    sea_level_m: f32,
    selection: Option<&RegionMask>,
) -> Vec<Vec<f32>> {
    let res = res.max(2);
    let r = res as usize;
    let len = r * r;
    let strength = layer.strength.clamp(0.0, 1.0);
    let mask = &layer.mask;

    // 全局蒙版：常数权重，直接填充（最常见的快路径）。
    if mask.source == MaskSource::None && !mask.invert {
        return (0..6).map(|_| vec![strength; len]).collect();
    }

    let empty = vec![0.0f32; len];
    if strength <= 0.0 {
        return (0..6).map(|_| empty.clone()).collect();
    }
    // 选区 / 手绘来源缺失：权重恒为 0（反选后恒为 1）。
    let missing = (mask.source == MaskSource::Selection && selection.is_none())
        || (mask.source == MaskSource::Painted && mask.painted.is_none());
    if missing {
        let w = if mask.invert { strength } else { 0.0 };
        return (0..6).map(|_| vec![w; len]).collect();
    }

    let cell_m = (radius_m.max(1.0) * std::f32::consts::FRAC_PI_2 / res as f32).max(1e-3);
    let inv_2cell = 1.0 / (2.0 * cell_m);

    Face::ALL
        .par_iter()
        .enumerate()
        .map(|(fi, &face)| {
            let data = &faces[fi];
            let mut out = vec![0.0f32; len];
            for y in 0..r {
                for x in 0..r {
                    let idx = y * r + x;
                    let dir = dir_from_texel(face, x as i32, y as i32, res);
                    let h = data[idx];
                    let slope_deg = if mask.source == MaskSource::Slope {
                        let xl = x.saturating_sub(1);
                        let xr = (x + 1).min(r - 1);
                        let yu = y.saturating_sub(1);
                        let yd = (y + 1).min(r - 1);
                        let dhdx = (data[y * r + xr] - data[y * r + xl]) * inv_2cell;
                        let dhdy = (data[yd * r + x] - data[yu * r + x]) * inv_2cell;
                        dhdx.hypot(dhdy).atan().to_degrees()
                    } else {
                        0.0
                    };
                    let ctx = MaskSampleCtx {
                        dir,
                        height_above_sea_m: h - sea_level_m,
                        slope_deg,
                        selection,
                    };
                    out[idx] = strength * weight_at(mask, &ctx);
                }
            }
            out
        })
        .collect()
}

/// 在 [`weight_grid`] 产出的六面权重图上按球面方向双线性采样（地图模式叠加显示用）。
pub fn sample_weight_grid(grid: &[Vec<f32>], res: u32, dir: Vec3) -> f32 {
    if res < 2 || grid.len() != 6 {
        return 0.0;
    }
    let (face, s, t) = crate::planet::cube::face_st_from_dir(dir);
    let data = &grid[face as usize];
    let r = res as f32;
    let fx = ((s.clamp(-1.0, 1.0) + 1.0) * 0.5 * r - 0.5).clamp(0.0, r - 1.0);
    let fy = ((t.clamp(-1.0, 1.0) + 1.0) * 0.5 * r - 0.5).clamp(0.0, r - 1.0);
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let ri = res as i32;
    let at = |x: i32, y: i32| -> f32 {
        let xx = x.rem_euclid(ri) as usize;
        let yy = y.rem_euclid(ri) as usize;
        data[yy * res as usize + xx]
    };
    let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
    let bot = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
    (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::layers::{LayerKind, LayerMask};
    use crate::planet::cube::Face;
    use crate::planet::mask::RasterMask;
    use crate::planet::region::CameraView;

    fn mask(src: MaskSource) -> LayerMask {
        LayerMask {
            source: src,
            softness: 0.0,
            ..Default::default()
        }
    }

    fn selection_at_z() -> RegionMask {
        let tan_y = (22.5f32.to_radians()).tan();
        let view = CameraView {
            eye: Vec3::new(0.0, 0.0, 3.0),
            right: Vec3::X,
            up: Vec3::Y,
            forward: -Vec3::Z,
            tan_x: tan_y * 1.5,
            tan_y,
            radius_m: 1.0,
        };
        RegionMask::from_screen_rect(view, [-0.4, -0.4, 0.4, 0.4]).unwrap()
    }

    fn ctx<'a>(dir: Vec3, h: f32, slope: f32, sel: Option<&'a RegionMask>) -> MaskSampleCtx<'a> {
        MaskSampleCtx {
            dir,
            height_above_sea_m: h,
            slope_deg: slope,
            selection: sel,
        }
    }

    #[test]
    fn global_mask_is_one_and_invert_flips() {
        let mut m = mask(MaskSource::None);
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 100.0, 10.0, None)), 1.0);
        m.invert = true;
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 100.0, 10.0, None)), 0.0);
    }

    #[test]
    fn selection_mask_is_zero_outside_and_feathers_inside() {
        let sel = selection_at_z();
        let m = mask(MaskSource::Selection);
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 100.0, 0.0, Some(&sel))), 1.0);
        assert_eq!(weight_at(&m, &ctx(-Vec3::Z, 100.0, 0.0, Some(&sel))), 0.0);
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 100.0, 0.0, None)), 0.0);

        // 羽化：靠近边界处介于 0 与 1 之间
        let mut soft = m.clone();
        soft.softness = 0.8;
        let b = sel.sample_boundary(8)[0];
        let w = weight_at(&soft, &ctx(b, 100.0, 0.0, Some(&sel)));
        assert!(w < 0.6, "边界处应被羽化: {w}");
        // 羽化不会漏到选区外
        assert_eq!(weight_at(&soft, &ctx(-Vec3::Z, 100.0, 0.0, Some(&sel))), 0.0);
    }

    #[test]
    fn painted_mask_uses_raster_sampling() {
        let mut painted = RasterMask::new(32);
        painted.paint_dab(Vec3::Z, 0.4, 1.0);
        let m = LayerMask {
            source: MaskSource::Painted,
            painted: Some(painted),
            ..Default::default()
        };
        assert!(weight_at(&m, &ctx(Vec3::Z, 0.0, 0.0, None)) > 0.9);
        assert_eq!(weight_at(&m, &ctx(-Vec3::Z, 0.0, 0.0, None)), 0.0);
        // 反选后全局变 1、圆斑中心变 0
        let mut inv = m.clone();
        inv.invert = true;
        assert!(weight_at(&inv, &ctx(Vec3::Z, 0.0, 0.0, None)) < 0.1);
        assert_eq!(weight_at(&inv, &ctx(-Vec3::Z, 0.0, 0.0, None)), 1.0);
    }

    #[test]
    fn elevation_slope_and_landsea_rules() {
        let m = LayerMask {
            source: MaskSource::Elevation,
            elevation_min_m: 500.0,
            elevation_max_m: 2000.0,
            softness: 0.0,
            ..Default::default()
        };
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 100.0, 0.0, None)), 0.0);
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 1000.0, 0.0, None)), 1.0);
        assert_eq!(weight_at(&m, &ctx(Vec3::Z, 2500.0, 0.0, None)), 0.0);

        let mut ms = m.clone();
        ms.source = MaskSource::Slope;
        ms.slope_min_deg = 10.0;
        ms.slope_max_deg = 30.0;
        assert_eq!(weight_at(&ms, &ctx(Vec3::Z, 0.0, 5.0, None)), 0.0);
        assert_eq!(weight_at(&ms, &ctx(Vec3::Z, 0.0, 20.0, None)), 1.0);
        assert_eq!(weight_at(&ms, &ctx(Vec3::Z, 0.0, 40.0, None)), 0.0);

        let mut ml = m.clone();
        ml.source = MaskSource::LandSea;
        ml.land_only = true;
        assert_eq!(weight_at(&ml, &ctx(Vec3::Z, 100.0, 0.0, None)), 1.0);
        assert_eq!(weight_at(&ml, &ctx(Vec3::Z, -100.0, 0.0, None)), 0.0);
        ml.land_only = false;
        assert_eq!(weight_at(&ml, &ctx(Vec3::Z, 100.0, 0.0, None)), 0.0);
        assert_eq!(weight_at(&ml, &ctx(Vec3::Z, -100.0, 0.0, None)), 1.0);
    }

    #[test]
    fn weight_grid_global_fast_path_and_zero_when_mask_missing() {
        let res = 16u32;
        let faces: Vec<Vec<f32>> = (0..6).map(|_| vec![100.0; (res * res) as usize]).collect();
        let layer = Layer::new(1, LayerKind::Wind);
        let g = weight_grid(&layer, &faces, res, 6_371_000.0, 0.0, None);
        assert_eq!(g.len(), 6);
        assert!(g.iter().flatten().all(|&w| (w - layer.strength).abs() < 1e-6));

        let mut sel_layer = layer.clone();
        sel_layer.mask.source = MaskSource::Selection;
        let g0 = weight_grid(&sel_layer, &faces, res, 6_371_000.0, 0.0, None);
        assert!(g0.iter().flatten().all(|&w| w == 0.0), "没有选区时应恒为 0");

        let mut painted_layer = layer.clone();
        painted_layer.mask.source = MaskSource::Painted;
        let g1 = weight_grid(&painted_layer, &faces, res, 6_371_000.0, 0.0, None);
        assert!(g1.iter().flatten().all(|&w| w == 0.0), "没有手绘蒙版时应恒为 0");

        // 选区网格：中心 +Z 附近有权重，-Z 附近为 0
        let sel = selection_at_z();
        sel_layer.mask.softness = 0.0;
        let g2 = weight_grid(&sel_layer, &faces, res, 6_371_000.0, 0.0, Some(&sel));
        let z = dir_from_texel(Face::Pz, (res / 2) as i32, (res / 2) as i32, res);
        assert!(sel.contains(z));
        assert!(g2[Face::Pz as usize][((res / 2) * res + res / 2) as usize] > 0.0);
        assert!(g2[Face::Nz as usize].iter().all(|&w| w == 0.0));
    }
}
