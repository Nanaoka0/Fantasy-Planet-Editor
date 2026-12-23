//! 图层模拟的写回层：按图层栈顺序执行已启用图层 → 叠加加权增量 → 快照 → 写回脏矩形。
//!
//! 语义：
//! - 图层栈本身不改高度场；只有调用本函数（界面上的「开启模拟」）才会写回；
//! - 每层的最终权重 = `layer.strength × 蒙版权重`；权重为 0 的 texel 增量严格为 0，
//!   量化后逐字节不变；
//! - 各层依次在**当前**高度（含前面图层的效果）上运行，层内算法在显示分辨率上跑
//!   （河流层内部仍按 `core_res ≤ 2048` 模拟再升采样增量）；
//! - 整次模拟只产生一次 `StrokeRecorder` 快照，调用方 `finish()` 后作为**一步**撤销。

use std::time::Instant;

use crate::edit::undo::StrokeRecorder;
use crate::gen::hydrology::RiverNetwork;
use crate::gen::layers::glacial::simulate_glacial;
use crate::gen::layers::wind::simulate_wind;
use crate::gen::layers::{weight_grid, LayerParams, LayerStack};
use crate::gen::pipeline;
use crate::planet::cube::Face;
use crate::planet::height::{DirtyRect, HeightField};
use crate::planet::region::RegionMask;

/// 单个图层的执行摘要（日志 / 界面提示用）。
#[derive(Clone, Debug)]
pub struct LayerReport {
    /// 图层在栈中的下标。
    pub index: usize,
    /// 图层类型。
    pub kind: crate::gen::layers::LayerKind,
    /// 界面显示名（空则用类型名）。
    pub name: String,
    /// 非零增量的 texel 数（量化前）。
    pub moved_texels: u64,
    /// 该层耗时（毫秒）。
    pub ms: f32,
}

/// 一次图层模拟实际写入的结果摘要。
#[derive(Clone, Debug)]
pub struct AppliedLayers {
    /// 每个面实际被改动的包围盒（空表示该面未写）。
    pub rects: [DirtyRect; 6],
    /// 量化后实际发生变化的 texel 数。
    pub changed_texels: u64,
    /// 变化 texel 中的最大高度变化（米，绝对值）。
    pub max_delta_m: f32,
    /// 变化 texel 的平均高度变化（米，绝对值）。
    pub mean_delta_m: f32,
    /// 各启用图层的执行摘要（按执行顺序）。
    pub layers: Vec<LayerReport>,
    /// 最后一个执行的河流层产出的河网（没有河流层时为 `None`）。
    pub network: Option<RiverNetwork>,
    /// 整次模拟耗时（毫秒）。
    pub sim_ms: f32,
}

impl Default for AppliedLayers {
    fn default() -> Self {
        Self {
            rects: [DirtyRect::EMPTY; 6],
            changed_texels: 0,
            max_delta_m: 0.0,
            mean_delta_m: 0.0,
            layers: Vec::new(),
            network: None,
            sim_ms: 0.0,
        }
    }
}

impl AppliedLayers {
    pub fn is_empty(&self) -> bool {
        self.rects.iter().all(|r| r.is_empty())
    }
}

/// 在当前高度场上执行整个图层栈并写回。
///
/// `stack` 中 `enabled == false` 的图层跳过；蒙版规则（选区/海拔/坡度/手绘/海陆）
/// 在每层执行前基于当时的地形求权重。`recorder` 在写回前快照所有将被改动的 tile。
pub fn apply_layers(
    field: &mut HeightField,
    stack: &LayerStack,
    planet_radius_m: f32,
    sea_level_m: f32,
    selection: Option<&RegionMask>,
    recorder: &mut StrokeRecorder,
) -> AppliedLayers {
    let total_started = Instant::now();
    let res = field.res();
    let range = field.range();
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: res,
        y1: res,
    };

    // 读回当前高度（米）：模拟读写的都是权威高度场里的量化值，保证结果可复现。
    let before_q: Vec<Vec<u16>> = Face::ALL
        .iter()
        .map(|&f| field.face(f).read_region(full))
        .collect();
    let mut faces: Vec<Vec<f32>> = before_q
        .iter()
        .map(|q| q.iter().map(|&v| range.to_meters(v)).collect())
        .collect();

    let mut out = AppliedLayers::default();
    let radius_m = planet_radius_m.max(1.0);
    let r = res as usize;

    for (index, layer) in stack.layers.iter().enumerate() {
        if !layer.enabled {
            continue;
        }
        let strength = layer.strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            out.layers.push(LayerReport {
                index,
                kind: layer.kind,
                name: layer.name.clone(),
                moved_texels: 0,
                ms: 0.0,
            });
            continue;
        }
        let layer_started = Instant::now();
        let weights = weight_grid(layer, &faces, res, radius_m, sea_level_m, selection);
        // 权重全为 0（例如蒙版来源缺失或反选后全空）：直接跳过，不跑算法。
        let any_weight = weights
            .iter()
            .any(|f| f.iter().any(|&w| w > 0.0));
        if !any_weight {
            out.layers.push(LayerReport {
                index,
                kind: layer.kind,
                name: layer.name.clone(),
                moved_texels: 0,
                ms: layer_started.elapsed().as_secs_f32() * 1000.0,
            });
            continue;
        }

        // 在当前高度（含前面图层的效果）的副本上跑本层算法，得到未加权增量。
        let mut work = faces.clone();
        match &layer.params {
            LayerParams::River(p) => {
                let scaled = p.scaled(radius_m);
                let (sim, _ms) = pipeline::simulate_rivers_on_display(
                    &mut work,
                    res,
                    radius_m,
                    sea_level_m,
                    &scaled,
                );
                out.network = Some(sim.network);
            }
            LayerParams::Wind(p) => {
                simulate_wind(&mut work, res, radius_m, sea_level_m, p);
            }
            LayerParams::Glacial(p) => {
                simulate_glacial(&mut work, res, radius_m, sea_level_m, p);
            }
        }

        // 按「图层强度 × 蒙版权重」把增量叠加回当前高度。
        let mut moved = 0u64;
        for fi in 0..6 {
            let dst = &mut faces[fi];
            let src = &work[fi];
            let w = &weights[fi];
            for i in 0..r * r {
                let delta = src[i] - dst[i];
                if delta == 0.0 || !delta.is_finite() {
                    continue;
                }
                let ww = w[i];
                if ww <= 0.0 {
                    continue;
                }
                dst[i] += delta * ww;
                moved += 1;
            }
        }
        out.layers.push(LayerReport {
            index,
            kind: layer.kind,
            name: layer.name.clone(),
            moved_texels: moved,
            ms: layer_started.elapsed().as_secs_f32() * 1000.0,
        });
    }

    // 量化并与旧值比较，求每个面真正变化的包围盒。
    let mut rects = [DirtyRect::EMPTY; 6];
    let mut changed = 0u64;
    let mut max_delta = 0.0f32;
    let mut sum_abs_delta = 0.0f64;
    let mut new_q: Vec<Vec<u16>> = Vec::with_capacity(6);
    for (fi, f) in faces.iter().enumerate() {
        let mut q = Vec::with_capacity(f.len());
        let mut x0 = res;
        let mut y0 = res;
        let mut x1 = 0u32;
        let mut y1 = 0u32;
        for y in 0..res {
            for x in 0..res {
                let idx = y as usize * r + x as usize;
                let v = range.to_u16(f[idx]);
                if v != before_q[fi][idx] {
                    changed += 1;
                    let dm = (range.to_meters(v) - range.to_meters(before_q[fi][idx])).abs();
                    max_delta = max_delta.max(dm);
                    sum_abs_delta += dm as f64;
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x + 1);
                    y1 = y1.max(y + 1);
                }
                q.push(v);
            }
        }
        if x1 > x0 && y1 > y0 {
            rects[fi] = DirtyRect { x0, y0, x1, y1 };
        }
        new_q.push(q);
    }
    out.sim_ms = total_started.elapsed().as_secs_f32() * 1000.0;
    if changed == 0 {
        return out;
    }

    // 先快照所有受影响的面，再统一写回。
    for (fi, &face) in Face::ALL.iter().enumerate() {
        let rect = rects[fi];
        if !rect.is_empty() {
            recorder.capture(field, face, rect);
        }
    }
    for (fi, &face) in Face::ALL.iter().enumerate() {
        let rect = rects[fi];
        if rect.is_empty() {
            continue;
        }
        let mut data = Vec::with_capacity(rect.area() as usize);
        for y in rect.y0..rect.y1 {
            let row = y as usize * r;
            for x in rect.x0..rect.x1 {
                data.push(new_q[fi][row + x as usize]);
            }
        }
        field.face_mut(face).write_region(rect, &data);
    }
    out.rects = rects;
    out.changed_texels = changed;
    out.max_delta_m = max_delta;
    out.mean_delta_m = if changed > 0 {
        (sum_abs_delta / changed as f64) as f32
    } else {
        0.0
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::undo::{UndoStack, TILE};
    use crate::gen::layers::wind::WindParams;
    use crate::gen::layers::{glacial::GlacialParams, Layer, LayerKind, MaskSource};
    use crate::planet::cube::dir_from_texel;
    use crate::planet::height::HeightRange;
    use crate::planet::mask::RasterMask;
    use glam::Vec3;

    const R: f32 = 6_371_000.0;
    const RES: u32 = 48;

    fn sample_field(res: u32) -> HeightField {
        let mut field = HeightField::with_range(res, 4, HeightRange::DEFAULT);
        let faces: Vec<Vec<f32>> = Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; (res * res) as usize];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        // 足够起伏的高地（风蚀/冰川都能作用）
                        let h = 2600.0 + 1500.0 * d.z - 700.0 * d.y
                            + 900.0 * (d.x * 3.1).sin() * (d.z * 2.3).cos()
                            + 500.0 * (d.y * 4.0).cos();
                        data[(y * res + x) as usize] = h;
                    }
                }
                data
            })
            .collect();
        field.set_all_meters(&faces);
        field
    }

    fn snapshot(field: &HeightField) -> Vec<Vec<u16>> {
        let full = DirtyRect {
            x0: 0,
            y0: 0,
            x1: field.res(),
            y1: field.res(),
        };
        Face::ALL
            .iter()
            .map(|&f| field.face(f).read_region(full))
            .collect()
    }

    fn wind_only(intensity: f32) -> LayerStack {
        let mut stack = LayerStack::default();
        let idx = stack.add(LayerKind::Wind);
        let layer = &mut stack.layers[idx];
        layer.strength = 1.0;
        if let LayerParams::Wind(p) = &mut layer.params {
            *p = WindParams {
                intensity,
                iterations: 2,
                max_change_m: 60.0,
                ..Default::default()
            };
        }
        stack.dirty = false;
        stack
    }

    fn all_layers() -> LayerStack {
        let mut stack = LayerStack::default();
        let w = stack.add(LayerKind::Wind);
        let g = stack.add(LayerKind::Glacial);
        let r = stack.add(LayerKind::River);
        stack.layers[w].strength = 0.8;
        stack.layers[g].strength = 0.8;
        stack.layers[r].strength = 0.8;
        if let LayerParams::Glacial(p) = &mut stack.layers[g].params {
            *p = GlacialParams {
                snowline_m: 1500.0,
                max_incision_m: 120.0,
                iterations: 2,
                ..Default::default()
            };
        }
        if let LayerParams::River(p) = &mut stack.layers[r].params {
            p.hydrology.river_fraction = 0.006;
            p.hydrology.min_cells = 2.0;
            p.iterations = 3;
        }
        stack.dirty = false;
        stack
    }

    #[test]
    fn simulation_changes_terrain_and_undo_is_exact_one_step() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let stack = all_layers();
        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, None, &mut rec);
        assert!(!applied.is_empty(), "模拟应当改动地形");
        assert_eq!(applied.layers.len(), 3);
        assert!(applied.layers.iter().all(|l| l.moved_texels > 0));
        assert!(applied.network.is_some(), "河流层应产出河网");
        let after = snapshot(&field);
        assert!(before != after);

        let stroke = rec.finish();
        for t in &stroke.tiles {
            assert_eq!(t.rect.x0 % TILE, 0);
            assert_eq!(t.rect.y0 % TILE, 0);
        }
        let mut undo = UndoStack::default();
        undo.record(stroke);
        assert_eq!(undo.len(), 1, "一次图层模拟只占一步撤销");
        undo.undo(&mut field).expect("应可撤销");
        assert_eq!(snapshot(&field), before, "撤销没有逐字节还原");
        undo.redo(&mut field).expect("应可重做");
        assert_eq!(snapshot(&field), after, "重做没有恢复模拟结果");
    }

    #[test]
    fn dirty_rects_cover_every_change() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let stack = all_layers();
        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, None, &mut rec);
        assert!(!applied.is_empty());
        let after = snapshot(&field);
        for (fi, &face) in Face::ALL.iter().enumerate() {
            let rect = applied.rects[fi];
            let mut changed_any = false;
            for y in 0..RES {
                for x in 0..RES {
                    let i = (y * RES + x) as usize;
                    if before[fi][i] != after[fi][i] {
                        changed_any = true;
                        assert!(
                            !rect.is_empty()
                                && x >= rect.x0
                                && x < rect.x1
                                && y >= rect.y0
                                && y < rect.y1,
                            "face={face:?} ({x},{y}) 改动不在脏矩形内"
                        );
                    }
                }
            }
            assert_eq!(changed_any, !rect.is_empty());
        }
    }

    #[test]
    fn disabled_empty_or_zero_strength_layers_do_not_touch_terrain() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);

        // 空栈
        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &LayerStack::default(), R, 0.0, None, &mut rec);
        assert!(applied.is_empty());
        assert!(rec.finish().is_empty());
        assert_eq!(snapshot(&field), before);

        // 启用的图层但强度为 0
        let mut stack = wind_only(0.8);
        stack.layers[0].strength = 0.0;
        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, None, &mut rec);
        assert!(applied.is_empty());
        assert!(rec.finish().is_empty());
        assert_eq!(snapshot(&field), before);

        // 关闭的图层
        let mut stack = wind_only(0.8);
        stack.layers[0].enabled = false;
        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, None, &mut rec);
        assert!(applied.is_empty());
        assert_eq!(snapshot(&field), before);
    }

    #[test]
    fn mask_outside_is_byte_identical() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let mut stack = wind_only(0.9);
        let layer = &mut stack.layers[0];
        let mut painted = RasterMask::new(48);
        painted.paint_dab(Vec3::Z, 0.55, 1.0);
        layer.mask.source = MaskSource::Painted;
        layer.mask.painted = Some(painted);

        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, None, &mut rec);
        assert!(!applied.is_empty(), "蒙版内应发生改动");
        let after = snapshot(&field);

        // -Z 面远离 +Z 的圆斑，整面必须逐字节不变。
        let nz = Face::Nz as usize;
        assert_eq!(before[nz], after[nz], "-Z 面在蒙版外却被改动");
        // +Z 面中心附近必须有改动。
        let pz = Face::Pz as usize;
        assert!(before[pz] != after[pz], "+Z 面蒙版内没有改动");
        // 至少有一个面完全没变（证明蒙版确实限制了范围）。
        let untouched = (0..6)
            .filter(|&fi| before[fi] == after[fi])
            .count();
        assert!(untouched >= 3, "蒙版外改动过多，只有 {untouched} 个面未变");
    }

    #[test]
    fn selection_mask_limits_changes_to_selection() {
        use crate::planet::region::{CameraView, RegionMask};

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
        let sel = RegionMask::from_screen_rect(view, [-0.35, -0.35, 0.35, 0.35]).unwrap();
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let mut stack = wind_only(0.9);
        stack.layers[0].mask.source = MaskSource::Selection;
        stack.layers[0].mask.softness = 0.0;

        let mut rec = StrokeRecorder::new();
        let applied = apply_layers(&mut field, &stack, R, 0.0, Some(&sel), &mut rec);
        assert!(!applied.is_empty());
        let after = snapshot(&field);
        for (fi, &face) in Face::ALL.iter().enumerate() {
            for y in 0..RES {
                for x in 0..RES {
                    let dir = dir_from_texel(face, x as i32, y as i32, RES);
                    if !sel.contains(dir) {
                        let i = (y * RES + x) as usize;
                        assert_eq!(
                            before[fi][i], after[fi][i],
                            "选区外 ({face:?} {x},{y}) 被改动"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn toggling_reordering_and_strength_change_result() {
        let stack = all_layers();
        let mut field_a = sample_field(RES);
        let mut rec = StrokeRecorder::new();
        let _ = apply_layers(&mut field_a, &stack, R, 0.0, None, &mut rec);
        let base = snapshot(&field_a);

        // 关闭风蚀层 → 结果不同
        let mut no_wind = stack.clone();
        no_wind.layers[0].enabled = false;
        let mut field_b = sample_field(RES);
        let mut rec = StrokeRecorder::new();
        let _ = apply_layers(&mut field_b, &no_wind, R, 0.0, None, &mut rec);
        assert_ne!(snapshot(&field_b), base, "关闭图层后结果应不同");

        // 交换风蚀与冰川顺序 → 结果不同（顺序生效）
        let mut reordered = stack.clone();
        reordered.layers.swap(0, 1);
        let mut field_c = sample_field(RES);
        let mut rec = StrokeRecorder::new();
        let _ = apply_layers(&mut field_c, &reordered, R, 0.0, None, &mut rec);
        assert_ne!(snapshot(&field_c), base, "图层顺序应影响结果");

        // 降低强度 → 变化量更小
        let mut weak = stack.clone();
        weak.layers[0].strength = 0.2;
        let mut field_d = sample_field(RES);
        let mut rec = StrokeRecorder::new();
        let _ = apply_layers(&mut field_d, &weak, R, 0.0, None, &mut rec);
        let base_before = sample_field(RES);
        let q0 = snapshot(&base_before);
        let sum_diff = |q: &Vec<Vec<u16>>, field: &HeightField| -> f64 {
            let range = field.range();
            q.iter()
                .flatten()
                .zip(q0.iter().flatten())
                .map(|(&a, &b)| (range.to_meters(a) - range.to_meters(b)).abs() as f64)
                .sum()
        };
        let weak_sum = sum_diff(&snapshot(&field_d), &field_d);
        let full_sum = sum_diff(&base, &field_a);
        assert!(
            weak_sum < full_sum,
            "降低图层强度应减小总变化: {weak_sum} vs {full_sum}"
        );
    }

    #[test]
    fn simulation_is_deterministic() {
        let stack = all_layers();
        let mut a = sample_field(RES);
        let mut b = sample_field(RES);
        let mut ra = StrokeRecorder::new();
        let mut rb = StrokeRecorder::new();
        let sa = apply_layers(&mut a, &stack, R, 0.0, None, &mut ra);
        let sb = apply_layers(&mut b, &stack, R, 0.0, None, &mut rb);
        assert_eq!(snapshot(&a), snapshot(&b), "图层模拟必须逐位确定");
        assert_eq!(sa.changed_texels, sb.changed_texels);
        assert_eq!(sa.layers.len(), sb.layers.len());
        for (la, lb) in sa.layers.iter().zip(&sb.layers) {
            assert_eq!(la.moved_texels, lb.moved_texels);
        }
    }

    #[test]
    fn river_layer_preset_and_flow_change_result() {
        let mut base = LayerStack::default();
        let idx = base.add(LayerKind::River);
        base.layers[idx].strength = 1.0;
        if let LayerParams::River(p) = &mut base.layers[idx].params {
            p.hydrology.river_fraction = 0.006;
            p.hydrology.min_cells = 2.0;
        }
        let mut a = sample_field(RES);
        let mut ra = StrokeRecorder::new();
        let _ = apply_layers(&mut a, &base, R, 0.0, None, &mut ra);

        let mut strong = base.clone();
        if let LayerParams::River(p) = &mut strong.layers[idx].params {
            p.flow.precipitation_scale = 3.0;
            p.iterations = 5;
        }
        let mut b = sample_field(RES);
        let mut rb = StrokeRecorder::new();
        let _ = apply_layers(&mut b, &strong, R, 0.0, None, &mut rb);
        assert_ne!(snapshot(&a), snapshot(&b), "流量/迭代不同应产生不同地形");

        // 图层类型与默认参数一致
        let l = Layer::new(1, LayerKind::River);
        assert_eq!(l.kind, LayerKind::River);
    }
}
