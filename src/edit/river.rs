//! 河流生成的写回层：在 CPU 权威高度场上跑河流演化 → 快照 → 写回脏矩形。
//!
//! 计算在 `gen::hydrology::simulate_rivers` / `gen::pipeline::simulate_rivers_on_display`
//! （纯函数，只依赖高度场），这里负责把结果量化落回 `HeightField`，并在写回前
//! 按 64×64 tile 快照，使整次河流生成作为**一步**撤销。

use crate::edit::undo::StrokeRecorder;
use crate::gen::hydrology::{RiverNetwork, RiverSimParams};
use crate::gen::pipeline;
use crate::planet::cube::Face;
use crate::planet::height::{DirtyRect, HeightField};

/// 一次河流生成实际写入的结果摘要。
#[derive(Clone, Debug)]
pub struct AppliedRivers {
    /// 每个面实际被改动的包围盒（空表示该面未写）。
    pub rects: [DirtyRect; 6],
    /// 量化后实际发生变化的 texel 数。
    pub changed_texels: u64,
    /// 更新后的河网（含流量、下切/淤积量）。
    pub network: RiverNetwork,
    /// 模拟统计（米 × 节点数近似）。
    pub eroded_cells_m: f64,
    pub deposited_cells_m: f64,
    /// 模拟耗时（毫秒）。
    pub sim_ms: f32,
}

impl Default for AppliedRivers {
    fn default() -> Self {
        Self {
            rects: [DirtyRect::EMPTY; 6],
            changed_texels: 0,
            network: RiverNetwork::default(),
            eroded_cells_m: 0.0,
            deposited_cells_m: 0.0,
            sim_ms: 0.0,
        }
    }
}

impl AppliedRivers {
    pub fn is_empty(&self) -> bool {
        self.rects.iter().all(|r| r.is_empty())
    }
}

/// 在当前高度场上执行一次河流演化并写回。
///
/// `params` 应已按星球半径缩放（`RiverSimParams::scaled`）。
/// `recorder` 在写回前快照所有将被改动的 tile；调用方 `finish()` 后作为一步入栈。
pub fn apply_rivers(
    field: &mut HeightField,
    params: &RiverSimParams,
    planet_radius_m: f32,
    sea_level_m: f32,
    recorder: &mut StrokeRecorder,
) -> AppliedRivers {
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

    let (sim, sim_ms) =
        pipeline::simulate_rivers_on_display(&mut faces, res, planet_radius_m, sea_level_m, params);
    let mut out = AppliedRivers {
        network: sim.network,
        eroded_cells_m: sim.eroded_cells_m,
        deposited_cells_m: sim.deposited_cells_m,
        sim_ms,
        ..Default::default()
    };
    if sim.changed_texels == 0 {
        return out;
    }

    // 量化并与旧值比较，求每个面真正变化的包围盒。
    let r = res as usize;
    let mut rects = [DirtyRect::EMPTY; 6];
    let mut changed = 0u64;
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::undo::{UndoStack, TILE};
    use crate::gen::hydrology::RiverPreset;
    use crate::planet::cube::dir_from_texel;
    use crate::planet::height::HeightRange;

    const R: f32 = 6_371_000.0;
    const RES: u32 = 64;

    fn sample_field(res: u32) -> HeightField {
        let mut field = HeightField::with_range(res, 4, HeightRange::DEFAULT);
        let faces: Vec<Vec<f32>> = Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; (res * res) as usize];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        let h = 1800.0 * d.z - 900.0 * d.y
                            + 700.0 * (d.x * 2.1).sin() * (d.z * 1.3).cos()
                            + 300.0;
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

    fn params() -> RiverSimParams {
        let mut p = RiverSimParams::default().scaled(R);
        RiverPreset::Mature.apply_to(&mut p);
        p.hydrology.river_fraction = 0.004;
        p.hydrology.min_cells = 2.0;
        p
    }

    #[test]
    fn rivers_change_terrain_and_undo_is_exact_one_step() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let mut rec = StrokeRecorder::new();
        let applied = apply_rivers(&mut field, &params(), R, 0.0, &mut rec);
        assert!(!applied.is_empty(), "河流应当改动地形");
        assert!(!applied.network.is_empty());
        let after = snapshot(&field);
        assert!(before != after);

        let stroke = rec.finish();
        for t in &stroke.tiles {
            assert_eq!(t.rect.x0 % TILE, 0);
            assert_eq!(t.rect.y0 % TILE, 0);
        }
        let mut stack = UndoStack::default();
        stack.record(stroke);
        assert_eq!(stack.len(), 1, "一次河流生成只占一步撤销");
        stack.undo(&mut field).expect("应可撤销");
        assert_eq!(snapshot(&field), before, "撤销没有逐字节还原");
        stack.redo(&mut field).expect("应可重做");
        assert_eq!(snapshot(&field), after, "重做没有恢复河流生成结果");
    }

    #[test]
    fn dirty_rects_cover_every_change() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let mut rec = StrokeRecorder::new();
        let applied = apply_rivers(&mut field, &params(), R, 0.0, &mut rec);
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
    fn river_bed_never_cuts_below_sea_level_and_is_deterministic() {
        let mut a = sample_field(RES);
        let mut b = sample_field(RES);
        let p = params();
        let mut ra = StrokeRecorder::new();
        let mut rb = StrokeRecorder::new();
        let sa = apply_rivers(&mut a, &p, R, 0.0, &mut ra);
        let sb = apply_rivers(&mut b, &p, R, 0.0, &mut rb);
        assert_eq!(snapshot(&a), snapshot(&b), "河流模拟必须逐位确定");
        assert_eq!(sa.changed_texels, sb.changed_texels);
        assert_eq!(sa.network.incision_m, sb.network.incision_m);

        // 被下切过的 texel 不应低于海平面。
        let before = snapshot(&sample_field(RES));
        let after = snapshot(&a);
        let range = a.range();
        let mut cut_count = 0usize;
        for fi in 0..6 {
            for i in 0..before[fi].len() {
                let hb = range.to_meters(before[fi][i]);
                let ha = range.to_meters(after[fi][i]);
                if ha < hb - 0.5 {
                    cut_count += 1;
                    assert!(ha >= -0.1, "河床被切到海平面以下: {ha} m");
                }
            }
        }
        assert!(cut_count > 0, "没有任何下切");
    }

    #[test]
    fn stronger_flow_cuts_deeper_and_presets_differ() {
        let mut a = sample_field(RES);
        let mut b = sample_field(RES);
        let mut pa = params();
        let mut pb = params();
        pa.flow.precipitation_scale = 0.3;
        pb.flow.precipitation_scale = 3.0;
        let mut ra = StrokeRecorder::new();
        let mut rb = StrokeRecorder::new();
        let sa = apply_rivers(&mut a, &pa, R, 0.0, &mut ra);
        let sb = apply_rivers(&mut b, &pb, R, 0.0, &mut rb);
        assert!(
            sb.eroded_cells_m >= sa.eroded_cells_m,
            "流量更大应下切不更少: {} vs {}",
            sb.eroded_cells_m,
            sa.eroded_cells_m
        );

        let mut c = sample_field(RES);
        let mut pc = params();
        RiverPreset::Youthful.apply_to(&mut pc);
        let mut rc = StrokeRecorder::new();
        let _ = apply_rivers(&mut c, &pc, R, 0.0, &mut rc);
        assert!(snapshot(&a) != snapshot(&c), "不同预设应产生不同地形");
    }
}
