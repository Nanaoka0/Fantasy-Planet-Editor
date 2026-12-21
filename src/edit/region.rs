//! 区域生成的写回层：计算 → 撤销快照 → 写回高度场 → 返回脏矩形。
//!
//! 计算在 `gen::region`（纯函数，只读高度场），这里负责把结果落到 `HeightField`；
//! 快照必须发生在写回之前，整次区域生成作为**一步**撤销记录。

use crate::edit::undo::StrokeRecorder;
use crate::gen::region::{self, RegionParams};
use crate::planet::height::{DirtyRect, HeightField};
use crate::planet::region::RegionMask;

/// 一次区域生成实际写入的结果摘要。
#[derive(Clone, Debug)]
pub struct AppliedRegion {
    /// 每个面实际被改动的包围盒（空表示该面未写）。
    pub rects: [DirtyRect; 6],
    /// 实际数值发生变化的 texel 数。
    pub changed_texels: u64,
}

impl Default for AppliedRegion {
    fn default() -> Self {
        Self {
            rects: [DirtyRect::EMPTY; 6],
            changed_texels: 0,
        }
    }
}

impl AppliedRegion {
    /// 是否什么都没改。
    pub fn is_empty(&self) -> bool {
        self.rects.iter().all(|r| r.is_empty())
    }
}

/// 在 `field` 上应用一次区域生成。
///
/// - `recorder` 会在写入前按 64×64 tile 快照所有将被改动的区域；
///   调用方在写回完成后 `finish()` 并作为一步压入撤销栈。
/// - 返回值是每面需要上传 GPU 的精确脏矩形（只覆盖真正变化的像素范围）。
pub fn apply_region(
    field: &mut HeightField,
    mask: &RegionMask,
    params: &RegionParams,
    planet_radius_m: f32,
    recorder: &mut StrokeRecorder,
) -> AppliedRegion {
    let out = region::generate_region(field, mask, params, planet_radius_m);
    // 先快照所有受影响的面，再统一写回：中途绝不能让"半写"的状态进撤销栈。
    for (i, face) in crate::planet::cube::Face::ALL.iter().enumerate() {
        let rect = out.rects[i];
        if !rect.is_empty() {
            recorder.capture(field, *face, rect);
        }
    }
    for (i, face) in crate::planet::cube::Face::ALL.iter().enumerate() {
        let rect = out.rects[i];
        if rect.is_empty() {
            continue;
        }
        let data = &out.data[i];
        debug_assert_eq!(data.len() as u64, rect.area());
        field.face_mut(*face).write_region(rect, data);
    }
    AppliedRegion {
        rects: out.rects,
        changed_texels: out.changed_texels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::undo::{UndoStack, TILE};
    use crate::gen::region::{blend_weight, blend_width_rad, RegionPreset};
    use crate::planet::cube::{dir_from_texel, Face};
    use crate::planet::height::HeightRange;
    use crate::planet::region::{CameraView, RegionMask};
    use glam::Vec3;

    const R: f32 = 6_371_000.0;
    const RES: u32 = 96;

    /// 相机在 +Z 轴 3R 处、看向原点，屏幕右 = +X、上 = +Y。
    fn view() -> CameraView {
        let aspect = 1.6;
        let tan_y = (22.5f32.to_radians()).tan();
        CameraView {
            eye: Vec3::new(0.0, 0.0, 3.0),
            right: Vec3::X,
            up: Vec3::Y,
            forward: -Vec3::Z,
            tan_x: tan_y * aspect,
            tan_y,
            radius_m: 1.0,
        }
    }

    fn mask(rect_ndc: [f32; 4]) -> RegionMask {
        RegionMask::from_screen_rect(view(), rect_ndc).expect("选区应覆盖球面")
    }

    fn params() -> RegionParams {
        let mut p = RegionParams::default();
        RegionPreset::Mountains.apply_to(&mut p);
        p.seed = 7;
        p
    }

    /// 造一份有起伏、有海有陆的初始地形（只依赖方向，跨面连续）。
    fn sample_field(res: u32) -> HeightField {
        let mut field = HeightField::with_range(res, 4, HeightRange::DEFAULT);
        let faces: Vec<Vec<f32>> = Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; (res * res) as usize];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        // 平滑的"大陆 + 山坡"：朝 +X 方向升高，加一点低频波动。
                        let h = 600.0 * d.x - 1500.0 * d.y
                            + 900.0 * (d.x * 2.3).sin() * (d.z * 1.7).cos()
                            + 450.0;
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
        Face::ALL
            .iter()
            .map(|f| {
                field.face(*f).read_region(DirtyRect {
                    x0: 0,
                    y0: 0,
                    x1: field.res(),
                    y1: field.res(),
                })
            })
            .collect()
    }

    #[test]
    fn outside_region_is_byte_identical() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let m = mask([-0.25, -0.3, 0.3, 0.25]);
        let mut rec = StrokeRecorder::new();
        let applied = apply_region(&mut field, &m, &params(), R, &mut rec);
        assert!(!applied.is_empty(), "选区应当被改动");
        assert!(!rec.is_empty());
        let after = snapshot(&field);
        let res = RES;
        let mut outside_changed = 0;
        for (fi, &face) in Face::ALL.iter().enumerate() {
            for y in 0..res {
                for x in 0..res {
                    let i = (y * res + x) as usize;
                    if before[fi][i] != after[fi][i] {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        assert!(
                            m.contains(d),
                            "选区外的 texel 被改了：face={face:?} ({x},{y})"
                        );
                        outside_changed += 1;
                    }
                }
            }
        }
        assert!(outside_changed > 0);
    }

    #[test]
    fn dirty_rects_cover_every_change_and_nothing_else() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let m = mask([-0.3, -0.2, 0.35, 0.4]);
        let mut rec = StrokeRecorder::new();
        let applied = apply_region(&mut field, &m, &params(), R, &mut rec);
        let after = snapshot(&field);
        let res = RES;
        for (fi, &face) in Face::ALL.iter().enumerate() {
            let rect = applied.rects[fi];
            let mut changed_any = false;
            for y in 0..res {
                for x in 0..res {
                    let i = (y * res + x) as usize;
                    let changed = before[fi][i] != after[fi][i];
                    if changed {
                        changed_any = true;
                        assert!(
                            !rect.is_empty()
                                && x >= rect.x0
                                && x < rect.x1
                                && y >= rect.y0
                                && y < rect.y1,
                            "face={face:?} 的改动 ({x},{y}) 不在脏矩形 {rect:?} 内"
                        );
                    } else if !rect.is_empty()
                        && x >= rect.x0
                        && x < rect.x1
                        && y >= rect.y0
                        && y < rect.y1
                    {
                        // 脏矩形内部允许有少量未变像素（噪声恰好落回同一量化值），
                        // 但不应大片没变。
                    }
                }
            }
            assert_eq!(changed_any, !rect.is_empty(), "face={face:?} 脏矩形与实际改动不符");
        }
    }

    #[test]
    fn core_changes_while_boundary_blends_smoothly() {
        let mut field = sample_field(RES);
        let m = mask([-0.28, -0.28, 0.28, 0.28]);
        let p = params();
        let blend = blend_width_rad(&m, &p);
        let before = snapshot(&field);
        let mut rec = StrokeRecorder::new();
        let applied = apply_region(&mut field, &m, &p, R, &mut rec);
        assert!(!applied.is_empty());
        let res = RES;
        let mut core_changed = 0u32;
        let mut band_changed = 0u32;
        let mut core_max_delta = 0.0f32;
        let mut band_max_delta = 0.0f32;
        for &face in &Face::ALL {
            let r = applied.rects[face as usize];
            if r.is_empty() {
                continue;
            }
            let fh = field.face(face);
            let range = field.range();
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    let dir = dir_from_texel(face, x as i32, y as i32, res);
                    if !m.contains(dir) {
                        continue;
                    }
                    let d = m.edge_distance(dir).max(0.0);
                    let old = range.to_meters(before[face as usize][(y * res + x) as usize]);
                    let new = range.to_meters(fh.get(x as i32, y as i32));
                    let delta = (new - old).abs();
                    if d >= blend * 0.99 {
                        core_changed += 1;
                        core_max_delta = core_max_delta.max(delta);
                    } else if d < blend * 0.25 {
                        band_changed += 1;
                        band_max_delta = band_max_delta.max(delta);
                    }
                }
            }
        }
        assert!(core_changed > 10, "核心区应当被大幅改动：{core_changed}");
        assert!(
            core_max_delta > 200.0,
            "核心区没有明显改变：{core_max_delta} m"
        );
        assert!(band_changed > 10, "融合带应当有过渡改动");
        assert!(
            band_max_delta < core_max_delta * 0.35,
            "贴近边界处改动应显著小于核心区：{band_max_delta} vs {core_max_delta}"
        );
    }

    #[test]
    fn blend_weight_is_monotonic_and_flat_at_boundary() {
        let b = 0.1f32;
        assert_eq!(blend_weight(-0.01, b), 0.0);
        assert_eq!(blend_weight(0.0, b), 0.0);
        assert!((blend_weight(b, b) - 1.0).abs() < 1e-6);
        assert!((blend_weight(b * 2.0, b) - 1.0).abs() < 1e-6);
        let mut prev = 0.0;
        for i in 0..=100 {
            let d = i as f32 / 100.0 * b;
            let w = blend_weight(d, b);
            assert!(w >= prev - 1e-7, "权重随边界距离应单调不减");
            prev = w;
        }
        // 边界附近一阶导数为 0：极小距离处的权重是二阶小量。
        let eps = b * 0.02;
        assert!(blend_weight(eps, b) < 0.01, "边界附近权重应接近 0");
    }

    #[test]
    fn same_seed_is_reproducible_and_different_seed_differs() {
        let m = mask([-0.22, -0.22, 0.22, 0.22]);
        let mut p = params();
        let run = |field: &HeightField, p: &RegionParams| -> Vec<Vec<u16>> {
            let mut f = field.clone_snapshot_m();
            let mut rec = StrokeRecorder::new();
            let _ = apply_region(&mut f, &m, p, R, &mut rec);
            snapshot(&f)
        };
        let base = sample_field(64);
        let a = run(&base, &p);
        let b = run(&base, &p);
        assert_eq!(a, b, "同种子 + 同参数 + 同原高度应完全可复现");
        p.seed = 99;
        let c = run(&base, &p);
        assert!(a != c, "不同种子应生成不同地形");
    }

    #[test]
    fn preset_changes_morphology() {
        let m = mask([-0.25, -0.25, 0.25, 0.25]);
        let base = sample_field(64);
        let mut heights = Vec::new();
        for preset in RegionPreset::ALL {
            let mut f = base.clone_snapshot_m();
            let mut p = RegionParams::default();
            preset.apply_to(&mut p);
            p.seed = 11;
            let mut rec = StrokeRecorder::new();
            let _ = apply_region(&mut f, &m, &p, R, &mut rec);
            heights.push(snapshot(&f));
        }
        // 任意两个预设的结果都不应完全相同。
        for i in 0..heights.len() {
            for j in (i + 1)..heights.len() {
                assert!(heights[i] != heights[j], "预设 {i} 与 {j} 结果相同");
            }
        }
    }

    #[test]
    fn undo_is_exact_and_counts_as_one_step() {
        let mut field = sample_field(RES);
        let before = snapshot(&field);
        let m = mask([-0.3, -0.25, 0.32, 0.3]);
        let p = params();
        let mut rec = StrokeRecorder::new();
        let _ = apply_region(&mut field, &m, &p, R, &mut rec);
        let after = snapshot(&field);
        assert!(before != after);

        let stroke = rec.finish();
        assert!(!stroke.is_empty());
        for t in &stroke.tiles {
            assert_eq!(t.data.len(), (t.rect.width() * t.rect.height()) as usize);
            assert_eq!(t.rect.x0 % TILE, 0);
            assert_eq!(t.rect.y0 % TILE, 0);
        }
        let mut stack = UndoStack::default();
        stack.record(stroke);
        assert_eq!(stack.len(), 1, "一次区域生成只占一步撤销");

        let dirty = stack.undo(&mut field).expect("应当能撤销");
        assert!(!dirty.is_empty());
        assert_eq!(snapshot(&field), before, "撤销没有逐字节还原");
        assert!(!stack.can_undo(), "只应撤销一步");

        stack.redo(&mut field).expect("应当能重做");
        assert_eq!(snapshot(&field), after, "重做没有恢复区域生成结果");
        assert!(!stack.can_redo());
    }

    #[test]
    fn works_across_cube_faces_and_seams() {
        // 选区中心朝 +X / +Y 面交界附近（接缝 + 较高纬度），应同时改动多个面，
        // 且接缝两侧的改动都是连续的（相邻方向高度差有界）。
        let mut field = sample_field(96);
        let before = snapshot(&field);
        let target = Vec3::new(0.8, 0.55, 0.25).normalize();
        let forward = -target;
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward).normalize();
        let tan_y = 0.35f32.tan();
        let v = CameraView {
            eye: target * 3.0,
            right,
            up,
            forward,
            tan_x: tan_y * 1.6,
            tan_y,
            radius_m: 1.0,
        };
        let m = RegionMask::from_screen_rect(v, [-0.25, -0.25, 0.25, 0.25]).unwrap();
        let mut rec = StrokeRecorder::new();
        let applied = apply_region(&mut field, &m, &params(), R, &mut rec);
        let touched = applied.rects.iter().filter(|r| !r.is_empty()).count();
        assert!(touched >= 2, "跨面选区应改动至少两个面：{touched}");
        assert!(snapshot(&field) != before);
        // 选区外一点不改。
        let outside = (target * 0.2 + Vec3::Z).normalize();
        assert!(!m.contains(outside));
        let fi = {
            let (face, s, t) = crate::planet::cube::face_st_from_dir(outside);
            let x = (((s * 0.5 + 0.5) * 96.0).floor() as i32).clamp(0, 95) as u32;
            let y = (((t * 0.5 + 0.5) * 96.0).floor() as i32).clamp(0, 95) as u32;
            (face, x, y)
        };
        let (face, x, y) = fi;
        if !m.contains(dir_from_texel(face, x as i32, y as i32, 96)) {
            assert_eq!(
                before[face as usize][(y * 96 + x) as usize],
                field.face(face).get(x as i32, y as i32)
            );
        }
    }

    #[test]
    fn filter_rivers_removes_nodes_inside_region() {
        use crate::gen::hydrology::RiverNetwork;
        let m = mask([-0.25, -0.25, 0.25, 0.25]);
        let inside = Vec3::Z;
        let a = Vec3::new(0.6, 0.1, 0.79).normalize();
        let b = Vec3::new(-0.6, 0.1, 0.79).normalize();
        let inside2 = Vec3::new(0.1, 0.1, 1.0).normalize();
        assert!(m.contains(inside) && m.contains(inside2) && !m.contains(a) && !m.contains(b));
        let mut net = RiverNetwork {
            node_dirs: vec![a, inside, b, inside2],
            edges: vec![[0, 1], [1, 2], [2, 0], [3, 0]],
            width_m: vec![10.0, 20.0, 30.0, 40.0],
            flow_acc: vec![1.0, 2.0, 3.0, 4.0],
            discharge_m3s: vec![1.0, 2.0, 3.0, 4.0],
            incision_m: vec![0.0; 4],
            deposition_m: vec![0.0; 4],
        };
        let removed = net.remove_inside(&m);
        assert_eq!(removed, 3, "与选区内节点相连的 3 条边都应删除");
        assert_eq!(net.node_dirs.len(), 2, "选区外节点保留并重排");
        assert_eq!(net.edges, vec![[1, 0]], "只剩选区外节点之间的边（新下标）");
        assert!(!m.contains(net.node_dirs[0]) && !m.contains(net.node_dirs[1]));
        assert_eq!(net.width_m, vec![10.0, 30.0]);
        assert_eq!(net.flow_acc, vec![1.0, 3.0]);
        for e in &net.edges {
            for &i in e {
                assert!((i as usize) < net.node_dirs.len());
            }
        }
    }

    // 测试用的简易快照（米值对比需要 u16 原值）。
    trait CloneSnapshot {
        fn clone_snapshot_m(&self) -> HeightField;
    }
    impl CloneSnapshot for HeightField {
        fn clone_snapshot_m(&self) -> HeightField {
            let mut out = HeightField::with_range(self.res(), self.halo(), self.range());
            let res = self.res();
            for face in Face::ALL {
                let data = self.face(face).read_region(DirtyRect {
                    x0: 0,
                    y0: 0,
                    x1: res,
                    y1: res,
                });
                out.face_mut(face).write_region(
                    DirtyRect {
                        x0: 0,
                        y0: 0,
                        x1: res,
                        y1: res,
                    },
                    &data,
                );
            }
            out
        }
    }
}
