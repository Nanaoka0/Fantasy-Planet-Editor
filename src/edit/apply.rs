//! 落笔算子：一次 dab 如何修改高度场。
//!
//! 只做纯计算 + 改写 `HeightField`，不碰 GPU/窗口，因此可以完整单测。
//!
//! # 为什么按「面内包围盒 + 逐 texel 球面角」而不是按 UV 平面圆
//!
//! 笔刷的形状必须在球面上是圆。做法是：先用球冠（`faces_touched_by_cap`）
//! 找出可能被影响的面，再用方向到面内的投影算出该面的像素包围盒，
//! 最后**对每个 texel 求 `acos(dot(dir, center))`** 判断是否在半径内。
//! 这样跨面、跨极点都自然连续，包围盒只是性能优化，不影响正确性。

use glam::Vec3;

use crate::edit::brush::{falloff, Brush};
use crate::edit::tool::Tool;
use crate::planet::cube::{angle_between, dir_from_texel, face_st_on, faces_touched_by_cap, Face};
use crate::planet::height::{DirtyRect, HeightField};
use crate::planet::noise::{self, Fbm, Perlin3};
use crate::edit::undo::StrokeRecorder;

/// 一次拖动（stroke）内不变的上下文。
#[derive(Clone, Copy, Debug)]
pub struct StrokeCtx {
    /// stroke 起点处的地表高度（米），Flatten 的目标、Slope 的基准。
    pub anchor_h_m: f32,
    /// stroke 起点的球面方向。
    pub anchor_dir: Vec3,
    /// 当前 dab 的方向（Slope 用它定坡度轴向）。
    pub current_dir: Vec3,
}

impl StrokeCtx {
    /// 从一次命中开始一个新的 stroke 上下文。
    pub fn start(dir: Vec3, height_m: f32) -> Self {
        Self {
            anchor_h_m: height_m,
            anchor_dir: dir.normalize_or_zero(),
            current_dir: dir.normalize_or_zero(),
        }
    }
}

/// 一次 dab 的作用量。
///
/// - `meters`：抬升/降低/峡谷按「米」累加；
/// - `mix`：平滑/压平/坡度按 `[0, 1]` 的插值系数收敛（与帧率挂钩）。
#[derive(Clone, Copy, Debug, Default)]
pub struct DabStrength {
    pub meters: f32,
    pub mix: f32,
}

/// 坡度的默认高度梯度（米/米）。
const SLOPE_GRADE: f32 = 0.20;

/// 噪波 / 山脊笔刷的固定种子。
///
/// 固定而不是每笔随机：同一个位置永远得到同一片起伏，来回涂抹只会加强它，
/// 不会变成"每次都不一样"的雪花。
const BRUSH_NOISE_SEED: u32 = 0x5EED_2A17;

/// 噪波笔刷的 fBm 参数：层数少一点，笔刷级别的起伏不需要太细。
const NOISE_FBM: Fbm = Fbm {
    octaves: 3,
    lacunarity: 2.0,
    gain: 0.5,
};

/// 山脊笔刷的 fBm 参数。
const RIDGE_FBM: Fbm = Fbm {
    octaves: 4,
    lacunarity: 2.1,
    gain: 0.55,
};

/// 山脊笔刷的放大系数：`ridged` 的均值约 0.35，乘上去之后峰顶接近满强度。
const RIDGE_GAIN: f32 = 1.6;

/// 阶地的阶梯高度（米）。
///
/// 跟笔刷大小走：小笔刷做细阶地，大笔刷做大台地，
/// 这样同一个滑块在不同缩放下都好看。
pub fn terrace_step_m(angular_radius: f32, planet_radius_m: f32) -> f32 {
    (angular_radius * planet_radius_m * 0.04).clamp(15.0, 5_000.0)
}

/// `[0, 1]` 上的 smoothstep。
#[inline]
fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 所有面都不脏。
pub const NO_DIRTY: [DirtyRect; 6] = [DirtyRect::EMPTY; 6];

/// 对高度场施加一次 dab，返回每个面的脏矩形（供增量上传 GPU）。
///
/// `planet_radius_m` 用于把「米」换算成球心角。
pub fn apply_dab(
    field: &mut HeightField,
    tool: Tool,
    brush: &Brush,
    planet_radius_m: f32,
    center: Vec3,
    strength: DabStrength,
    ctx: &StrokeCtx,
) -> [DirtyRect; 6] {
    apply_dab_recorded(field, tool, brush, planet_radius_m, center, strength, ctx, None)
}

/// 同 [`apply_dab`]，但可以在写入前把「落笔前」的 tile 快照进撤销记录器。
pub fn apply_dab_recorded(
    field: &mut HeightField,
    tool: Tool,
    brush: &Brush,
    planet_radius_m: f32,
    center: Vec3,
    strength: DabStrength,
    ctx: &StrokeCtx,
    recorder: Option<&mut StrokeRecorder>,
) -> [DirtyRect; 6] {
    let mut dirty = NO_DIRTY;
    let mut recorder = recorder;
    if !tool.sculpts_height() {
        return dirty;
    }
    let angular = brush.angular_radius(planet_radius_m);
    if angular <= 0.0 || !angular.is_finite() {
        return dirty;
    }

    let res = field.res();
    let radius_px = cap_texel_radius(res, angular);
    if radius_px <= 0 {
        return dirty;
    }

    // 噪波频率跟着笔刷走：同一把刷子在任何星球半径下都保持"约 1/3 半径"的起伏。
    let noise_freq = (2.5 / angular).clamp(1.0, 4096.0);
    let terrace_step = terrace_step_m(angular, planet_radius_m);

    let hardness = brush.hardness.clamp(0.0, 0.999);
    let center = center.normalize_or_zero();
    if center == Vec3::ZERO {
        return dirty;
    }

    for face in faces_touched_by_cap(center, angular) {
        let (s, t) = face_st_on(face, center);
        let Some(bbox) = cap_bbox(s, t, res, radius_px) else {
            continue;
        };

        // 平滑要读「未修改的邻居」，所以先把包围盒外扩一格快照下来。
        let patch = if tool == Tool::Smooth {
            Some(snapshot(field, face, bbox, 1))
        } else {
            None
        };

        // 撤销快照必须发生在写入之前：按 64×64 tile 存「落笔前」的数据。
        // 这里用包围盒（实际写入范围的超集）而不是精确脏矩形，多存几行不影响正确性，
        // 却能让调用方完全不必复算笔刷范围。
        if let Some(rec) = recorder.as_deref_mut() {
            rec.capture(
                field,
                face,
                DirtyRect {
                    x0: bbox.0 as u32,
                    y0: bbox.1 as u32,
                    x1: bbox.2 as u32,
                    y1: bbox.3 as u32,
                },
            );
        }

        let range = field.range();
        let face_height = field.face_mut(face);
        let mut changed = DirtyRect::EMPTY;

        for y in bbox.1..bbox.3 {
            for x in bbox.0..bbox.2 {
                let dir = dir_from_texel(face, x, y, res);
                let ang = angle_between(dir, center);
                if ang > angular {
                    continue;
                }
                let w = falloff(ang / angular, hardness);
                if w <= 0.0 {
                    continue;
                }

                let h = range.to_meters(face_height.get(x, y));
                let new_h = match tool {
                    Tool::Raise => h + strength.meters * w,
                    Tool::Lower => h - strength.meters * w,
                    Tool::Smooth => {
                        let avg = patch
                            .as_ref()
                            .map(|p| neighborhood_meters(p, range, x, y))
                            .unwrap_or(h);
                        let k = (strength.mix * w).clamp(0.0, 1.0);
                        h + (avg - h) * k
                    }
                    Tool::Flatten => {
                        let k = (strength.mix * w).clamp(0.0, 1.0);
                        h + (ctx.anchor_h_m - h) * k
                    }
                    Tool::Slope => {
                        let target = slope_target(dir, planet_radius_m, ctx);
                        let k = (strength.mix * w).clamp(0.0, 1.0);
                        h + (target - h) * k
                    }
                    Tool::Canyon => {
                        // 指数 < 1：边缘更陡、底部更平，接近「开凿」的手感
                        h - strength.meters * w.powf(0.35)
                    }
                    Tool::Noise => {
                        let n = noise::fbm(
                            &Perlin3::new(BRUSH_NOISE_SEED),
                            dir * noise_freq,
                            NOISE_FBM,
                        );
                        h + strength.meters * w * n
                    }
                    Tool::Ridge => {
                        let r = noise::ridged(
                            &Perlin3::new(BRUSH_NOISE_SEED ^ 0x9E37_79B9),
                            dir * noise_freq,
                            RIDGE_FBM,
                            2.0,
                        );
                        h + strength.meters * w * r * RIDGE_GAIN
                    }
                    Tool::Crater => {
                        // 形状直接用归一化角距离，不再乘衰减曲线：
                        // 中心下凹、0.55~0.84 处隆起成环，边缘自己收敛到 0。
                        // 这样硬度滑块不会把坑口削成圆台。
                        let t = (ang / angular).clamp(0.0, 1.0);
                        let bowl = 1.0 - smoothstep01(0.0, 0.62, t);
                        let rim = smoothstep01(0.55, 0.80, t)
                            * (1.0 - smoothstep01(0.84, 1.0, t));
                        h + strength.meters * (rim * 1.15 - bowl * 0.85)
                    }
                    Tool::Terrace => {
                        // 吸附到绝对台阶（而不是相对当前高度），
                        // 这样多次涂抹会在同一组台面上收敛。
                        let target = (h / terrace_step).round() * terrace_step;
                        let k = (strength.mix * w).clamp(0.0, 1.0);
                        h + (target - h) * k
                    }
                    Tool::River | Tool::Select => h,
                };
                face_height.set(x, y, range.to_u16(new_h));
                changed = changed.union(DirtyRect::texel(x as u32, y as u32));
            }
        }

        if !changed.is_empty() {
            dirty[face as usize] = changed;
        }
    }

    dirty
}

/// 球冠在某个面上的像素包围盒（已 clamp 到 `[0, res)`）。
///
/// 返回 `(x0, y0, x1, y1)`（右开区间）。`s, t` 是该面内的投影坐标，
/// 可能远超 `[-1, 1]`（方向在面的背面），此时直接返回 `None`。
fn cap_bbox(s: f32, t: f32, res: u32, radius_px: i32) -> Option<(i32, i32, i32, i32)> {
    if !s.is_finite() || !t.is_finite() {
        return None;
    }
    let r = res as f32;
    let cx = (s * 0.5 + 0.5) * r;
    let cy = (t * 0.5 + 0.5) * r;

    let x0 = (cx.floor() as i32 - radius_px).max(0);
    let y0 = (cy.floor() as i32 - radius_px).max(0);
    let x1 = (cx.ceil() as i32 + radius_px + 1).min(res as i32);
    let y1 = (cy.ceil() as i32 + radius_px + 1).min(res as i32);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

/// 球冠半径对应的「保守」像素半径。
///
/// 面中心处一个 texel 对应约 `π / (2·res)` 弧度（tan 扭曲在中心最稀疏），
/// 越靠边 texel 越密，所以用中心值算出来的半径只会偏大，不会漏 texel。
fn cap_texel_radius(res: u32, angular: f32) -> i32 {
    let texel_angle = std::f32::consts::FRAC_PI_2 / res as f32;
    (angular / texel_angle).ceil() as i32 + 4
}

/// 包围盒外扩 `margin` 格后的 u16 快照。
struct Patch {
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    data: Vec<u16>,
}

fn snapshot(
    field: &HeightField,
    face: Face,
    bbox: (i32, i32, i32, i32),
    margin: i32,
) -> Patch {
    let res = field.res() as i32;
    let x0 = (bbox.0 - margin).max(0);
    let y0 = (bbox.1 - margin).max(0);
    let x1 = (bbox.2 + margin).min(res);
    let y1 = (bbox.3 + margin).min(res);
    let w = (x1 - x0).max(0) as usize;
    let h = (y1 - y0).max(0) as usize;

    let fh = field.face(face);
    let mut data = Vec::with_capacity(w * h);
    for y in y0..y1 {
        for x in x0..x1 {
            data.push(fh.get(x, y));
        }
    }
    Patch {
        x0,
        y0,
        w,
        h,
        data,
    }
}

impl Patch {
    fn get(&self, x: i32, y: i32) -> Option<u16> {
        let lx = x - self.x0;
        let ly = y - self.y0;
        if lx < 0 || ly < 0 || lx >= self.w as i32 || ly >= self.h as i32 {
            None
        } else {
            Some(self.data[ly as usize * self.w + lx as usize])
        }
    }
}

/// 3×3 加权平均（米）。缺格（包围盒边缘）就不参与平均。
fn neighborhood_meters(patch: &Patch, range: crate::planet::height::HeightRange, x: i32, y: i32) -> f32 {
    const OFFSETS: [(i32, i32, f32); 9] = [
        (-1, -1, 1.0),
        (0, -1, 2.0),
        (1, -1, 1.0),
        (-1, 0, 2.0),
        (0, 0, 4.0),
        (1, 0, 2.0),
        (-1, 1, 1.0),
        (0, 1, 2.0),
        (1, 1, 1.0),
    ];
    let mut sum = 0.0;
    let mut weight = 0.0;
    for (dx, dy, w) in OFFSETS {
        if let Some(q) = patch.get(x + dx, y + dy) {
            sum += range.to_meters(q) * w;
            weight += w;
        }
    }
    if weight > 0.0 {
        sum / weight
    } else {
        0.0
    }
}

/// 坡度工具的目标高度：从 stroke 起点沿坡度轴向的线性插值。
fn slope_target(dir: Vec3, planet_radius_m: f32, ctx: &StrokeCtx) -> f32 {
    let anchor = ctx.anchor_dir;
    // 轴向 = 起点指向当前 dab 的切向
    let raw = ctx.current_dir - anchor * anchor.dot(ctx.current_dir);
    if raw.length_squared() < 1e-12 {
        return ctx.anchor_h_m;
    }
    let axis = raw.normalize();
    let dist_m = angle_between(dir, anchor) * planet_radius_m;
    let signed = if dir.dot(axis) >= 0.0 { dist_m } else { -dist_m };
    ctx.anchor_h_m + SLOPE_GRADE * signed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::height::HeightRange;

    fn field(res: u32) -> HeightField {
        HeightField::new(res, 4)
    }

    /// 整份高度场先填成同一个海拔（米）。
    ///
    /// `HeightField::new` 的初值等价于量程最低点（-11000 m）。断言「抬高 100 m」
    /// 时若从最低点起步，得到的是 -10899 m，看起来像没生效，所以测试统一先铺 0 m。
    fn field_at(res: u32, meters: f32) -> HeightField {
        let mut f = HeightField::new(res, 4);
        let q = f.range().to_u16(meters);
        let data = vec![q; (res * res) as usize];
        for face in Face::ALL {
            f.face_mut(face).write_res(&data);
        }
        f
    }

    fn brush(radius_m: f32) -> Brush {
        Brush {
            radius_m,
            strength: 200.0,
            hardness: 0.35,
        }
    }

    /// 统计某个面上被改动的 texel 是否都落在脏矩形里。
    fn assert_dirty_covers(before: &HeightField, after: &HeightField, dirty: &[DirtyRect; 6]) {
        for face in Face::ALL {
            let fb = before.face(face);
            let fa = after.face(face);
            let res = fb.res() as i32;
            for y in 0..res {
                for x in 0..res {
                    if fb.get(x, y) == fa.get(x, y) {
                        continue;
                    }
                    let d = dirty[face as usize];
                    assert!(
                        !d.is_empty()
                            && x as u32 >= d.x0
                            && (x as u32) < d.x1
                            && y as u32 >= d.y0
                            && (y as u32) < d.y1,
                        "{face:?} ({x},{y}) 被修改但不在脏矩形 {d:?} 内"
                    );
                }
            }
        }
    }

    const R: f32 = 6_371_000.0;

    #[test]
    fn raise_lifts_center_and_spares_outside() {
        let mut f = field_at(128, 0.0);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        let dirty = apply_dab(
            &mut f,
            Tool::Raise,
            &brush(200_000.0),
            R,
            center,
            DabStrength {
                meters: 100.0,
                mix: 0.0,
            },
            &ctx,
        );

        let h_center = f.height_m(center);
        assert!((h_center - 100.0).abs() < 0.6, "中心高度 {h_center}");
        assert!(!dirty[Face::Pz as usize].is_empty(), "应当报告脏矩形");

        // 半径外（20° 之外）必须没动
        let far = Vec3::new(0.5, 0.0, 1.0).normalize();
        assert!(f.height_m(far).abs() < 0.6);
    }

    #[test]
    fn lower_is_symmetric_to_raise() {
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        let strength = DabStrength {
            meters: 50.0,
            mix: 0.0,
        };

        let mut up = field_at(64, 0.0);
        apply_dab(&mut up, Tool::Raise, &brush(300_000.0), R, center, strength, &ctx);
        let mut down = field_at(64, 0.0);
        apply_dab(&mut down, Tool::Lower, &brush(300_000.0), R, center, strength, &ctx);

        let a = up.height_m(center);
        let b = down.height_m(center);
        assert!((a + b).abs() < 1.0, "抬高 {a} 与降低 {b} 不对称");
    }

    #[test]
    fn falloff_is_monotonic_outward() {
        let mut f = field(128);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        apply_dab(
            &mut f,
            Tool::Raise,
            &brush(500_000.0),
            R,
            center,
            DabStrength {
                meters: 100.0,
                mix: 0.0,
            },
            &ctx,
        );

        let angular = 500_000.0 / R;
        let mut prev = f.height_m(center);
        for i in 1..=8 {
            let off = Vec3::new((angular * i as f32 / 9.0).tan(), 0.0, 1.0).normalize();
            let h = f.height_m(off);
            assert!(h <= prev + 0.5, "落差曲线不单调：{prev} -> {h}");
            prev = h;
        }
    }

    #[test]
    fn dirty_rect_covers_every_change() {
        let center = Vec3::new(1.0, 1.0, 1.0).normalize();
        for tool in [
            Tool::Raise,
            Tool::Lower,
            Tool::Canyon,
            Tool::Noise,
            Tool::Ridge,
            Tool::Crater,
            Tool::Terrace,
        ] {
            let mut f = field_at(96, 0.0);
            let before = field_at(96, 0.0);
            let ctx = StrokeCtx::start(center, 0.0);
            let dirty = apply_dab(
                &mut f,
                tool,
                &brush(800_000.0),
                R,
                center,
                DabStrength {
                    meters: 80.0,
                    mix: 0.2,
                },
                &ctx,
            );
            assert_dirty_covers(&before, &f, &dirty);
        }
    }

    #[test]
    fn smooth_reduces_variance() {
        let mut f = field_at(96, 0.0);
        let center = Vec3::Z;
        // 造一个棋盘噪声
        for face in Face::ALL {
            let fh = f.face_mut(face);
            for y in 0..96 {
                for x in 0..96 {
                    let v = if (x + y) % 2 == 0 { 200.0 } else { -200.0 };
                    fh.set(x, y, HeightRange::DEFAULT.to_u16(v));
                }
            }
        }

        let ctx = StrokeCtx::start(center, 0.0);
        let mut prev_spread = f32::MAX;
        for _ in 0..40 {
            apply_dab(
                &mut f,
                Tool::Smooth,
                &brush(400_000.0),
                R,
                center,
                DabStrength {
                    meters: 0.0,
                    mix: 0.25,
                },
                &ctx,
            );
            // 中心附近 8 个方向的极差
            let mut lo = f32::MAX;
            let mut hi = f32::MIN;
            for i in 0..8 {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                let d = Vec3::new(a.cos() * 0.01, a.sin() * 0.01, 1.0).normalize();
                let h = f.height_m(d);
                lo = lo.min(h);
                hi = hi.max(h);
            }
            let spread = hi - lo;
            assert!(spread <= prev_spread + 1e-3, "平滑后极差变大");
            prev_spread = spread;
        }
        // 40 次之后应该明显变平
        assert!(prev_spread < 60.0, "平滑不足，剩余极差 {prev_spread}");
    }

    #[test]
    fn flatten_converges_to_anchor_height() {
        let mut f = field_at(96, 0.0);
        let center = Vec3::Z;
        // 从 0 起的斜坡
        for face in Face::ALL {
            let fh = f.face_mut(face);
            for y in 0..96 {
                for x in 0..96 {
                    fh.set(x, y, HeightRange::DEFAULT.to_u16(x as f32 * 20.0 - 900.0));
                }
            }
        }
        let ctx = StrokeCtx::start(center, 1234.0);
        for _ in 0..60 {
            apply_dab(
                &mut f,
                Tool::Flatten,
                &brush(600_000.0),
                R,
                center,
                DabStrength {
                    meters: 0.0,
                    mix: 0.3,
                },
                &ctx,
            );
        }
        assert!(
            (f.height_m(center) - 1234.0).abs() < 30.0,
            "压平后高度 {} 未收敛到 1234",
            f.height_m(center)
        );
    }

    #[test]
    fn canyon_cuts_below_zero() {
        let mut f = field_at(96, 0.0);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        for _ in 0..30 {
            apply_dab(
                &mut f,
                Tool::Canyon,
                &brush(200_000.0),
                R,
                center,
                DabStrength {
                    meters: 30.0,
                    mix: 0.0,
                },
                &ctx,
            );
        }
        assert!(f.height_m(center) < -100.0);
    }

    /// 笔刷内的某个方向：离 `center` 的角距离为 `angle`，方位角 `azimuth`。
    fn dir_at(center: Vec3, angle: f32, azimuth: f32) -> Vec3 {
        let hint = if center.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = center.cross(hint).normalize();
        let v = center.cross(u).normalize();
        (center * angle.cos() + (u * azimuth.cos() + v * azimuth.sin()) * angle.sin())
            .normalize()
    }

    /// 噪波笔刷：既抬也压，且都不超过给定强度。
    #[test]
    fn noise_adds_symmetric_roughness() {
        let mut f = field_at(192, 0.0);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        let meters = 120.0;
        apply_dab(
            &mut f,
            Tool::Noise,
            &brush(250_000.0),
            R,
            center,
            DabStrength { meters, mix: 0.0 },
            &ctx,
        );

        let angular = 250_000.0 / R;
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..32 {
            for j in 0..4 {
                let az = i as f32 / 32.0 * std::f32::consts::TAU;
                let t = 0.2 + j as f32 * 0.15;
                let h = f.height_m(dir_at(center, angular * t, az));
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        assert!(hi > 20.0, "噪波没有抬起任何地方（最高 {hi}）");
        assert!(lo < -20.0, "噪波没有压低任何地方（最低 {lo}）");
        assert!(
            hi <= meters * 1.2 && lo >= -meters * 1.2,
            "噪波超出强度范围：{lo}..{hi}"
        );
        // 半径外不能动
        assert!(f.height_m(dir_at(center, angular * 1.3, 0.4)).abs() < 1.0);
    }

    /// 山脊笔刷只加不减，并且能明显抬起。
    #[test]
    fn ridge_only_raises() {
        let mut f = field_at(192, 0.0);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        apply_dab(
            &mut f,
            Tool::Ridge,
            &brush(250_000.0),
            R,
            center,
            DabStrength {
                meters: 150.0,
                mix: 0.0,
            },
            &ctx,
        );

        let angular = 250_000.0 / R;
        let mut hi = f32::MIN;
        for i in 0..24 {
            for j in 0..6 {
                let az = i as f32 / 24.0 * std::f32::consts::TAU;
                let t = 0.1 + j as f32 * 0.14;
                let h = f.height_m(dir_at(center, angular * t, az));
                assert!(h >= -0.5, "山脊不该下切：{h} m");
                hi = hi.max(h);
            }
        }
        assert!(hi > 60.0, "山脊抬升不足（最高 {hi} m）");
    }

    /// 环形山：中心下凹、环带隆起、圈外不动。
    #[test]
    fn crater_digs_a_bowl_and_raises_a_rim() {
        let mut f = field_at(192, 0.0);
        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        apply_dab(
            &mut f,
            Tool::Crater,
            &brush(250_000.0),
            R,
            center,
            DabStrength {
                meters: 100.0,
                mix: 0.0,
            },
            &ctx,
        );

        let angular = 250_000.0 / R;
        let bowl = f.height_m(center);
        let rim = f.height_m(dir_at(center, angular * 0.7, 0.0));
        assert!(bowl < -30.0, "坑底没有下沉：{bowl}");
        assert!(rim > 30.0, "环带没有隆起：{rim}");
        assert!(rim > bowl + 60.0);
        assert!(
            f.height_m(dir_at(center, angular * 1.25, 0.0)).abs() < 1.0,
            "圈外不该被改动"
        );
    }

    /// 阶地：反复涂抹后高度收敛到阶梯网格上。
    #[test]
    fn terrace_snaps_heights_to_a_grid() {
        let mut f = field_at(96, 0.0);
        // 铺一个从 -1500 m 到 +1500 m 的斜坡
        for face in Face::ALL {
            let fh = f.face_mut(face);
            for y in 0..96 {
                for x in 0..96 {
                    fh.set(x, y, HeightRange::DEFAULT.to_u16(x as f32 * 30.0 - 1500.0));
                }
            }
        }

        let center = Vec3::Z;
        let ctx = StrokeCtx::start(center, 0.0);
        let angular = 600_000.0 / R;
        let step = terrace_step_m(angular, R);
        for _ in 0..80 {
            apply_dab(
                &mut f,
                Tool::Terrace,
                &brush(600_000.0),
                R,
                center,
                DabStrength { meters: 0.0, mix: 0.6 },
                &ctx,
            );
        }

        for i in 0..8 {
            let d = dir_at(center, angular * 0.4, i as f32 / 8.0 * std::f32::consts::TAU);
            let h = f.height_m(d);
            let off = (h / step - (h / step).round()).abs() * step;
            assert!(off < 5.0, "{h} m 没有贴到 {step} m 的台阶上（差 {off} m）");
        }
    }

    #[test]
    fn terrace_step_scales_with_brush() {
        // 小笔刷细、大笔刷粗，且永远落在合理区间
        let small = terrace_step_m(20_000.0 / R, R);
        let large = terrace_step_m(600_000.0 / R, R);
        assert!(small < large);
        assert!(small >= 15.0 && large <= 5_000.0);
    }

    /// 关键回归：在面边缘落笔时，两个面都要被改，且接缝处高度连续。
    #[test]
    fn brush_is_continuous_across_face_seam() {
        let mut f = field_at(128, 0.0);
        // +X 面与 +Z 面的公共边：s=1 / 方向在 x=z>0 的平面上
        let seam = Vec3::new(1.0, 0.0, 1.0).normalize();
        let ctx = StrokeCtx::start(seam, 0.0);
        let dirty = apply_dab(
            &mut f,
            Tool::Raise,
            &brush(300_000.0),
            R,
            seam,
            DabStrength {
                meters: 200.0,
                mix: 0.0,
            },
            &ctx,
        );

        assert!(!dirty[Face::Px as usize].is_empty(), "(+X) 面未修改");
        assert!(!dirty[Face::Pz as usize].is_empty(), "(+Z) 面未修改");

        // 沿接缝两侧各取一点（角距离相同），高度应当一致
        let rot = |axis: Vec3, ang: f32, v: Vec3| -> Vec3 {
            let (s, c) = ang.sin_cos();
            (v * c + axis.cross(v) * s + axis * axis.dot(v) * (1.0 - c)).normalize()
        };
        let axis = Vec3::Z.cross(seam).normalize();
        let a = rot(axis, 0.002, seam);
        let b = rot(axis, -0.002, seam);
        let (ha, hb) = (f.height_m(a), f.height_m(b));
        assert!((ha - hb).abs() < 8.0, "接缝两侧 {ha} vs {hb} 不连续");
        assert!(ha > 100.0 && hb > 100.0);
    }

    #[test]
    fn river_tool_does_not_touch_heights() {
        let mut f = field(32);
        let before = HeightField::new(32, 4);
        let dirty = apply_dab(
            &mut f,
            Tool::River,
            &brush(1_000_000.0),
            R,
            Vec3::Z,
            DabStrength {
                meters: 100.0,
                mix: 0.5,
            },
            &StrokeCtx::start(Vec3::Z, 0.0),
        );
        assert!(dirty.iter().all(|d| d.is_empty()));
        assert_dirty_covers(&before, &f, &dirty);
    }

    #[test]
    fn zero_radius_changes_nothing() {
        let mut f = field(32);
        let before = HeightField::new(32, 4);
        let dirty = apply_dab(
            &mut f,
            Tool::Raise,
            &brush(0.0),
            R,
            Vec3::Z,
            DabStrength {
                meters: 100.0,
                mix: 0.0,
            },
            &StrokeCtx::start(Vec3::Z, 0.0),
        );
        assert!(dirty.iter().all(|d| d.is_empty()));
        assert_dirty_covers(&before, &f, &dirty);
    }
}
