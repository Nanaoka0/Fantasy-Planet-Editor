//! 球面板块构造：球面 Voronoi 板块 + 汇聚边界造山 / 张裂边界裂谷。
//!
//! 为什么单独一层：纯噪声只能生成「随机鼓包」，山脉不会成带。板块边界给
//! 造山带一个**连续的大尺度骨架**（几度到十几度长的弧形带），再叠加脊状
//! 噪声做细节，视觉上才像真实星球的山系。
//!
//! 这里只做「采样场」：`sample(dir)` 返回该方向距离板块边界的程度、
//! 相对运动是汇聚还是张裂，以及合成的造山 / 裂谷强度。高度合成在
//! `gen::terrain`，两者都在 CPU 与 WGSL（`terrain_gen.wgsl`）各有一份
//! 逐函数对应的实现，改动公式时两边必须同步。
//!
//! 板块位置用「抖动 Fibonacci 球」生成：完全由 `seed` 决定、CPU/GPU 都只需
//! 几个 sin/cos 就能算出来，不需要上传数组。

use glam::Vec3;

use crate::planet::noise::{hash01, hash3};

/// 板块数量。14 块在地球大小上每块约相当于一个大陆/次大陆。
pub const PLATE_COUNT: usize = 14;

/// 板块边界到造山带中心的角宽度（用 `dot` 差表示，约 5–7°）。
pub const OROGENY_WIDTH: f32 = 0.10;

const GOLDEN_ANGLE: f32 = 2.399_963_2; // π · (3 − √5)
const TAU: f32 = std::f32::consts::TAU;

/// 一个板块：球面中心方向 + 切向速度（单位球/时间，量级 0.45–1.0）。
#[derive(Clone, Copy, Debug)]
pub struct Plate {
    pub center: Vec3,
    pub velocity: Vec3,
}

/// 板块采样结果。
#[derive(Clone, Copy, Debug, Default)]
pub struct TectonicSample {
    /// 最近板块的编号。
    pub nearest: usize,
    /// 距离边界的程度：0 = 板块内部，1 = 恰在边界上。
    pub boundary: f32,
    /// 相对运动：+1 = 汇聚（碰撞），−1 = 张裂，0 = 剪切/平行。
    pub convergence: f32,
    /// 汇聚边界造山带强度（0..1）。
    pub orogeny: f32,
    /// 张裂边界裂谷/洋中脊强度（0..1）。
    pub rift: f32,
}

/// 板块场。创建一次，按方向采样任意多次，内部无状态。
#[derive(Clone, Debug)]
pub struct TectonicField {
    plates: [Plate; PLATE_COUNT],
}

impl TectonicField {
    /// 由种子确定性地生成 `PLATE_COUNT` 个板块。
    pub fn new(seed: u32) -> Self {
        let mut plates = [Plate {
            center: Vec3::Z,
            velocity: Vec3::ZERO,
        }; PLATE_COUNT];
        for (i, p) in plates.iter_mut().enumerate() {
            *p = plate_at(seed, i);
        }
        Self { plates }
    }

    /// 所有板块（测试/调试用）。
    pub fn plates(&self) -> &[Plate; PLATE_COUNT] {
        &self.plates
    }

    /// 采样某个球面方向的板块构造场。
    ///
    /// 只用最近的 2 块会在板块三叉点处跳变（第二近板块会突然换成另一块），
    /// 地形上会出现笔直的接缝。这里取最近 4 块，用 softmax 权重（温度 `TAU`）
    /// 对所有板块对的汇聚量加权混合：普通边界处权重集中在一对板块上（结果
    /// 与「最近两块」一致），三叉点处三对平滑过渡，整场连续。
    pub fn sample(&self, dir: Vec3) -> TectonicSample {
        let d = dir.normalize_or_zero();

        // 取 dot 最大的 4 块（插入排序；4 个元素比整表排序便宜）。
        let mut top = [(0usize, f32::NEG_INFINITY); 4];
        for (i, p) in self.plates.iter().enumerate() {
            let dot = p.center.dot(d);
            if dot > top[3].1 {
                let mut j = 3;
                while j > 0 && dot > top[j - 1].1 {
                    top[j] = top[j - 1];
                    j -= 1;
                }
                top[j] = (i, dot);
            }
        }

        let best = top[0].0;
        let best_dot = top[0].1;
        // 到 Voronoi 边界的接近程度：最近与次近板块的 dot 差越小越靠近边界。
        let gap = (best_dot - top[1].1).max(0.0);
        let boundary = 1.0 - smoothstep(0.0, OROGENY_WIDTH, gap);

        // softmax 权重：相对最近板块的 dot 差除以温度。其余 10 块离得远，
        // 权重 ≤ exp(-gap_4th / TAU)，在 4 块权重不可忽略时已小到可忽略。
        const TAU: f32 = 0.03;
        let mut w = [0.0f32; 4];
        for k in 0..4 {
            w[k] = ((top[k].1 - best_dot) / TAU).exp();
        }

        // 对每一对板块 (i, j) 计算相对速度沿「i → j」的汇聚量并加权平均。
        // 先累加原始投影值、最后再 clamp，保证过渡连续。
        let mut pair_w = 0.0f32;
        let mut pair_sum = 0.0f32;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let wij = w[i] * w[j];
                if wij < 1e-9 {
                    continue;
                }
                let a = &self.plates[top[i].0];
                let b = &self.plates[top[j].0];
                let mut toward = b.center - a.center;
                toward -= d * toward.dot(d);
                let len = toward.length();
                pair_w += wij;
                if len > 1e-6 {
                    let vrel = a.velocity - b.velocity;
                    pair_sum += wij * vrel.dot(toward / len);
                }
            }
        }
        let convergence = if pair_w > 0.0 {
            (pair_sum / (pair_w * 0.9)).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let (orogeny, rift) = if convergence > 0.0 {
            (boundary * convergence, 0.0)
        } else {
            (0.0, boundary * -convergence)
        };

        TectonicSample {
            nearest: best,
            boundary,
            convergence,
            orogeny,
            rift,
        }
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 第 `i` 个板块的确定性参数。
///
/// 与 `terrain_gen.wgsl` 的 `plate_at` 逐项对应：抖动 Fibonacci 球决定中心，
/// 切向投影的伪随机向量决定漂移方向与速度。
fn plate_at(seed: u32, i: usize) -> Plate {
    let n = PLATE_COUNT as f32;
    let z = 1.0 - 2.0 * (i as f32 + 0.5) / n;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let jitter = (hash01(hash3(i as i32, 0, 0, seed)) - 0.5) * 0.9;
    let phi = GOLDEN_ANGLE * i as f32 + jitter;
    let center = Vec3::new(r * phi.cos(), z, r * phi.sin());

    let ang = hash01(hash3(i as i32, 1, 0, seed)) * TAU;
    let raw = Vec3::new(ang.cos(), 0.35 * (ang + 1.3).sin(), ang.sin());
    let mut velocity = raw - center * raw.dot(center);
    velocity = velocity.normalize_or_zero();
    let speed = 0.45 + 0.55 * hash01(hash3(i as i32, 2, 0, seed));
    Plate {
        center,
        velocity: velocity * speed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere_dirs(n: usize) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(n);
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..n {
            let y = 1.0 - (i as f32 + 0.5) / n as f32 * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            out.push(Vec3::new(r * theta.cos(), y, r * theta.sin()).normalize());
        }
        out
    }

    #[test]
    fn plates_are_unit_and_velocities_are_tangent() {
        let field = TectonicField::new(2026);
        for p in field.plates() {
            assert!((p.center.length() - 1.0).abs() < 1e-4, "板块中心不是单位向量");
            assert!(p.velocity.length() > 0.2, "板块速度太小: {}", p.velocity.length());
            assert!(p.velocity.length() <= 1.001);
            assert!(p.velocity.dot(p.center).abs() < 1e-4, "速度不切于球面");
        }
    }

    #[test]
    fn field_is_deterministic() {
        let a = TectonicField::new(42);
        let b = TectonicField::new(42);
        for d in sphere_dirs(200) {
            let sa = a.sample(d);
            let sb = b.sample(d);
            assert_eq!(sa.nearest, sb.nearest);
            assert_eq!(sa.boundary, sb.boundary);
            assert_eq!(sa.convergence, sb.convergence);
        }
    }

    #[test]
    fn boundaries_exist_and_have_both_convergent_and_divergent_edges() {
        let field = TectonicField::new(2026);
        let dirs = sphere_dirs(20_000);
        let mut boundary_frac = 0.0;
        let mut conv = 0;
        let mut div = 0;
        let mut interior = 0;
        for d in &dirs {
            let s = field.sample(*d);
            if s.boundary > 0.5 {
                boundary_frac += 1.0;
                if s.convergence > 0.25 {
                    conv += 1;
                } else if s.convergence < -0.25 {
                    div += 1;
                }
            }
            if s.boundary < 0.01 {
                interior += 1;
            }
        }
        boundary_frac /= dirs.len() as f32;
        assert!(
            (0.03..0.60).contains(&boundary_frac),
            "边界占比异常: {boundary_frac}"
        );
        assert!(conv > 100, "汇聚边界太少: {conv}");
        assert!(div > 100, "张裂边界太少: {div}");
        assert!(interior > 1000, "板块内部太少: {interior}");
    }

    #[test]
    fn orogeny_and_rift_are_combinations_of_boundary_and_convergence() {
        let field = TectonicField::new(7);
        for d in sphere_dirs(2000) {
            let s = field.sample(d);
            assert!((0.0..=1.0).contains(&s.boundary));
            assert!((-1.0..=1.0).contains(&s.convergence));
            assert_eq!(s.orogeny > 0.0, s.convergence > 0.0 && s.boundary > 0.0);
            assert_eq!(s.rift > 0.0, s.convergence < 0.0 && s.boundary > 0.0);
            assert!(s.orogeny * s.rift == 0.0);
            assert!(s.orogeny <= s.boundary + 1e-6);
        }
    }

    #[test]
    fn sample_is_continuous_across_nearby_directions() {
        let field = TectonicField::new(2026);
        let delta = 5e-4_f32;
        let mut near_boundary_checked = 0;
        for d in sphere_dirs(4000) {
            // 构造一个切向扰动方向
            let axis = if d.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let tangent = d.cross(axis).normalize_or_zero();
            if tangent.length() < 0.5 {
                continue;
            }
            let d2 = (d + tangent * delta).normalize();
            let a = field.sample(d);
            let b = field.sample(d2);
            if a.boundary > 0.05 {
                near_boundary_checked += 1;
            }
            assert!((a.boundary - b.boundary).abs() < 0.05, "boundary 跳变");
            assert!(
                (a.convergence - b.convergence).abs() < 0.08,
                "convergence 跳变: {} vs {}",
                a.convergence,
                b.convergence
            );
            assert!((a.orogeny - b.orogeny).abs() < 0.08, "orogeny 跳变");
        }
        assert!(near_boundary_checked > 10, "没有检查到边界附近平滑性");
    }
}
