//! 球面笔刷核心数学。
//!
//! 这个模块只做**纯计算**，不碰数据、不碰 GPU，方便单元测试与复用。
//! 设计要点见 `PROJECT_PLAN.md` §7.1：
//!
//!  - 笔刷形状由**球心角**定义（`acos(dot(d, n))`），而不是 UV 平面距离，
//!    因此跨面、跨极点都天然连续；
//!  - 笔刷尺寸以米定义，换算成角度 `θ = r / planet_radius`；
//!  - 沿拖动路径按固定间距补间（dab），避免快速拖动时出现断点。

use glam::Vec3;

/// 球面笔刷参数。
#[derive(Clone, Copy, Debug)]
pub struct Brush {
    /// 笔刷半径（米），按地面距离定义。
    pub radius_m: f32,
    /// 每次 dab 的强度，单位是「每秒米数」或「每秒归一化量」，由工具决定。
    pub strength: f32,
    /// 硬度 `[0, 1]`：1 = 近乎台阶，0 = 完全柔和过渡。
    pub hardness: f32,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            radius_m: 50_000.0,
            strength: 200.0,
            hardness: 0.35,
        }
    }
}

impl Brush {
    /// 把笔刷半径换算成球心角（弧度）。
    #[inline]
    pub fn angular_radius(&self, planet_radius_m: f32) -> f32 {
        (self.radius_m / planet_radius_m.max(1.0)).clamp(0.0, std::f32::consts::PI)
    }
}

/// 笔刷落差曲线。
///
/// - `t` 为归一化角距离，`0` = 笔刷中心，`1` = 笔刷边缘；
/// - `hardness` 越大，平坦核心越宽，边缘越陡。
///
/// 返回 `[0, 1]`，单调不增，`falloff(0) == 1`，`falloff(1) == 0`。
#[inline]
pub fn falloff(t: f32, hardness: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let h = hardness.clamp(0.0, 0.999);
    if t <= h {
        1.0
    } else {
        let u = (t - h) / (1.0 - h);
        // smoothstep：两端导数为 0，手感比线性更自然
        1.0 - (u * u * (3.0 - 2.0 * u))
    }
}

/// 球面线性插值。两点夹角极小时退化为线性插值后归一化。
#[inline]
pub fn slerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let a = a.normalize_or_zero();
    let b = b.normalize_or_zero();
    let dot = a.dot(b).clamp(-1.0, 1.0);
    let theta = dot.acos();
    if theta < 1e-5 {
        return (a + (b - a) * t).normalize_or_zero();
    }
    let sin_theta = theta.sin();
    if sin_theta.abs() < 1e-6 {
        // 对跖点：任意正交方向都可能，取一个稳定的中间路径
        let axis = if a.x.abs() < 0.9 {
            a.cross(Vec3::X)
        } else {
            a.cross(Vec3::Y)
        }
        .normalize_or_zero();
        return (a * (t * std::f32::consts::PI).cos()
            + axis * (t * std::f32::consts::PI).sin())
        .normalize_or_zero();
    }
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    (a * wa + b * wb).normalize_or_zero()
}

/// 沿 `from -> to` 的大圆生成补间 dab 位置。
///
/// - `from` 为上一次 dab 的位置（不重复返回）；
/// - `to` 为本次鼠标位置（总是包含在结果里）；
/// - `spacing_rad` 为相邻 dab 的角间距，建议取 `笔刷角半径 / 4`。
///
/// 返回的点数约等于 `ceil(角距离 / spacing_rad)`，保证快速拖动也不会断线。
pub fn stroke_dabs(from: Vec3, to: Vec3, spacing_rad: f32) -> Vec<Vec3> {
    let a = from.normalize_or_zero();
    let b = to.normalize_or_zero();
    let angle = a.dot(b).clamp(-1.0, 1.0).acos();
    let spacing = spacing_rad.max(1e-6);

    let steps = (angle / spacing).ceil() as usize;
    let steps = steps.clamp(1, 4096); // 防御性上限，避免极端输入卡死

    let mut out = Vec::with_capacity(steps);
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        out.push(slerp(a, b, t));
    }
    out
}

/// 球冠覆盖的角半径（包含笔刷边缘）。
#[inline]
pub fn cap_radius(brush: &Brush, planet_radius_m: f32) -> f32 {
    brush.angular_radius(planet_radius_m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(lon_deg: f32, lat_deg: f32) -> Vec3 {
        let lon = lon_deg.to_radians();
        let lat = lat_deg.to_radians();
        Vec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
    }

    #[test]
    fn falloff_endpoints() {
        for h in [0.0, 0.25, 0.5, 0.9] {
            assert!((falloff(0.0, h) - 1.0).abs() < 1e-6);
            assert!(falloff(1.0, h).abs() < 1e-6);
            assert!(falloff(1.5, h).abs() < 1e-6);
        }
    }

    #[test]
    fn falloff_is_monotonic() {
        for h in [0.0, 0.3, 0.6, 0.95] {
            let mut prev = falloff(0.0, h);
            for i in 1..=100 {
                let v = falloff(i as f32 / 100.0, h);
                assert!(v <= prev + 1e-6, "not monotonic at h={h} t={i}");
                prev = v;
            }
        }
    }

    #[test]
    fn hardness_widens_flat_core() {
        // 硬度高时，靠近中心的一圈也保持满强度
        assert!(falloff(0.5, 0.9) > falloff(0.5, 0.1));
        // 硬度 0.9 时 t=0.5 仍在平台内
        assert!((falloff(0.5, 0.9) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn angular_radius_scales_with_radius() {
        let b = Brush {
            radius_m: 6371.0,
            ..Default::default()
        };
        // 半径 6371km 的星球上，6371m 的笔刷 = 0.001 rad
        assert!((b.angular_radius(6_371_000.0) - 0.001).abs() < 1e-6);
    }

    #[test]
    fn slerp_hits_endpoints() {
        let a = dir(10.0, 20.0);
        let b = dir(120.0, -35.0);
        assert!((slerp(a, b, 0.0) - a).length() < 1e-5);
        assert!((slerp(a, b, 1.0) - b).length() < 1e-5);
    }

    #[test]
    fn slerp_stays_on_sphere() {
        let a = dir(0.0, 0.0);
        let b = dir(90.0, 0.0);
        for i in 0..=100 {
            let p = slerp(a, b, i as f32 / 100.0);
            assert!((p.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn slerp_handles_identical_points() {
        let a = dir(45.0, 45.0);
        let p = slerp(a, a, 0.5);
        assert!((p - a).length() < 1e-5);
    }

    #[test]
    fn slerp_handles_antipodal_points() {
        let a = Vec3::X;
        let b = -Vec3::X;
        let p = slerp(a, b, 0.5);
        assert!((p.length() - 1.0).abs() < 1e-4);
        // 中点必须与两端都近似垂直
        assert!(p.dot(a).abs() < 1e-3);
    }

    #[test]
    fn dabs_are_evenly_spaced() {
        let a = dir(0.0, 0.0);
        let b = dir(90.0, 0.0); // 1.5708 rad
        let spacing = 0.1;
        let dabs = stroke_dabs(a, b, spacing);
        assert!(!dabs.is_empty());

        // 总步数应为 ceil(1.5708 / 0.1) = 16
        assert_eq!(dabs.len(), 16);

        // 起点到第一个 dab、相邻 dab、最后到终点，间距都应接近 spacing
        let mut prev = a;
        for d in &dabs {
            let step = prev.dot(*d).clamp(-1.0, 1.0).acos();
            assert!(
                (step - 1.5708 / 16.0).abs() < 1e-3,
                "uneven step: {step}"
            );
            prev = *d;
        }
        assert!((prev - b).length() < 1e-4);
    }

    #[test]
    fn dabs_never_gap_on_fast_drag() {
        // 快速拖动：两帧之间跨越 40°，间距 1°
        let a = dir(0.0, 0.0);
        let b = dir(40.0, 0.0);
        let dabs = stroke_dabs(a, b, 1.0_f32.to_radians());
        let mut prev = a;
        for d in &dabs {
            let step = prev.dot(*d).clamp(-1.0, 1.0).acos();
            assert!(step <= 1.1_f32.to_radians(), "gap too large: {step}");
            prev = *d;
        }
    }

    #[test]
    fn dabs_handle_zero_distance() {
        let a = dir(30.0, 30.0);
        let dabs = stroke_dabs(a, a, 0.001);
        // 距离为 0 时应该没有补间（或只有终点），不能死循环或返回海量点
        assert!(dabs.len() <= 1);
    }

    #[test]
    fn dabs_handle_long_arc() {
        // 横跨半个地球也不能爆掉
        let a = Vec3::Z;
        let b = -Vec3::Z;
        let dabs = stroke_dabs(a, b, 0.01);
        assert!(dabs.len() <= 4096);
        assert!(!dabs.is_empty());
    }
}
