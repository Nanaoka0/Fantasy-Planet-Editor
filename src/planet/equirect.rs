//! 经纬图（equirectangular）投影。
//!
//! 导出主交付是 2:1 的经纬图，所以这里定义**唯一的**经纬约定，
//! 所有烘焙（高度 / 法线 / 反照率 / 水面遮罩）都只走这一套换算。
//!
//! # 约定
//!
//! - `u ∈ [0, 1)` 向东增加，`u = 0` 是 -180° 经线，`u = 0.5` 是 0° 经线；
//! - `v ∈ [0, 1]` 向南增加，`v = 0` 是北极（图像第一行），`v = 1` 是南极；
//! - 世界方向与 `cube` 模块一致（右手系）：`+Y` 是北极，0° 经线落在 `+X`，
//!   90° 经线落在 `-Z`（从球外看 0° 经线时东在右侧，与地图、导出一致）：
//!
//! ```text
//! dir(u, v) = ( cos(lat)·cos(lon), sin(lat), -cos(lat)·sin(lon) )
//! lon = (u - 0.5) · 2π        lat = (0.5 - v) · π
//! ```
//!
//! - 像素采样一律取**像素中心** `((x+0.5)/w, (y+0.5)/h)`：这样最上一行/最下一行
//!   不会正好落在极点这个奇异点上，法线差分也不会出现 0/0。

use glam::Vec3;

/// `2π`，避免每处都写 `std::f32::consts::TAU`。
pub const TAU: f32 = std::f32::consts::TAU;

/// 经纬图尺寸。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EquirectGrid {
    pub width: u32,
    pub height: u32,
}

impl EquirectGrid {
    /// 建一张 `width × height` 的经纬图。
    ///
    /// 标准经纬图是 2:1（`height = width / 2`），但这里不强制：
    /// 小尺寸测试图允许任意比例，方便断言。
    ///
    /// # Panics
    /// 宽高必须大于 0。
    pub fn new(width: u32, height: u32) -> Self {
        assert!(width > 0 && height > 0, "经纬图尺寸必须大于 0");
        Self { width, height }
    }

    /// 按宽度生成标准 2:1 网格。
    pub fn from_width(width: u32) -> Self {
        Self::new(width, (width / 2).max(1))
    }

    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// 像素中心对应的球面方向。
    #[inline]
    pub fn dir_at(&self, x: u32, y: u32) -> Vec3 {
        let u = (x as f32 + 0.5) / self.width as f32;
        let v = (y as f32 + 0.5) / self.height as f32;
        dir_from_equirect(u, v)
    }
}

/// 经纬坐标 -> 球面单位方向。
#[inline]
pub fn dir_from_equirect(u: f32, v: f32) -> Vec3 {
    let lon = (u - 0.5) * TAU;
    let lat = (0.5 - v) * std::f32::consts::PI;
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    Vec3::new(cos_lat * cos_lon, sin_lat, -cos_lat * sin_lon)
}

/// 球面方向 -> 经纬坐标。`u` 归一化到 `[0, 1)`，极点处经度无意义（返回 0.5）。
#[inline]
pub fn equirect_uv_from_dir(dir: Vec3) -> (f32, f32) {
    let d = dir.normalize_or_zero();
    let lat = d.y.clamp(-1.0, 1.0).asin();
    let v = 0.5 - lat / std::f32::consts::PI;
    // 极点附近 atan2 只剩噪声，直接给个稳定的经度
    if d.x * d.x + d.z * d.z < 1e-12 {
        return (0.5, v);
    }
    let u = ((-d.z).atan2(d.x) / TAU + 0.5).rem_euclid(1.0);
    (u, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::cube::{angle_between, Face};

    fn sample_dirs(n: usize) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(n);
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..n {
            let y = 1.0 - (i as f32 / (n as f32 - 1.0).max(1.0)) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            out.push(Vec3::new(theta.cos() * r, y, theta.sin() * r).normalize());
        }
        out
    }

    #[test]
    fn center_is_prime_meridian_on_equator() {
        let d = dir_from_equirect(0.5, 0.5);
        assert!((d - Vec3::X).length() < 1e-6, "{d:?}");
    }

    #[test]
    fn poles_are_up_and_down() {
        let north = dir_from_equirect(0.3, 0.0);
        let south = dir_from_equirect(0.8, 1.0);
        assert!(north.y > 0.999, "{north:?}");
        assert!(south.y < -0.999, "{south:?}");
    }

    #[test]
    fn east_is_to_the_right_of_the_map() {
        // u 向东增加：0° 经线处 90°E 应在 +X 面的右侧（从球外看，东在右）。
        let east = dir_from_equirect(0.5 + 1.0 / 360.0, 0.5);
        assert!(east.z < 0.0, "u 向东增加应沿 -Z 方向（东在右）: {east:?}");
        // 在 +X 面上，u_axis 是 -Z：偏东的点 s 必须为正。
        let d = dir_from_equirect(0.5 + 1.0 / 360.0, 0.5);
        let (face, s, _) = crate::planet::cube::face_st_from_dir(d);
        assert_eq!(face, Face::Px);
        assert!(s > 0.0, "偏东的点应在 +X 面右侧，实际 s={s} d={d:?}");
    }

    #[test]
    fn round_trip_dir_uv_dir() {
        for d in sample_dirs(5_000) {
            if d.y.abs() > 0.999 {
                continue; // 极点附近经度不唯一
            }
            let (u, v) = equirect_uv_from_dir(d);
            assert!((0.0..1.0).contains(&u), "u 越界: {u}");
            assert!((0.0..=1.0).contains(&v), "v 越界: {v}");
            let back = dir_from_equirect(u, v);
            // 近极点处 acos(dot) 在 f32 下只剩 ~1e-7 的分辨率，用向量差更稳。
            assert!(
                (back - d).length() < 1e-5,
                "dir={d:?} uv=({u},{v}) back={back:?}"
            );
        }
    }

    #[test]
    fn seam_wraps_smoothly() {
        // u=0 与 u=1 是同一条经线；网格最左列与最右列应当相邻而不是各奔东西。
        let w = 256u32;
        let g = EquirectGrid::new(w, w / 2);
        let left = g.dir_at(w - 1, 64);
        let right = g.dir_at(0, 64);
        let step = angle_between(left, right);
        let expected = TAU / w as f32;
        assert!(
            (step - expected).abs() < expected * 0.05,
            "接缝处跨距 {step}，应约等于一列 {expected}"
        );
    }

    #[test]
    fn pixel_centers_stay_on_sphere_and_off_the_pole() {
        let g = EquirectGrid::new(64, 32);
        for y in 0..g.height {
            for x in 0..g.width {
                let d = g.dir_at(x, y);
                assert!((d.length() - 1.0).abs() < 1e-5);
                // 最上一行也不该正好是极点，否则法线差分退化
                assert!(d.y.abs() < 0.9999, "第 {y} 行落在极点: {d:?}");
            }
        }
    }

    #[test]
    fn covers_all_six_cube_faces() {
        // 经纬图必须能采到六个面，否则说明投影只覆盖了半个球。
        let g = EquirectGrid::new(128, 64);
        let mut seen = [false; 6];
        for y in 0..g.height {
            for x in 0..g.width {
                let (face, _, _) = crate::planet::cube::face_st_from_dir(g.dir_at(x, y));
                seen[face as usize] = true;
            }
        }
        for face in Face::ALL {
            assert!(seen[face as usize], "{face:?} 一次都没被采到");
        }
    }
}
