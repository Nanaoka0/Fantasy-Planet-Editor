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

/// 地图模式的视口状态：2:1 经纬图在中央区域里的缩放与平移。
///
/// 纯几何（视口矩形以同一单位给出，通常是物理像素）：`zoom = 1` 时整张图
/// 完整放进视口（等比适配），`center_u/center_v` 是视口中心对准的图面位置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapView {
    /// 缩放倍数：`1` = 完整显示，`> 1` 放大。
    pub zoom: f32,
    /// 视口中心对应的经度参数 `u ∈ [0, 1]`。
    pub center_u: f32,
    /// 视口中心对应的纬度参数 `v ∈ [0, 1]`（0 = 北极）。
    pub center_v: f32,
}

impl Default for MapView {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            center_u: 0.5,
            center_v: 0.5,
        }
    }
}

impl MapView {
    pub const MIN_ZOOM: f32 = 1.0;
    pub const MAX_ZOOM: f32 = 24.0;

    /// 整张图在视口里适配后的基准尺寸（宽、高），2:1。
    pub fn fit_size(viewport: [f32; 4]) -> (f32, f32) {
        let vw = (viewport[2] - viewport[0]).max(1.0);
        let vh = (viewport[3] - viewport[1]).max(1.0);
        let fit_w = vw.min(vh * 2.0);
        (fit_w, fit_w * 0.5)
    }

    /// 按视口尺寸夹紧缩放与中心：放大后图面不能露出视口外的空白。
    pub fn clamp(&mut self, viewport: [f32; 4]) {
        let vw = (viewport[2] - viewport[0]).max(1.0);
        let vh = (viewport[3] - viewport[1]).max(1.0);
        self.zoom = if self.zoom.is_finite() {
            self.zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM)
        } else {
            1.0
        };
        let (fit_w, fit_h) = Self::fit_size(viewport);
        let w = fit_w * self.zoom;
        let h = fit_h * self.zoom;
        let half_u = (vw / (2.0 * w)).min(0.5);
        let half_v = (vh / (2.0 * h)).min(0.5);
        self.center_u = self.center_u.clamp(half_u, 1.0 - half_u);
        self.center_v = self.center_v.clamp(half_v, 1.0 - half_v);
        if !self.center_u.is_finite() {
            self.center_u = 0.5;
        }
        if !self.center_v.is_finite() {
            self.center_v = 0.5;
        }
    }

    /// 图面在视口里的屏幕矩形 `[x0, y0, x1, y1]`（与视口同单位）。
    pub fn image_rect(&self, viewport: [f32; 4]) -> [f32; 4] {
        let (fit_w, fit_h) = Self::fit_size(viewport);
        let zoom = self.zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        let w = fit_w * zoom;
        let h = fit_h * zoom;
        let cx = 0.5 * (viewport[0] + viewport[2]);
        let cy = 0.5 * (viewport[1] + viewport[3]);
        let x0 = cx - self.center_u * w;
        let y0 = cy - self.center_v * h;
        [x0, y0, x0 + w, y0 + h]
    }

    /// 屏幕坐标 -> 经纬图参数 `(u, v)`；允许落在图外（返回值可超出 `[0,1]`）。
    pub fn uv_from_px(&self, viewport: [f32; 4], x: f32, y: f32) -> [f32; 2] {
        let r = self.image_rect(viewport);
        let w = (r[2] - r[0]).max(1e-6);
        let h = (r[3] - r[1]).max(1e-6);
        [(x - r[0]) / w, (y - r[1]) / h]
    }

    /// 经纬图参数 `(u, v)` -> 屏幕坐标。
    pub fn px_from_uv(&self, viewport: [f32; 4], u: f32, v: f32) -> [f32; 2] {
        let r = self.image_rect(viewport);
        [r[0] + u * (r[2] - r[0]), r[1] + v * (r[3] - r[1])]
    }

    /// 屏幕坐标 -> 球面方向；落在图面之外返回 `None`。
    pub fn dir_from_px(&self, viewport: [f32; 4], x: f32, y: f32) -> Option<Vec3> {
        let [u, v] = self.uv_from_px(viewport, x, y);
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        Some(dir_from_equirect(u, v))
    }

    /// 拖动平移：内容跟随鼠标移动 `(dx, dy)`（与视口同单位）。
    pub fn pan_px(&mut self, viewport: [f32; 4], dx: f32, dy: f32) {
        let r = self.image_rect(viewport);
        let w = (r[2] - r[0]).max(1.0);
        let h = (r[3] - r[1]).max(1.0);
        self.center_u -= dx / w;
        self.center_v -= dy / h;
        self.clamp(viewport);
    }

    /// 以屏幕点 `(px, py)` 为焦点缩放：缩放前后该点下的图面位置不变。
    pub fn zoom_at(&mut self, viewport: [f32; 4], factor: f32, px: f32, py: f32) {
        if !(factor > 0.0) || !factor.is_finite() {
            return;
        }
        let [u, v] = self.uv_from_px(viewport, px, py);
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        self.zoom = (self.zoom * factor).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        let (fit_w, fit_h) = Self::fit_size(viewport);
        let w = fit_w * self.zoom;
        let h = fit_h * self.zoom;
        let cx = 0.5 * (viewport[0] + viewport[2]);
        let cy = 0.5 * (viewport[1] + viewport[3]);
        self.center_u = u + (cx - px) / w.max(1.0);
        self.center_v = v + (cy - py) / h.max(1.0);
        self.clamp(viewport);
    }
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

    #[test]
    fn map_view_fits_pans_and_zooms_around_cursor() {
        // 视口 800×600：2:1 图适配为 800×400，垂直居中
        let vp = [100.0, 50.0, 900.0, 650.0];
        let mut v = MapView::default();
        v.clamp(vp);
        let r = v.image_rect(vp);
        assert!((r[0] - 100.0).abs() < 1e-4 && (r[2] - 900.0).abs() < 1e-4);
        assert!((r[1] - 150.0).abs() < 1e-4 && (r[3] - 550.0).abs() < 1e-4);

        // 图中心 = (0.5, 0.5)
        let [x, y] = v.px_from_uv(vp, 0.5, 0.5);
        assert!((x - 500.0).abs() < 1e-3 && (y - 350.0).abs() < 1e-3);
        let d = v.dir_from_px(vp, x, y).unwrap();
        assert!((d - Vec3::X).length() < 1e-5, "0° 经线赤道应落在 +X: {d:?}");
        assert!(v.dir_from_px(vp, 50.0, 50.0).is_none(), "视口边缘在图外应为 None");

        // 光标处缩放：该点下的 (u,v) 不变
        let (px, py) = (620.0, 300.0);
        let uv_before = v.uv_from_px(vp, px, py);
        v.zoom_at(vp, 2.0, px, py);
        let uv_after = v.uv_from_px(vp, px, py);
        assert!((uv_before[0] - uv_after[0]).abs() < 1e-4);
        assert!((uv_before[1] - uv_after[1]).abs() < 1e-4);
        assert!((v.zoom - 2.0).abs() < 1e-5);

        // 放大后平移跟随鼠标，且不露出图外空白
        let before = v.uv_from_px(vp, 400.0, 300.0);
        v.pan_px(vp, 40.0, 20.0);
        let after = v.uv_from_px(vp, 400.0, 300.0);
        assert!(after[0] < before[0], "向右拖应看到更靠西的内容");
        assert!(after[1] < before[1], "向下拖应看到更靠北的内容");
        for _ in 0..50 {
            v.pan_px(vp, 500.0, 500.0);
        }
        let r = v.image_rect(vp);
        assert!(r[0] <= vp[0] + 1e-3 && r[1] <= vp[1] + 1e-3);
        assert!(r[2] >= vp[2] - 1e-3 && r[3] >= vp[3] - 1e-3);
        assert!((v.center_u - 0.25).abs() < 1e-4 && (v.center_v - 0.375).abs() < 1e-4);

        // 缩回 1 倍自动回中
        v.zoom_at(vp, 0.01, px, py);
        v.clamp(vp);
        assert!((v.zoom - 1.0).abs() < 1e-5);
        assert!((v.center_u - 0.5).abs() < 1e-5 && (v.center_v - 0.5).abs() < 1e-5);
    }
}
