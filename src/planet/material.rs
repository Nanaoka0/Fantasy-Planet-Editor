//! 地表反照率（albedo）调色：由「分层设色」色带（`planet::palette`）驱动。
//!
//! 导出反照率贴图、右上角小地图和 `assets/shaders/planet.wgsl` 的着色
//! 使用**同一张 256 级查找表**（[`GradientLut`] / `PaletteLut` uniform）：
//!
//!  1. 颜色由相对海平面的海拔查色带得到（`pos = 0.5` 正好是海平面）；
//!  2. 陆地再叠一层坡度阴影（只压暗、不改色相）和高纬雪盖；
//!  3. 极地海冰 / 冰盖统一染色带的最高端颜色（默认方案里就是雪白）。
//!
//! 输出的是 **sRGB** 颜色（画家/引擎期望的基础色），不做光照；
//! 着色器里把色带预线性化后再做光照与色调映射——那些是"显示效果"，不属于材质。

use glam::Vec3;

use crate::planet::palette::{GradientLut, HypsometricScheme, WATER_TOP_T};

/// 与着色器同款的 `smoothstep`，`e0 == e1` 时退化为阶跃。
#[inline]
pub fn smoothstep01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).abs().max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 水面之下。
#[inline]
pub fn is_water(height_m: f32, sea_level_m: f32) -> bool {
    height_m < sea_level_m
}

/// 某个地表点的反照率（sRGB，`[0, 1]³`）。
///
/// - `height_m`：该点的绝对海拔（米）；
/// - `sea_level_m`：海平面高度（米）；
/// - `slope01`：`1 - dot(法线, 球面法线)`，0 = 平地，1 = 垂直崖壁；
/// - `dir`：该点的球面单位方向（用 `abs(dir.y)` 表示纬度，0 赤道，1 两极）；
/// - `lut`：当前分层设色方案生成的查找表（同一帧导出里只建一次）。
pub fn albedo(
    height_m: f32,
    sea_level_m: f32,
    slope01: f32,
    dir: Vec3,
    lut: &GradientLut,
) -> Vec3 {
    let alt = height_m - sea_level_m;
    let lat = dir.y.abs().clamp(0.0, 1.0);
    let slope = slope01.clamp(0.0, 1.0);
    // 雪 / 冰的颜色取色带最高端，跟随用户选的方案（默认是雪白）。
    let peak = lut.sample(1.0);

    let mut color = if alt < 0.0 {
        // 水下：按色带左半边查色；贴近海岸的浅水不采到 0.5 的滩涂色。
        let t = HypsometricScheme::elevation_t(height_m, sea_level_m).min(WATER_TOP_T);
        lut.sample(t)
    } else {
        // 陆地：按海拔查色带。
        let t = HypsometricScheme::elevation_t(height_m, sea_level_m);
        let mut c = lut.sample(t);
        // 坡度阴影：陡坡略暗，保留地貌可读性，不改色相。
        let shade = 1.0 - 0.38 * smoothstep01(0.08, 0.55, slope);
        c *= shade;
        // 高纬陆地的雪盖（与旧调色板一致：高纬 + 一定海拔才积雪）。
        let snow_lat = smoothstep01(0.68, 0.90, lat) * smoothstep01(300.0, 1200.0, alt);
        c.lerp(peak, snow_lat.clamp(0.0, 1.0))
    };

    // 极地海冰 / 冰盖：边缘用高度扰动，避免出现一圈生硬的圆边。
    let lat_ice = lat + height_m * 0.00004;
    let ice = smoothstep01(0.93, 0.985, lat_ice);
    color = color.lerp(peak, ice * 0.95);
    color
}

/// `Vec3`（`[0,1]`）-> sRGB 8-bit 三元组。
#[inline]
pub fn to_rgb8(c: Vec3) -> [u8; 3] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [q(c.x), q(c.y), q(c.z)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_lut() -> GradientLut {
        HypsometricScheme::default().lut()
    }

    fn lum(c: Vec3) -> f32 {
        0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
    }

    #[test]
    fn deeper_water_is_darker() {
        let dir = Vec3::X;
        let lut = default_lut();
        let shallow = albedo(-50.0, 0.0, 0.0, dir, &lut);
        let mid = albedo(-1500.0, 0.0, 0.0, dir, &lut);
        let deep = albedo(-4000.0, 0.0, 0.0, dir, &lut);
        assert!(lum(deep) < lum(mid), "{deep:?} vs {mid:?}");
        assert!(lum(mid) < lum(shallow), "{mid:?} vs {shallow:?}");
    }

    #[test]
    fn shoreline_is_brighter_than_grass() {
        let dir = Vec3::X;
        let lut = default_lut();
        let beach = albedo(2.0, 0.0, 0.0, dir, &lut);
        let inland = albedo(600.0, 0.0, 0.0, dir, &lut);
        assert!(lum(beach) > lum(inland), "沙滩 {beach:?} 应亮于草地 {inland:?}");
    }

    #[test]
    fn high_peaks_are_snow_capped() {
        let lut = default_lut();
        let peak = albedo(5200.0, 0.0, 0.0, Vec3::X, &lut);
        assert!(
            peak.x > 0.85 && peak.y > 0.85 && peak.z > 0.85,
            "5200 m 应几乎纯白，实际 {peak:?}"
        );
    }

    #[test]
    fn steep_slopes_expose_dark_rock() {
        let dir = Vec3::X;
        let lut = default_lut();
        let flat = albedo(2200.0, 0.0, 0.0, dir, &lut);
        let cliff = albedo(2200.0, 0.0, 0.6, dir, &lut);
        assert!(lum(cliff) < lum(flat), "陡坡 {cliff:?} 应暗于平地 {flat:?}");
    }

    #[test]
    fn polar_ocean_freezes_over() {
        let lut = default_lut();
        // 极地海冰的阈值是 |y| > 0.93，与纬度直接相关
        let ice = albedo(-500.0, 0.0, 0.0, Vec3::new(0.1, 0.99, 0.0), &lut);
        assert!(lum(ice) > 0.7, "极地海面应当结冰，实际 {ice:?}");
        let open = albedo(-500.0, 0.0, 0.0, Vec3::new(1.0, 0.0, 0.0), &lut);
        // 浅海是偏亮的青蓝，不能用"暗"来判断；冰应当明显更亮且更白。
        assert!(
            lum(open) < lum(ice) * 0.7,
            "赤道海面不应结冰，实际 {open:?} vs 冰 {ice:?}"
        );
        assert!(open.z > open.x * 2.0, "海水应当蓝多于红：{open:?}");
    }

    #[test]
    fn sea_level_shift_moves_the_coastline() {
        let dir = Vec3::X;
        let lut = default_lut();
        let dry = albedo(100.0, 0.0, 0.0, dir, &lut);
        let flooded = albedo(100.0, 300.0, 0.0, dir, &lut);
        // 陆地是绿主导（g > b），水是蓝主导（b > g）。
        assert!(dry.y > dry.z, "陆地应偏绿：{dry:?}");
        assert!(flooded.z > flooded.y, "抬高海平面后同一高度应变成水：{flooded:?}");
    }

    #[test]
    fn custom_scheme_replaces_the_palette() {
        // 一个全绿的方案：无论海拔多高（非极地）都应是纯绿。
        let green = HypsometricScheme {
            name: "green".into(),
            stops: vec![
                crate::planet::palette::ColorStop { pos: 0.0, color: [0, 255, 0] },
                crate::planet::palette::ColorStop { pos: 1.0, color: [0, 255, 0] },
            ],
        };
        let lut = green.lut();
        let land = to_rgb8(albedo(3000.0, 0.0, 0.0, Vec3::X, &lut));
        let water = to_rgb8(albedo(-3000.0, 0.0, 0.0, Vec3::X, &lut));
        assert_eq!(land, [0, 255, 0]);
        assert_eq!(water, [0, 255, 0]);
        // 同样高度在默认方案里是雪白，证明输出确实由方案驱动。
        let default = to_rgb8(albedo(5200.0, 0.0, 0.0, Vec3::X, &default_lut()));
        assert!(default[0] > 200 && default[1] > 200 && default[2] > 200, "{default:?}");
    }

    #[test]
    fn rgb8_round_trips_extremes() {
        assert_eq!(to_rgb8(Vec3::ZERO), [0, 0, 0]);
        assert_eq!(to_rgb8(Vec3::ONE), [255, 255, 255]);
        assert_eq!(to_rgb8(Vec3::new(2.0, -1.0, 0.5)), [255, 0, 128]);
    }
}
