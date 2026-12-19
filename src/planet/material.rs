//! 地表反照率（albedo）调色板。
//!
//! 导出反照率贴图时用，**与 `assets/shaders/planet.wgsl` 的配色保持一致**：
//! 同一套色带、同一组阈值。区别只有两点，都是为了贴图用途：
//!
//!  1. 输出的是 **sRGB** 颜色（画家/引擎期望的基础色），不做光照；
//!  2. 不做色调映射与大气边缘光——那些是"显示效果"，不属于材质。
//!
//! 这里刻意不复用「线性空间混合」，而是在 sRGB 空间直接插值：
//! 人眼对暗部的分辨更细，sRGB 混合在暗部更平滑，且与大多数 DCC 工具的
//! 基础色贴图行为一致。数值上的细微差异不影响色带顺序。

use glam::Vec3;

/// 与着色器同款的 `smoothstep`，`e0 == e1` 时退化为阶跃。
#[inline]
pub fn smoothstep01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).abs().max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// --- 调色板（sRGB，与 planet.wgsl 完全一致）---
const DEEP: Vec3 = Vec3::new(0.015, 0.075, 0.18);
const MID_OCEAN: Vec3 = Vec3::new(0.04, 0.19, 0.38);
const SHALLOW: Vec3 = Vec3::new(0.12, 0.46, 0.60);
const BEACH: Vec3 = Vec3::new(0.78, 0.72, 0.52);
const GRASS: Vec3 = Vec3::new(0.23, 0.40, 0.17);
const DRY_GRASS: Vec3 = Vec3::new(0.42, 0.44, 0.24);
const ROCK: Vec3 = Vec3::new(0.38, 0.35, 0.31);
const DARK_ROCK: Vec3 = Vec3::new(0.24, 0.22, 0.20);
const SNOW: Vec3 = Vec3::new(0.93, 0.95, 0.98);

/// 河流水面颜色（导出时沿河网矢量烧进彩色经纬图；与海水同色系、略偏青）。
pub const RIVER: Vec3 = Vec3::new(0.16, 0.45, 0.62);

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
/// - `dir`：该点的球面单位方向（用 `abs(dir.y)` 表示纬度，0 赤道，1 两极）。
pub fn albedo(height_m: f32, sea_level_m: f32, slope01: f32, dir: Vec3) -> Vec3 {
    let alt = height_m - sea_level_m;
    let lat = dir.y.abs().clamp(0.0, 1.0);
    let slope = slope01.clamp(0.0, 1.0);

    let mut color;

    if alt < 0.0 {
        // 海洋：按深度过渡（4200 m 到底）
        let depth = (-alt / 4200.0).clamp(0.0, 1.0);
        color = SHALLOW.lerp(MID_OCEAN, smoothstep01(0.0, 0.35, depth));
        color = color.lerp(DEEP, smoothstep01(0.35, 1.0, depth));
    } else {
        // 沙滩 -> 草地
        let beach_t = 1.0 - smoothstep01(6.0, 55.0, alt);
        color = GRASS.lerp(BEACH, beach_t * 0.70);

        // 干燥带：高纬度内陆偏黄
        let arid = smoothstep01(0.55, 0.95, lat) * (1.0 - smoothstep01(400.0, 2000.0, alt));
        color = color.lerp(DRY_GRASS, arid * 0.45);

        // 高海拔岩石
        color = color.lerp(ROCK, smoothstep01(1600.0, 3400.0, alt));

        // 陡坡裸岩
        color = color.lerp(DARK_ROCK, smoothstep01(0.10, 0.42, slope) * 0.85);

        // 雪线：高海拔 + 高纬度
        let snow_alt = smoothstep01(3400.0, 4600.0, alt);
        let snow_lat = smoothstep01(0.68, 0.90, lat);
        let snow_t = snow_alt.max(snow_lat * smoothstep01(300.0, 1200.0, alt));
        color = color.lerp(SNOW, snow_t.clamp(0.0, 1.0));

        // 陡坡存不住雪
        color = color.lerp(ROCK, smoothstep01(0.30, 0.55, slope) * snow_t);
    }

    // 极地海冰：边缘用高度扰动，避免出现一圈生硬的圆边
    let lat_ice = lat + height_m * 0.00004;
    let ice = smoothstep01(0.93, 0.985, lat_ice);
    color.lerp(SNOW, ice * 0.95)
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

    fn lum(c: Vec3) -> f32 {
        0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
    }

    #[test]
    fn deeper_water_is_darker() {
        let dir = Vec3::X;
        let shallow = albedo(-50.0, 0.0, 0.0, dir);
        let mid = albedo(-1500.0, 0.0, 0.0, dir);
        let deep = albedo(-4000.0, 0.0, 0.0, dir);
        assert!(lum(deep) < lum(mid), "{deep:?} vs {mid:?}");
        assert!(lum(mid) < lum(shallow), "{mid:?} vs {shallow:?}");
    }

    #[test]
    fn shoreline_is_brighter_than_grass() {
        let dir = Vec3::X;
        let beach = albedo(2.0, 0.0, 0.0, dir);
        let inland = albedo(600.0, 0.0, 0.0, dir);
        assert!(lum(beach) > lum(inland), "沙滩 {beach:?} 应亮于草地 {inland:?}");
    }

    #[test]
    fn high_peaks_are_snow_capped() {
        let peak = albedo(5200.0, 0.0, 0.0, Vec3::X);
        assert!(
            peak.x > 0.85 && peak.y > 0.85 && peak.z > 0.85,
            "5000 m 应几乎纯白，实际 {peak:?}"
        );
    }

    #[test]
    fn steep_slopes_expose_dark_rock() {
        let dir = Vec3::X;
        let flat = albedo(2200.0, 0.0, 0.0, dir);
        let cliff = albedo(2200.0, 0.0, 0.6, dir);
        assert!(lum(cliff) < lum(flat), "陡坡 {cliff:?} 应暗于平地 {flat:?}");
    }

    #[test]
    fn polar_ocean_freezes_over() {
        // 极地海冰的阈值是 |y| > 0.93，与纬度直接相关
        let ice = albedo(-500.0, 0.0, 0.0, Vec3::new(0.1, 0.99, 0.0));
        assert!(lum(ice) > 0.7, "极地海面应当结冰，实际 {ice:?}");
        let open = albedo(-500.0, 0.0, 0.0, Vec3::new(1.0, 0.0, 0.0));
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
        let dry = albedo(100.0, 0.0, 0.0, dir);
        let flooded = albedo(100.0, 300.0, 0.0, dir);
        // 陆地是绿主导（g > b），水是蓝主导（b > g）。
        assert!(dry.y > dry.z, "陆地应偏绿：{dry:?}");
        assert!(flooded.z > flooded.y, "抬高海平面后同一高度应变成水：{flooded:?}");
    }

    #[test]
    fn rgb8_round_trips_extremes() {
        assert_eq!(to_rgb8(Vec3::ZERO), [0, 0, 0]);
        assert_eq!(to_rgb8(Vec3::ONE), [255, 255, 255]);
        assert_eq!(to_rgb8(Vec3::new(2.0, -1.0, 0.5)), [255, 0, 128]);
    }
}
