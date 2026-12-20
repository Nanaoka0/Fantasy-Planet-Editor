//! 分层设色（hypsometric tinting）色带。
//!
//! 一套方案就是一条「高度 → 颜色」的渐变条（类似 Photoshop 的渐变映射）：
//! 色标 `pos ∈ [0, 1]` 线性对应相对海平面的海拔
//! [`ELEVATION_MIN_M`, `ELEVATION_MAX_M`]（`-8000 m .. +8000 m`），
//! 所以 **海平面固定在 `pos = 0.5`**，左半边是水下、右半边是陆地。
//!
//! 颜色在 sRGB 空间里插值：与原来的手写调色板 `material` 行为一致，
//! 也与 DCC 工具里「基础色贴图按 sRGB 插值」的直觉一致。
//!
//! 本模块是纯领域逻辑（无文件 IO）：UI 用 [`HypsometricScheme::to_json_pretty`]
//! 导出、[`HypsometricScheme::from_json`] 导入，文件读写留在表现层。

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// 调色板查找表尺寸（CPU 与 GPU 共用同一张 256 级表）。
pub const LUT_SIZE: usize = 256;
/// 色带左端对应的海拔（米，相对海平面）。
pub const ELEVATION_MIN_M: f32 = -8_000.0;
/// 色带右端对应的海拔（米，相对海平面）。
pub const ELEVATION_MAX_M: f32 = 8_000.0;
/// 色带总跨度（米）。
pub const ELEVATION_SPAN_M: f32 = ELEVATION_MAX_M - ELEVATION_MIN_M;
/// 海平面在色带上的位置（左半海洋、右半陆地）。
pub const SEA_LEVEL_T: f32 = 0.5;
/// 水下采样上限：紧贴海岸的浅水不会采到 `pos = 0.5` 的滩涂色。
pub const WATER_TOP_T: f32 = 0.487;

/// 一条色带允许的最少 / 最多色标数。
pub const MIN_STOPS: usize = 2;
pub const MAX_STOPS: usize = 16;

/// 一个色标：位置 `pos ∈ [0, 1]`（sRGB 8-bit 颜色）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorStop {
    pub pos: f32,
    pub color: [u8; 3],
}

/// 一套分层设色方案。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HypsometricScheme {
    pub name: String,
    pub stops: Vec<ColorStop>,
}

/// 预计算好的 256 级查找表：CPU 用 sRGB，GPU 用线性 RGB。
#[derive(Clone, Debug)]
pub struct GradientLut {
    srgb: [Vec3; LUT_SIZE],
    linear: [[f32; 4]; LUT_SIZE],
}

impl GradientLut {
    /// 按位置 `t ∈ [0, 1]` 查 sRGB 颜色（在相邻表项间线性插值）。
    #[inline]
    pub fn sample(&self, t: f32) -> Vec3 {
        let x = t.clamp(0.0, 1.0) * (LUT_SIZE - 1) as f32;
        let i0 = (x.floor() as usize).min(LUT_SIZE - 1);
        let i1 = (i0 + 1).min(LUT_SIZE - 1);
        self.srgb[i0].lerp(self.srgb[i1], x - i0 as f32)
    }

    /// 线性空间 RGBA 表：直接拷进渲染 uniform 供 WGSL 采样。
    #[inline]
    pub fn linear_rgba(&self) -> &[[f32; 4]; LUT_SIZE] {
        &self.linear
    }
}

impl Default for HypsometricScheme {
    fn default() -> Self {
        builtin_schemes().remove(0)
    }
}

impl HypsometricScheme {
    /// 相对海拔（米）→ 色带位置 `t ∈ [0, 1]`；海平面正好在 0.5。
    #[inline]
    pub fn elevation_t(height_m: f32, sea_level_m: f32) -> f32 {
        ((height_m - sea_level_m - ELEVATION_MIN_M) / ELEVATION_SPAN_M).clamp(0.0, 1.0)
    }

    /// 色带位置 → 相对海拔（米），给界面显示色标含义。
    #[inline]
    pub fn altitude_m(t: f32) -> f32 {
        (t - SEA_LEVEL_T) * ELEVATION_SPAN_M
    }

    /// 修整色标：位置夹到 `[0, 1]`、按位置稳定排序、截到上限。
    pub fn normalize(&mut self) {
        for s in &mut self.stops {
            s.pos = if s.pos.is_finite() {
                s.pos.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        if self.stops.len() > MAX_STOPS {
            self.stops.truncate(MAX_STOPS);
        }
        self.stops.sort_by(|a, b| a.pos.total_cmp(&b.pos));
    }

    /// 校验并规范化（导入 JSON / 替换方案时用）。
    pub fn validate(mut self) -> Result<Self, String> {
        self.name = self.name.trim().to_string();
        if self.name.is_empty() {
            self.name = "自定义方案".to_string();
        }
        if self.stops.len() < MIN_STOPS {
            return Err(format!("色标太少：至少需要 {MIN_STOPS} 个，实际 {}", self.stops.len()));
        }
        if self.stops.len() > MAX_STOPS {
            return Err(format!("色标太多：最多支持 {MAX_STOPS} 个，实际 {}", self.stops.len()));
        }
        for s in &self.stops {
            if !s.pos.is_finite() || !(0.0..=1.0).contains(&s.pos) {
                return Err(format!("色标位置必须在 0–1 之间，实际 {}", s.pos));
            }
        }
        self.normalize();
        Ok(self)
    }

    /// 按位置 `t ∈ [0, 1]` 取 sRGB 颜色：色标间线性插值，两端夹紧。
    ///
    /// 约定 `stops` 已按 `pos` 升序（由 [`Self::normalize`] / 编辑方法保证）。
    pub fn sample(&self, t: f32) -> Vec3 {
        let t = t.clamp(0.0, 1.0);
        let Some(first) = self.stops.first() else {
            return Vec3::new(0.5, 0.5, 0.5);
        };
        if t <= first.pos {
            return rgb_to_vec3(first.color);
        }
        let last = self.stops.last().expect("non-empty");
        if t >= last.pos {
            return rgb_to_vec3(last.color);
        }
        for pair in self.stops.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if t <= b.pos {
                let span = (b.pos - a.pos).max(1e-6);
                let f = ((t - a.pos) / span).clamp(0.0, 1.0);
                return rgb_to_vec3(a.color).lerp(rgb_to_vec3(b.color), f);
            }
        }
        rgb_to_vec3(last.color)
    }

    /// 生成 256 级查找表。
    pub fn lut(&self) -> GradientLut {
        let mut srgb = [Vec3::ZERO; LUT_SIZE];
        let mut linear = [[0.0f32; 4]; LUT_SIZE];
        let last = (LUT_SIZE - 1) as f32;
        for (i, slot) in srgb.iter_mut().enumerate() {
            let t = i as f32 / last;
            let c = self.sample(t);
            *slot = c;
            linear[i] = [
                c.x.max(0.0).powf(2.2),
                c.y.max(0.0).powf(2.2),
                c.z.max(0.0).powf(2.2),
                1.0,
            ];
        }
        GradientLut { srgb, linear }
    }

    /// 在 `pos` 处插入一个取当前渐变色的色标，返回它在排序后的下标。
    /// 已达上限时返回 `None`。
    pub fn add_stop(&mut self, pos: f32) -> Option<usize> {
        if self.stops.len() >= MAX_STOPS {
            return None;
        }
        let pos = pos.clamp(0.0, 1.0);
        let color = to_rgb8(self.sample(pos));
        let at = self.stops.partition_point(|s| s.pos <= pos);
        self.stops.insert(at, ColorStop { pos, color });
        Some(at)
    }

    /// 删除一个色标；至少保留 [`MIN_STOPS`] 个，否则返回 `false`。
    pub fn remove_stop(&mut self, idx: usize) -> bool {
        if self.stops.len() <= MIN_STOPS || idx >= self.stops.len() {
            return false;
        }
        self.stops.remove(idx);
        true
    }

    /// 移动一个色标并保持按位置排序；返回移动后它所在的新下标。
    pub fn set_stop_pos(&mut self, idx: usize, pos: f32) -> usize {
        if idx >= self.stops.len() {
            return idx;
        }
        let mut stop = self.stops.remove(idx);
        stop.pos = pos.clamp(0.0, 1.0);
        let at = self.stops.partition_point(|s| s.pos <= stop.pos);
        self.stops.insert(at, stop);
        at
    }

    /// 序列化成带缩进、可读的 JSON。
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// 从 JSON 导入并校验。
    pub fn from_json(text: &str) -> Result<Self, String> {
        let scheme: Self =
            serde_json::from_str(text).map_err(|e| format!("方案 JSON 解析失败: {e}"))?;
        scheme.validate()
    }
}

#[inline]
fn rgb_to_vec3(c: [u8; 3]) -> Vec3 {
    Vec3::new(c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0)
}

#[inline]
fn to_rgb8(c: Vec3) -> [u8; 3] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [q(c.x), q(c.y), q(c.z)]
}

#[allow(clippy::too_many_arguments)]
fn scheme(name: &str, stops: &[(f32, [u8; 3])]) -> HypsometricScheme {
    HypsometricScheme {
        name: name.to_string(),
        stops: stops
            .iter()
            .map(|&(pos, color)| ColorStop { pos, color })
            .collect(),
    }
}

/// 内置分层设色方案。第一套是默认的「地球写实」。
///
/// 所有内置方案都遵守同一约定：`pos < 0.5` 是水下、`pos = 0.5` 附近是岸线、
/// `pos > 0.5` 是陆地到山顶；水下最浅一端放在 [`WATER_TOP_T`]。
pub fn builtin_schemes() -> Vec<HypsometricScheme> {
    vec![
        // 默认：接近原先手写的「高度 + 坡度 + 纬度」配色，但雪线由色带控制。
        scheme(
            "地球写实",
            &[
                (0.000, [2, 10, 24]),
                (0.120, [3, 14, 34]),
                (0.240, [4, 19, 46]),
                (0.330, [7, 32, 70]),
                (0.400, [10, 48, 97]),
                (0.450, [18, 78, 126]),
                (WATER_TOP_T, [31, 117, 153]),
                (0.500, [199, 184, 133]),
                (0.512, [112, 134, 84]),
                (0.540, [64, 106, 48]),
                (0.580, [56, 99, 42]),
                (0.640, [68, 100, 52]),
                (0.700, [116, 108, 82]),
                (0.760, [112, 104, 94]),
                (0.800, [238, 241, 246]),
                (1.000, [252, 253, 255]),
            ],
        ),
        // 地图册式的经典分层设色：深蓝海 → 浅青浅海 → 绿 → 黄 → 棕 → 雪白。
        scheme(
            "经典分层设色",
            &[
                (0.000, [6, 26, 62]),
                (0.180, [12, 58, 118]),
                (0.340, [35, 103, 166]),
                (0.440, [101, 168, 206]),
                (WATER_TOP_T, [168, 214, 228]),
                (0.500, [240, 230, 186]),
                (0.514, [74, 142, 72]),
                (0.535, [132, 176, 86]),
                (0.560, [205, 194, 104]),
                (0.600, [196, 158, 88]),
                (0.650, [168, 120, 74]),
                (0.720, [138, 90, 60]),
                (0.785, [112, 72, 58]),
                (0.830, [242, 242, 240]),
                (1.000, [252, 252, 252]),
            ],
        ),
        // 复古羊皮纸：低饱和青灰海 + 羊皮纸、棕褐山地。
        scheme(
            "复古羊皮纸",
            &[
                (0.000, [24, 34, 40]),
                (0.240, [24, 52, 62]),
                (0.400, [36, 80, 88]),
                (WATER_TOP_T, [72, 116, 118]),
                (0.500, [216, 198, 160]),
                (0.516, [200, 180, 138]),
                (0.560, [188, 166, 124]),
                (0.640, [166, 140, 102]),
                (0.720, [138, 110, 80]),
                (0.790, [108, 84, 64]),
                (0.850, [240, 232, 212]),
                (1.000, [248, 242, 228]),
            ],
        ),
        // 黑白灰：适合看地貌 / 打印或做遮罩参考。
        scheme(
            "黑白地形",
            &[
                (0.000, [6, 6, 6]),
                (0.240, [16, 16, 16]),
                (0.400, [34, 34, 34]),
                (WATER_TOP_T, [72, 72, 72]),
                (0.500, [126, 126, 126]),
                (0.520, [150, 150, 150]),
                (0.600, [172, 172, 172]),
                (0.720, [198, 198, 198]),
                (0.800, [226, 226, 226]),
                (0.860, [244, 244, 244]),
                (1.000, [252, 252, 252]),
            ],
        ),
        // 热力彩虹：海底紫蓝 → 浅海青绿 → 陆地黄绿 → 橙红 → 峰顶暖白。
        scheme(
            "热力彩虹",
            &[
                (0.000, [18, 8, 52]),
                (0.160, [34, 16, 108]),
                (0.320, [10, 72, 172]),
                (0.430, [0, 150, 186]),
                (WATER_TOP_T, [0, 196, 156]),
                (0.500, [232, 226, 120]),
                (0.530, [168, 214, 48]),
                (0.590, [236, 206, 36]),
                (0.660, [250, 148, 24]),
                (0.740, [230, 74, 28]),
                (0.810, [176, 32, 42]),
                (0.870, [248, 216, 190]),
                (1.000, [255, 250, 240]),
            ],
        ),
        // 柔和粉彩：低对比、偏浅的插画配色。
        scheme(
            "柔和粉彩",
            &[
                (0.000, [112, 142, 184]),
                (0.240, [128, 162, 198]),
                (0.400, [150, 188, 214]),
                (WATER_TOP_T, [176, 212, 224]),
                (0.500, [246, 236, 206]),
                (0.514, [196, 216, 168]),
                (0.560, [174, 204, 150]),
                (0.650, [154, 188, 132]),
                (0.740, [190, 168, 148]),
                (0.800, [214, 196, 178]),
                (0.850, [244, 240, 232]),
                (1.000, [252, 250, 246]),
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_sorted_and_cover_the_whole_ramp() {
        let schemes = builtin_schemes();
        assert!(schemes.len() >= 4, "内置方案太少: {}", schemes.len());
        let mut names = std::collections::HashSet::new();
        for s in &schemes {
            assert!(names.insert(s.name.clone()), "内置方案重名: {}", s.name);
            assert!((MIN_STOPS..=MAX_STOPS).contains(&s.stops.len()), "{} 色标数 {}", s.name, s.stops.len());
            assert_eq!(s.stops[0].pos, 0.0, "{} 左端未贴到 0", s.name);
            assert_eq!(s.stops.last().unwrap().pos, 1.0, "{} 右端未贴到 1", s.name);
            for pair in s.stops.windows(2) {
                assert!(pair[0].pos < pair[1].pos, "{} 色标未严格递增", s.name);
            }
            // 水下最浅端必须在 WATER_TOP_T，保证与材质的浅水采样点衔接。
            assert!(
                s.stops.iter().any(|st| (st.pos - WATER_TOP_T).abs() < 1e-6),
                "{} 缺少 WATER_TOP_T 色标",
                s.name
            );
            assert!(s.stops.iter().any(|st| st.pos == SEA_LEVEL_T), "{} 缺少海平面色标", s.name);
            // 校验自身能通过。
            assert!(s.clone().validate().is_ok());
        }
        assert_eq!(HypsometricScheme::default().name, "地球写实");
    }

    #[test]
    fn sample_interpolates_between_stops_and_clamps() {
        let s = HypsometricScheme {
            name: "t".into(),
            stops: vec![
                ColorStop { pos: 0.0, color: [0, 0, 0] },
                ColorStop { pos: 0.5, color: [100, 200, 50] },
                ColorStop { pos: 1.0, color: [255, 255, 255] },
            ],
        };
        assert_eq!(s.sample(-1.0), Vec3::ZERO);
        assert_eq!(s.sample(0.0), Vec3::ZERO);
        assert_eq!(s.sample(2.0), Vec3::ONE);
        let mid = s.sample(0.25);
        assert!((mid - Vec3::new(100.0 / 255.0 / 2.0, 200.0 / 255.0 / 2.0, 50.0 / 255.0 / 2.0)).length() < 1e-5, "{mid:?}");
        assert_eq!(s.sample(0.5), Vec3::new(100.0 / 255.0, 200.0 / 255.0, 50.0 / 255.0));
    }

    #[test]
    fn lut_matches_scheme_and_is_linearized() {
        let s = HypsometricScheme::default();
        let lut = s.lut();
        for t in [0.0f32, 0.1, 0.25, 0.487, 0.5, 0.73, 1.0] {
            let direct = s.sample(t);
            let via_lut = lut.sample(t);
            // 256 级线性插值表在窄色标（如 0.5→0.512 的海岸段）附近是最多几个色的近似。
            assert!((direct - via_lut).length() < 0.12, "t={t}: {direct:?} vs {via_lut:?}");
        }
        let lin = lut.linear_rgba();
        let c = lin[0];
        assert_eq!(c.len(), 4);
        assert_eq!(c[3], 1.0);
        // LUT 左端（深海）应比右端（雪）暗得多。
        let lum = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(lum(lin[0]) < lum(lin[LUT_SIZE - 1]) * 0.2);
    }

    #[test]
    fn elevation_maps_sea_level_to_half() {
        assert_eq!(HypsometricScheme::elevation_t(0.0, 0.0), 0.5);
        assert_eq!(HypsometricScheme::elevation_t(3000.0, 3000.0), 0.5);
        assert_eq!(HypsometricScheme::elevation_t(0.0, 3000.0), 5000.0 / 16000.0);
        assert_eq!(HypsometricScheme::elevation_t(8000.0, 0.0), 1.0);
        assert_eq!(HypsometricScheme::elevation_t(-8000.0, 0.0), 0.0);
        assert!((HypsometricScheme::altitude_m(0.5) - 0.0).abs() < 1e-6);
        assert!((HypsometricScheme::altitude_m(0.75) - 4000.0).abs() < 1e-3);
        assert!((HypsometricScheme::altitude_m(0.25) + 4000.0).abs() < 1e-3);
    }

    #[test]
    fn stop_editing_keeps_order_and_selection() {
        let mut s = HypsometricScheme {
            name: "edit".into(),
            stops: vec![
                ColorStop { pos: 0.0, color: [0, 0, 0] },
                ColorStop { pos: 0.5, color: [120, 60, 30] },
                ColorStop { pos: 1.0, color: [255, 255, 255] },
            ],
        };
        // 把中间的棕色标拖到最左（0.1 之后），返回的新下标应仍指向棕色。
        let idx = s.set_stop_pos(1, 0.1);
        assert_eq!(idx, 1);
        assert_eq!(s.stops[1].color, [120, 60, 30]);
        assert_eq!(s.stops[0].pos, 0.0);
        // 拖到 0.8，越过原 1.0 之前：新下标 1。
        let idx = s.set_stop_pos(1, 0.8);
        assert_eq!(idx, 1);
        assert_eq!(s.stops[1].color, [120, 60, 30]);
        assert!(s.stops.windows(2).all(|p| p[0].pos <= p[1].pos));

        // 添加在 0.8 之后：插入到末尾之前，颜色取当前渐变色。
        let before = s.sample(0.9);
        let at = s.add_stop(0.9).unwrap();
        assert_eq!(at, 2);
        assert!((rgb_to_vec3(s.stops[2].color) - before).length() < 2e-2);
        assert!(s.remove_stop(2));
        assert!(s.remove_stop(1));
        assert!(!s.remove_stop(0), "少于 2 个色标时必须拒绝删除");
        assert_eq!(s.stops.len(), MIN_STOPS);

        // 上限保护。
        let mut full = HypsometricScheme::default();
        while full.stops.len() < MAX_STOPS {
            assert!(full.add_stop(0.6).is_some() || full.stops.len() == MAX_STOPS);
        }
        assert!(full.add_stop(0.6).is_none());
    }

    #[test]
    fn json_round_trip_and_invalid_files_are_rejected() {
        let s = HypsometricScheme::default();
        let json = s.to_json_pretty();
        let back = HypsometricScheme::from_json(&json).unwrap();
        assert_eq!(s, back);

        // 手工 JSON（乱序）能被规范化为升序。
        let text = r#"{"name":" 我的方案 ","stops":[
            {"pos":0.8,"color":[255,255,255]},
            {"pos":0.0,"color":[0,0,0]}
        ]}"#;
        let parsed = HypsometricScheme::from_json(text).unwrap();
        assert_eq!(parsed.name, "我的方案");
        assert_eq!(parsed.stops[0].pos, 0.0);
        assert_eq!(parsed.stops[1].pos, 0.8);

        // 少于两个色标 / 位置越界 / 非 JSON 都必须报错。
        assert!(HypsometricScheme::from_json(r#"{"name":"x","stops":[{"pos":0.5,"color":[1,2,3]}]}"#).is_err());
        assert!(HypsometricScheme::from_json(r#"{"name":"x","stops":[{"pos":-0.1,"color":[0,0,0]},{"pos":1.0,"color":[1,1,1]}]}"#).is_err());
        assert!(HypsometricScheme::from_json("not json").is_err());
    }
}
