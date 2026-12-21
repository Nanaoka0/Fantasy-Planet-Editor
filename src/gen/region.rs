//! 区域生成：在球面选区里随机生成地形，并平滑融合进周边地形。
//!
//! 纯 CPU、与分辨率无关的球面算法（只用 3D 球面方向上的 Perlin 噪声，
//! 因此跨面、跨接缝、跨极点天然连续）。核心步骤：
//!
//! 1. **趋势面**：沿选区边界（以及边界外一圈融合带宽度处）采样原始地形高度，
//!    在选区中心的切平面上最小二乘拟合一个平面 `T(dir) = base + g·t`，
//!    并把梯度与取值限制在边界高度附近。它代表「周边地形在这里大概有多高」。
//! 2. **局部随机地形**：`G(dir) = T(dir) + offset + relief · shape(seed, dir)`，
//!    `shape` 由多尺度 fBm + 域扭曲 + ridged 山脊组合，范围约 `[-1, 1]`，
//!    形态由风格预设（丘陵 / 山地 / 群岛 / 高原 / 盆地）决定。
//! 3. **融合**：只在选区内修改。到最近边界的角距离为 `d`，融合带角宽为 `b`，
//!    权重 `w = smoothstep(0, b, d)`：边界处 `w = 0` 且导数为 0（无论趋势面
//!    拟合得准不准，都不会出现硬切）；核心区 `w = 1`；最终
//!    `H = H0 + w · (G − H0)`。选区外的像素一个字节都不改。
//!
//! 本模块只计算并输出「每面脏矩形 + 新量化值」，不直接写高度场；
//! 写回、撤销快照与 GPU 上传由 `edit::region` / `app::session` 负责。

use std::f32::consts::TAU;

use glam::Vec3;
use rayon::prelude::*;

use crate::planet::cube::{dir_from_face_st, dir_from_texel, face_st_on, Face};
use crate::planet::height::{DirtyRect, HeightField};
use crate::planet::noise::{domain_warp, fbm, ridged, Fbm, Perlin3};
use crate::planet::region::RegionMask;

/// 区域生成风格预设。只决定形状函数的形态与默认参数，不改变「融合」规则。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionPreset {
    /// 丘陵：中等起伏的圆润丘陵
    Hills,
    /// 山地：高起伏 + 强山脊
    Mountains,
    /// 群岛：大片低谷中冒出零散岛屿
    Archipelago,
    /// 高原：顶部平坦、边缘陡峭
    Plateau,
    /// 盆地：中心下凹、四周较高
    Basin,
}

impl RegionPreset {
    /// 全部预设（界面下拉框顺序）。
    pub const ALL: [RegionPreset; 5] = [
        RegionPreset::Hills,
        RegionPreset::Mountains,
        RegionPreset::Archipelago,
        RegionPreset::Plateau,
        RegionPreset::Basin,
    ];

    /// 语言包键。
    pub fn label_key(self) -> &'static str {
        match self {
            RegionPreset::Hills => "region.preset.hills",
            RegionPreset::Mountains => "region.preset.mountains",
            RegionPreset::Archipelago => "region.preset.archipelago",
            RegionPreset::Plateau => "region.preset.plateau",
            RegionPreset::Basin => "region.preset.basin",
        }
    }

    /// 套用该预设的推荐参数（保留种子）。
    pub fn apply_to(self, params: &mut RegionParams) {
        let (relief_m, ridge, offset_m, blend_frac) = match self {
            RegionPreset::Hills => (1_400.0, 0.35, 0.0, 0.20),
            RegionPreset::Mountains => (3_200.0, 0.85, 400.0, 0.22),
            RegionPreset::Archipelago => (2_300.0, 0.40, 1_800.0, 0.20),
            RegionPreset::Plateau => (1_300.0, 0.15, 700.0, 0.25),
            RegionPreset::Basin => (1_000.0, 0.20, -600.0, 0.25),
        };
        params.preset = self;
        params.relief_m = relief_m;
        params.ridge = ridge;
        params.offset_m = offset_m;
        params.blend_frac = blend_frac;
    }
}

/// 区域生成参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionParams {
    /// 随机种子：同种子 + 同参数 + 同原高度 → 完全相同的结果。
    pub seed: u32,
    /// 局部起伏强度（米）。
    pub relief_m: f32,
    /// 山脉 / 崎岖度（0..1）：越大山脊越强、越尖锐。
    pub ridge: f32,
    /// 海拔偏移（米）：在趋势面之上整体抬升 / 压低。
    pub offset_m: f32,
    /// 融合带宽度占选区短边的比例（0.05..0.45）。
    pub blend_frac: f32,
    /// 风格预设。
    pub preset: RegionPreset,
}

impl Default for RegionParams {
    fn default() -> Self {
        let mut p = Self {
            seed: 2026,
            relief_m: 1_400.0,
            ridge: 0.35,
            offset_m: 0.0,
            blend_frac: 0.20,
            preset: RegionPreset::Hills,
        };
        RegionPreset::Hills.apply_to(&mut p);
        p.seed = 2026;
        p
    }
}

/// 区域生成的计算结果：每个面一块脏矩形及对应的新量化值（行优先）。
#[derive(Clone, Debug)]
pub struct RegionOutput {
    /// 每面实际发生变化的包围盒（空表示该面未改动）。
    pub rects: [DirtyRect; 6],
    /// 每面的新值，长度等于 `rects[i].area()`；与 `rects` 一一对应。
    pub data: [Vec<u16>; 6],
    /// 实际改动（新值 ≠ 旧值）的 texel 数，供日志与测试。
    pub changed_texels: u64,
}

impl Default for RegionOutput {
    fn default() -> Self {
        Self {
            rects: [DirtyRect::EMPTY; 6],
            data: std::array::from_fn(|_| Vec::new()),
            changed_texels: 0,
        }
    }
}

/// 在选区中心的切平面上拟合出的趋势面。
#[derive(Clone, Copy, Debug)]
pub struct TrendPlane {
    e: Vec3,
    n: Vec3,
    base: f32,
    grad_e: f32,
    grad_n: f32,
    lo: f32,
    hi: f32,
}

impl TrendPlane {
    /// 某方向上的趋势高度（米）。
    #[inline]
    pub fn eval(&self, dir: Vec3) -> f32 {
        let d = dir.normalize_or_zero();
        let t = (self.base + self.grad_e * d.dot(self.e) + self.grad_n * d.dot(self.n))
            .clamp(self.lo, self.hi);
        t
    }

    /// 趋势面在选区中心的值。
    #[inline]
    pub fn base(&self) -> f32 {
        self.base
    }
}

/// 以 `center` 为法向取一组正交切向基 `(e, n)`（与 `planet::region` 同约定）。
fn tangent_basis(center: Vec3) -> (Vec3, Vec3) {
    let hint = if center.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let e = hint.cross(center).normalize_or_zero();
    let n = center.cross(e).normalize_or_zero();
    (e, n)
}

/// 融合带角宽（弧度）：选区短边 × 比例，夹在 `[5%, 45%]`。
#[inline]
pub fn blend_width_rad(mask: &RegionMask, params: &RegionParams) -> f32 {
    let frac = params.blend_frac.clamp(0.05, 0.45);
    (frac * mask.short_side_rad()).max(1e-5)
}

/// 沿边界与边界外一圈（融合带宽度处）采样原始地形，拟合趋势面。
///
/// 特别把「融合带外围」也纳入采样：只拟合边界高度的话，边界外紧邻的
/// 地形如果正在上升/下降，趋势面会偏；纳入外围后，最终融合结果在边界
/// 两侧更贴近真实相邻地形。
pub fn fit_trend_plane(
    field: &HeightField,
    mask: &RegionMask,
    params: &RegionParams,
) -> TrendPlane {
    let center = mask.center();
    let (e, n) = tangent_basis(center);
    let radius = mask.angular_radius().max(1e-3);
    let blend = blend_width_rad(mask, params).min(0.5);

    let boundary = mask.sample_boundary(96);
    let mut samples: Vec<(Vec3, f32, f32)> = Vec::with_capacity(boundary.len() * 2);
    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    let mut push = |d: Vec3, w: f32, out: &mut Vec<(Vec3, f32, f32)>| {
        let h = field.height_m(d);
        if h.is_finite() {
            h_min = h_min.min(h);
            h_max = h_max.max(h);
            out.push((d, h, w));
        }
    };
    for &d in &boundary {
        push(d, 1.0, &mut samples);
        // 沿远离选区中心的方向外移一个融合带宽度。
        let out_t = d - center * d.dot(center);
        if out_t.length_squared() > 1e-8 {
            let out_t = out_t.normalize();
            let d_out = (d * blend.cos() + out_t * blend.sin()).normalize_or_zero();
            if d_out != Vec3::ZERO {
                push(d_out, 0.7, &mut samples);
            }
        }
    }
    // 兜底：退化选区时直接取中心高度。
    if samples.is_empty() {
        let h = field.height_m(center);
        return TrendPlane {
            e,
            n,
            base: h,
            grad_e: 0.0,
            grad_n: 0.0,
            lo: h,
            hi: h,
        };
    }

    // 加权最小二乘：h ≈ a + b·u + c·v，u = d·e，v = d·n。
    let mut m = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    let mut wsum = 0.0f64;
    let mut hsum = 0.0f64;
    for &(d, h, w) in &samples {
        let w = w as f64;
        let row = [1.0f64, d.dot(e) as f64, d.dot(n) as f64];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += w * row[i] * row[j];
            }
            rhs[i] += w * row[i] * h as f64;
        }
        wsum += w;
        hsum += w * h as f64;
    }
    let mean = (hsum / wsum.max(1e-9)) as f32;

    let solve3 = |m: [[f64; 3]; 3], rhs: [f64; 3]| -> Option<[f64; 3]> {
        let det = |a: [[f64; 3]; 3]| -> f64 {
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        };
        let d = det(m);
        if d.abs() < 1e-12 || !d.is_finite() {
            return None;
        }
        let mut out = [0.0f64; 3];
        for k in 0..3 {
            let mut mk = m;
            for r in 0..3 {
                mk[r][k] = rhs[r];
            }
            out[k] = det(mk) / d;
        }
        if out.iter().all(|v| v.is_finite()) {
            Some(out)
        } else {
            None
        }
    };

    let (mut base, mut ge, mut gn) = match solve3(m, rhs) {
        Some(sol) => (sol[0] as f32, sol[1] as f32, sol[2] as f32),
        None => (mean, 0.0, 0.0),
    };

    // 限制梯度：每弧度最多允许「边界高差 / 角半径」的 60%，避免外推成断崖。
    let span = (h_max - h_min).max(1.0);
    let gmax = 0.6 * span / radius;
    let glen = (ge * ge + gn * gn).sqrt();
    if !glen.is_finite() {
        ge = 0.0;
        gn = 0.0;
    } else if glen > gmax && glen > 0.0 {
        ge *= gmax / glen;
        gn *= gmax / glen;
    }
    if !base.is_finite() {
        base = mean;
    }
    // 取值限制在边界高度范围外扩一个起伏强度左右，防止远处被外推到天上/地心。
    let relief = params.relief_m.abs().max(1.0);
    let margin = 0.35 * relief + 0.2 * span;
    let lo = (h_min - margin).max(-10_900.0);
    let hi = (h_max + margin).min(8_900.0);
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (h_min.min(h_max), h_max.max(h_min)) };

    TrendPlane {
        e,
        n,
        base,
        grad_e: ge,
        grad_n: gn,
        lo,
        hi,
    }
}

/// 与 `edit::apply` 同款的 smoothstep（0..1 归一化）。
#[inline]
fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 融合权重：`smoothstep(0, blend, d)`，选区外/边界处为 0 且一阶导数为 0。
#[inline]
pub fn blend_weight(edge_distance_rad: f32, blend_rad: f32) -> f32 {
    if edge_distance_rad <= 0.0 || blend_rad <= 0.0 {
        return 0.0;
    }
    smoothstep01(0.0, blend_rad, edge_distance_rad)
}

/// 某个方向上的局部形状，范围约 `[-1, 1]`。
///
/// 频率、域扭曲与多尺度组合都随 `angular_radius` 归一化，所以同一个
/// 种子在任何大小的选区里都会生成尺度相称的地貌；噪声自变量是球面
/// 方向 `dir` 直接乘频率，天然没有接缝。
fn shape_at(
    seed: u32,
    dir: Vec3,
    center: Vec3,
    angular_radius: f32,
    preset: RegionPreset,
    ridge: f32,
) -> f32 {
    let radius = angular_radius.max(1e-3);
    // 约 4 个主地貌单元横跨选区：大尺度有轮廓，八度叠加又有细节。
    let freq = (4.0 / radius).clamp(3.0, 900.0);
    let dir = dir.normalize_or_zero();
    if dir == Vec3::ZERO {
        return 0.0;
    }
    let p = dir * freq;

    let n_big = Perlin3::new(seed ^ 0x9E37_79B9);
    let n_warp = Perlin3::new(seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B);
    let n_ridge = Perlin3::new(seed.wrapping_add(0x7F4A_7C15) ^ 0xC2B2_AE35);

    let pw = domain_warp(&n_warp, p * 0.6, 1.0, 0.38);
    let f = fbm(
        &n_big,
        pw,
        Fbm {
            octaves: 6,
            lacunarity: 2.03,
            gain: 0.5,
        },
    );
    let rid = ridged(
        &n_ridge,
        pw * 1.15,
        Fbm {
            octaves: 5,
            lacunarity: 2.1,
            gain: 0.52,
        },
        2.0,
    );

    let fine = fbm(
        &n_big,
        p * 3.3 + Vec3::new(11.3, 5.7, 2.9),
        Fbm {
            octaves: 4,
            lacunarity: 2.15,
            gain: 0.55,
        },
    );
    let fine = (fine * 1.7).clamp(-1.0, 1.0);

    // 归一化：fBm 典型幅度约 ±0.5，ridged 值域 [0,1]、均值约 0.4。
    let f = (f * 1.9).clamp(-1.0, 1.0);
    let r = ((rid - 0.36) * 2.2).clamp(-1.0, 1.0);
    let k = ridge.clamp(0.0, 1.0);
    // 高频细节：让山体表面有细碎的沟脊，不至于像一团光滑的鼓包。
    let mixed = f * (1.0 - 0.55 * k) + r * (0.25 + 0.75 * k) + fine * (0.08 + 0.10 * k);

    match preset {
        RegionPreset::Hills => (mixed * 0.85).clamp(-1.0, 1.0),
        RegionPreset::Mountains => {
            // 山脊为主、fBm 为细节；对过深的负值做软压缩，避免山地里出现大片深坑。
            let mut v = mixed * 1.05 + r * 0.22;
            if v < -0.25 {
                v = -0.25 + (v + 0.25) * 0.5;
            }
            v.clamp(-1.0, 1.0)
        }
        RegionPreset::Archipelago => {
            // 大片低地（负值）中只把较大的正值抬成岛屿。
            let high = smoothstep01(-0.08, 0.50, f * 0.85 + r * 0.25);
            ((high - 0.55) * 1.55 + r * 0.12 * high).clamp(-1.0, 1.0)
        }
        RegionPreset::Plateau => {
            // 顶部被 smoothstep 压平，只剩少量细节与边缘过渡。
            let flat = smoothstep01(-0.30, 0.35, f * 0.8 + 0.18);
            ((flat - 0.45) * 1.25 + r * 0.20).clamp(-1.0, 1.0)
        }
        RegionPreset::Basin => {
            // 中心碗状下凹，叠加普通起伏。
            let ang = dir.dot(center).clamp(-1.0, 1.0).acos() / radius;
            let bowl = 1.0 - smoothstep01(0.15, 0.95, ang);
            (mixed * 0.55 - bowl * 0.8).clamp(-1.0, 1.0)
        }
    }
}

/// 选区在某个面上的候选像素包围盒（`[x0, x1) × [y0, y1)`）。
///
/// 以选区外接球冠为超集：环上取点 + 选区中心 + 面四角（在球冠内时），
/// 投影到面坐标后取包围盒并外扩 `pad` 个 texel，保证不漏掉任何选区内像素。
fn face_bbox(face: Face, mask: &RegionMask, res: u32, pad: i32) -> Option<(u32, u32, u32, u32)> {
    let center = mask.center();
    let cap = mask.angular_radius();
    let (e, n) = tangent_basis(center);
    let mut smin = f32::INFINITY;
    let mut smax = f32::NEG_INFINITY;
    let mut tmin = f32::INFINITY;
    let mut tmax = f32::NEG_INFINITY;
    let mut any = false;
    let add = |d: Vec3, smin: &mut f32, smax: &mut f32, tmin: &mut f32, tmax: &mut f32, any: &mut bool| {
        if d.dot(face.normal()) <= 1e-4 {
            return;
        }
        let (s, t) = face_st_on(face, d);
        if s.is_finite() && t.is_finite() {
            *smin = smin.min(s);
            *smax = smax.max(s);
            *tmin = tmin.min(t);
            *tmax = tmax.max(t);
            *any = true;
        }
    };
    add(center, &mut smin, &mut smax, &mut tmin, &mut tmax, &mut any);
    const RING: usize = 48;
    for i in 0..RING {
        let a = i as f32 / RING as f32 * TAU;
        let d = (center * cap.cos() + (e * a.cos() + n * a.sin()) * cap.sin()).normalize_or_zero();
        if d != Vec3::ZERO {
            add(d, &mut smin, &mut smax, &mut tmin, &mut tmax, &mut any);
        }
        let d_half = (center * (cap * 0.5).cos()
            + (e * a.cos() + n * a.sin()) * (cap * 0.5).sin())
        .normalize_or_zero();
        if d_half != Vec3::ZERO {
            add(d_half, &mut smin, &mut smax, &mut tmin, &mut tmax, &mut any);
        }
    }
    // 面四角：若落在球冠内，把包围盒顶到面边缘（球冠盖住整个面的情形）。
    for &(s, t) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let d = dir_from_face_st(face, s, t);
        if d.dot(center).clamp(-1.0, 1.0).acos() <= cap + 0.02 {
            smin = smin.min(s);
            smax = smax.max(s);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            any = true;
        }
    }
    if !any {
        return None;
    }
    let r = res as f32;
    let x0 = ((smin.clamp(-1.0, 1.0) * 0.5 + 0.5) * r).floor() as i32 - pad;
    let x1 = ((smax.clamp(-1.0, 1.0) * 0.5 + 0.5) * r).ceil() as i32 + pad + 1;
    let y0 = ((tmin.clamp(-1.0, 1.0) * 0.5 + 0.5) * r).floor() as i32 - pad;
    let y1 = ((tmax.clamp(-1.0, 1.0) * 0.5 + 0.5) * r).ceil() as i32 + pad + 1;
    let x0 = x0.clamp(0, res as i32) as u32;
    let y0 = y0.clamp(0, res as i32) as u32;
    let x1 = x1.clamp(0, res as i32) as u32;
    let y1 = y1.clamp(0, res as i32) as u32;
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0, y0, x1, y1))
    }
}

/// 核心生成函数：只读 `field`，返回每面脏矩形与新量化值。
pub fn generate_region(
    field: &HeightField,
    mask: &RegionMask,
    params: &RegionParams,
    _planet_radius_m: f32,
) -> RegionOutput {
    let res = field.res();
    if res == 0 || mask.angular_radius() <= 0.0 || !mask.angular_radius().is_finite() {
        return RegionOutput::default();
    }
    let trend = fit_trend_plane(field, mask, params);
    let center = mask.center();
    let radius = mask.angular_radius();
    let blend = blend_width_rad(mask, params);
    let relief = params.relief_m.clamp(0.0, 20_000.0);
    let offset = params.offset_m.clamp(-20_000.0, 20_000.0);
    let range = field.range();

    let per_face: Vec<(DirtyRect, Vec<u16>, u64)> = Face::ALL
        .par_iter()
        .map(|&face| {
            let Some((x0, y0, x1, y1)) = face_bbox(face, mask, res, 2) else {
                return (DirtyRect::EMPTY, Vec::new(), 0);
            };
            let fh = field.face(face);
            let cw = (x1 - x0) as usize;
            let ch = (y1 - y0) as usize;
            let mut buf = vec![0u16; cw * ch];
            let mut cx0 = u32::MAX;
            let mut cy0 = u32::MAX;
            let mut cx1 = 0u32;
            let mut cy1 = 0u32;
            let mut changed = 0u64;

            for y in y0..y1 {
                for x in x0..x1 {
                    let old_q = fh.get(x as i32, y as i32);
                    let idx = (y - y0) as usize * cw + (x - x0) as usize;
                    let dir = dir_from_texel(face, x as i32, y as i32, res);
                    if !mask.contains(dir) {
                        buf[idx] = old_q;
                        continue;
                    }
                    let d = mask.edge_distance(dir).max(0.0);
                    if d >= blend {
                        // 核心区：完全使用新地形（权重恰为 1）。
                        let g = (trend.eval(dir)
                            + offset
                            + relief * shape_at(params.seed, dir, center, radius, params.preset, params.ridge))
                            .clamp(range.min_m, range.max_m);
                        let q = range.to_u16(g);
                        buf[idx] = q;
                        if q != old_q {
                            changed += 1;
                            cx0 = cx0.min(x);
                            cy0 = cy0.min(y);
                            cx1 = cx1.max(x + 1);
                            cy1 = cy1.max(y + 1);
                        }
                    } else {
                        // 融合带：w = smoothstep(0, blend, d)，边界处 w=0 且导数为 0。
                        let w = blend_weight(d, blend);
                        if w <= 0.0 {
                            buf[idx] = old_q;
                            continue;
                        }
                        let h0 = range.to_meters(old_q);
                        let g = (trend.eval(dir)
                            + offset
                            + relief * shape_at(params.seed, dir, center, radius, params.preset, params.ridge))
                            .clamp(range.min_m, range.max_m);
                        let h = h0 + w * (g - h0);
                        let q = range.to_u16(h);
                        buf[idx] = q;
                        if q != old_q {
                            changed += 1;
                            cx0 = cx0.min(x);
                            cy0 = cy0.min(y);
                            cx1 = cx1.max(x + 1);
                            cy1 = cy1.max(y + 1);
                        }
                    }
                }
            }

            if changed == 0 || cx1 <= cx0 || cy1 <= cy0 {
                return (DirtyRect::EMPTY, Vec::new(), 0);
            }
            let rect = DirtyRect {
                x0: cx0,
                y0: cy0,
                x1: cx1,
                y1: cy1,
            };
            // 裁剪到 changed 包围盒，减少上传与撤销快照的数据量。
            let rw = rect.width() as usize;
            let rh = rect.height() as usize;
            let mut data = Vec::with_capacity(rw * rh);
            for y in rect.y0..rect.y1 {
                let row = (y - y0) as usize * cw;
                let start = row + (rect.x0 - x0) as usize;
                data.extend_from_slice(&buf[start..start + rw]);
            }
            (rect, data, changed)
        })
        .collect();

    let mut out = RegionOutput::default();
    for (i, (rect, data, changed)) in per_face.into_iter().enumerate() {
        out.rects[i] = rect;
        out.data[i] = data;
        out.changed_texels += changed;
    }
    out
}

/// 从 `RiverNetwork` 里移除所有落在选区内的节点以及与之相连的河段，
/// 并重建剩余节点的下标。选区外的河段位置不变。
pub fn filter_rivers_outside(
    node_dirs: &mut Vec<Vec3>,
    edges: &mut Vec<[u32; 2]>,
    width_m: &mut Vec<f32>,
    flow_acc: &mut Vec<f32>,
    discharge_m3s: &mut Vec<f32>,
    incision_m: &mut Vec<f32>,
    deposition_m: &mut Vec<f32>,
    mask: &RegionMask,
) -> usize {
    let old_n = node_dirs.len();
    let mut remap: Vec<Option<u32>> = Vec::with_capacity(old_n);
    let mut new_dirs = Vec::with_capacity(old_n);
    let mut new_width = Vec::with_capacity(old_n);
    let mut new_acc = Vec::with_capacity(old_n);
    let mut new_q = Vec::with_capacity(old_n);
    let mut new_inc = Vec::with_capacity(old_n);
    let mut new_dep = Vec::with_capacity(old_n);
    for i in 0..old_n {
        if mask.contains(node_dirs[i]) {
            remap.push(None);
        } else {
            let ni = new_dirs.len() as u32;
            remap.push(Some(ni));
            new_dirs.push(node_dirs[i]);
            new_width.push(width_m.get(i).copied().unwrap_or(0.0));
            new_acc.push(flow_acc.get(i).copied().unwrap_or(0.0));
            new_q.push(discharge_m3s.get(i).copied().unwrap_or(0.0));
            new_inc.push(incision_m.get(i).copied().unwrap_or(0.0));
            new_dep.push(deposition_m.get(i).copied().unwrap_or(0.0));
        }
    }
    let old_edges = edges.len();
    let mut new_edges = Vec::with_capacity(old_edges);
    for &[a, b] in edges.iter() {
        if let (Some(na), Some(nb)) = (
            remap.get(a as usize).copied().flatten(),
            remap.get(b as usize).copied().flatten(),
        ) {
            new_edges.push([na, nb]);
        }
    }
    *node_dirs = new_dirs;
    *width_m = new_width;
    *flow_acc = new_acc;
    *discharge_m3s = new_q;
    *incision_m = new_inc;
    *deposition_m = new_dep;
    *edges = new_edges;
    old_edges.saturating_sub(edges.len())
}

// ---------------------------------------------------------------------------
// 兼容别名：某些调用点可能直接持有 RiverNetwork；把过滤逻辑也挂到它上面。
// ---------------------------------------------------------------------------
impl crate::gen::hydrology::RiverNetwork {
    /// 移除选区内节点与相连河段并重建下标，返回删除的河段数。
    pub fn remove_inside(&mut self, mask: &RegionMask) -> usize {
        filter_rivers_outside(
            &mut self.node_dirs,
            &mut self.edges,
            &mut self.width_m,
            &mut self.flow_acc,
            &mut self.discharge_m3s,
            &mut self.incision_m,
            &mut self.deposition_m,
            mask,
        )
    }
}
