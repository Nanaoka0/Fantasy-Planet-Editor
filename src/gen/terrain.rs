//! 地形高度生成：大陆 + 板块造山带 + 盆地合成。
//!
//! 直接按球面方向采样 3D 噪声与板块场，因此六张面之间天然连续，
//! 不需要接缝处理。这里只生成**基础高度**；侵蚀、水文、气候在
//! `gen::pipeline` 里依次往后接。
//!
//! 公式与 `assets/shaders/terrain_gen.wgsl` 逐函数对应（GPU 基础地形路径），
//! 改动任何一项都必须两边同步。

use std::f32::consts::{PI, TAU};

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::tectonics::TectonicField;
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{domain_warp, fbm, hash01, hash3, ridged, Fbm, Perlin3};

/// 默认陆地比例（大尺度分类阈值按这个分位数标定）。
pub const DEFAULT_LAND_FRACTION: f32 = 0.42;
/// 默认山脉强度。
pub const DEFAULT_MOUNTAIN_AMOUNT: f32 = 0.85;
/// 默认大陆尺度（越大越破碎）。
pub const DEFAULT_CONTINENT_SCALE: f32 = 1.5;
/// 大陆形星球的默认大陆块数。
pub const DEFAULT_CONTINENT_COUNT: u32 = 5;
pub const MIN_CONTINENT_COUNT: u32 = 1;
pub const MAX_CONTINENT_COUNT: u32 = 8;

const GOLDEN_ANGLE: f32 = 2.399_963_2; // π · (3 − √5)

/// 星球形态（大陆分布方式）。只改变大陆掩膜，不改变山脉/侵蚀/水文。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanetKind {
    /// 大陆形：N 块（1–8）彼此分开的大陆。
    Continents,
    /// 群岛形：高频噪声 + 岛弧脊线，海面上散布大量岛屿。
    Archipelago,
    /// 盘古大陆：单一超级大陆，占据大部分陆地。
    Pangaea,
}

impl PlanetKind {
    pub const ALL: [PlanetKind; 3] = [
        PlanetKind::Continents,
        PlanetKind::Archipelago,
        PlanetKind::Pangaea,
    ];

    pub const fn to_u32(self) -> u32 {
        match self {
            PlanetKind::Continents => 0,
            PlanetKind::Archipelago => 1,
            PlanetKind::Pangaea => 2,
        }
    }

    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => PlanetKind::Archipelago,
            2 => PlanetKind::Pangaea,
            _ => PlanetKind::Continents,
        }
    }

    /// 界面文案键（由 ui 层去翻译，领域层不依赖 i18n）。
    pub const fn label_key(self) -> &'static str {
        match self {
            PlanetKind::Continents => "planet.kind.continents",
            PlanetKind::Archipelago => "planet.kind.archipelago",
            PlanetKind::Pangaea => "planet.kind.pangaea",
        }
    }
}

/// 高度生成参数。
#[derive(Clone, Copy, Debug)]
pub struct TerrainParams {
    pub seed: u32,
    /// 海平面偏移（米）：高度会减去它，使世界坐标 0 相对海平面。
    pub sea_level: f32,
    /// 目标陆地比例（0..1）。分类阈值按分位数标定，所以改它确实是「海陆比」。
    pub land_fraction: f32,
    /// 大陆尺度，越大越破碎。
    pub continent_scale: f32,
    /// 山脉强度，0~1。
    pub mountain_amount: f32,
    /// 星球半径（米）。侵蚀坡长、河流宽度等物理量按它换算，不写死地球常数。
    pub radius_m: f32,
    /// 星球形态：大陆形 / 群岛形 / 盘古大陆。
    pub planet_kind: PlanetKind,
    /// 大陆形星球的大陆块数（1–8）；其他形态忽略。
    pub continent_count: u32,
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            seed: 2026,
            sea_level: 0.0,
            land_fraction: DEFAULT_LAND_FRACTION,
            continent_scale: DEFAULT_CONTINENT_SCALE,
            mountain_amount: DEFAULT_MOUNTAIN_AMOUNT,
            radius_m: crate::DEFAULT_PLANET_RADIUS_M,
            planet_kind: PlanetKind::Continents,
            continent_count: DEFAULT_CONTINENT_COUNT,
        }
    }
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 按目标陆地比例标定大陆阈值：在 4096 个均匀方向上取分位数。
///
/// 标定只跑一次，结果作为 `land_threshold` 传给 CPU 合成与 GPU 着色器。
pub fn calibrate_land_threshold(params: &TerrainParams) -> f32 {
    let land = params.land_fraction.clamp(0.0, 1.0);
    if land <= 0.0 {
        return 2.0;
    }
    if land >= 1.0 {
        return -2.0;
    }
    const N: usize = 4096;
    let noise = Perlin3::new(params.seed);
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    let mut vals = [0.0f32; N];
    for (i, v) in vals.iter_mut().enumerate() {
        let y = 1.0 - (i as f32 + 0.5) / N as f32 * 2.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32;
        let dir = Vec3::new(r * theta.cos(), y, r * theta.sin());
        *v = continent_field(&noise, dir, params);
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((1.0 - land) * (N - 1) as f32).round() as usize;
    vals[idx.min(N - 1)]
}

/// 第 `i` 块大陆（共 `n` 块）的球心方向：抖动 Fibonacci 球 + 按种子整体旋转。
/// 与 `terrain_gen.wgsl` 的 `continent_center` 逐项对应。
fn continent_center(i: u32, n: u32, seed: u32) -> Vec3 {
    let nf = n.max(1) as f32;
    let z = 1.0 - 2.0 * (i as f32 + 0.5) / nf;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let jitter = (hash01(hash3(i as i32, 22, 0, seed)) - 0.5) * 0.8;
    let phi = GOLDEN_ANGLE * i as f32 + jitter;
    let p = Vec3::new(r * phi.cos(), z, r * phi.sin());

    let yaw = hash01(hash3(77, 1, 0, seed)) * TAU;
    let tilt = (hash01(hash3(77, 2, 0, seed)) - 0.5) * PI;
    let (sy, cy) = yaw.sin_cos();
    let p1 = Vec3::new(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    let (st, ct) = tilt.sin_cos();
    Vec3::new(p1.x, p1.y * ct - p1.z * st, p1.y * st + p1.z * ct)
}

/// 单块大陆的形状掩膜（0..1）：在 `c` 的切平面上用椭圆坐标计算，
/// 长/短轴比、长轴方向与沿长轴偏移的次级叶都由种子决定，
/// 因此大陆是拉长 / 梨形 / 不规则轮廓，而不是正圆。
/// `shape_dir` 是加入小尺度扭曲后的采样方向。
/// 与 `terrain_gen.wgsl` 的 `continent_mask` 逐项对应。
fn continent_mask(shape_dir: Vec3, i: u32, n: u32, seed: u32) -> f32 {
    let c = continent_center(i, n, seed);
    let w = shape_dir.dot(c);
    if w <= 0.0 {
        return 0.0;
    }
    let helper = if c.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = c.cross(helper).normalize();
    let t2 = c.cross(t1);
    let theta = hash01(hash3(i as i32, 24, 0, seed)) * TAU;
    let (st, ct) = theta.sin_cos();
    let e1 = t1 * ct + t2 * st;
    let e2 = t2 * ct - t1 * st;
    let u = shape_dir.dot(e1);
    let v = shape_dir.dot(e2);

    let r_base = 0.42 * (4.0 * PI / n.max(1) as f32).sqrt();
    let vary = 0.80 + 0.40 * hash01(hash3(i as i32, 23, 0, seed));
    let elong = 1.25 + 0.55 * hash01(hash3(i as i32, 25, 0, seed));
    let rx = (r_base * vary * elong).min(1.20);
    let ry = (r_base * vary * (0.90 - 0.18 * hash01(hash3(i as i32, 26, 0, seed)))).min(1.05);

    let m = (-((u / rx) * (u / rx) + (v / ry) * (v / ry))).exp();

    // 沿长轴偏移的次级叶 → 梨形 / 哑铃形。
    let sign = if hash01(hash3(i as i32, 27, 0, seed)) < 0.5 {
        -1.0
    } else {
        1.0
    };
    let off = sign * rx * (0.55 + 0.20 * hash01(hash3(i as i32, 28, 0, seed)));
    let u2 = u - off;
    let rx2 = rx * (0.50 + 0.15 * hash01(hash3(i as i32, 29, 0, seed)));
    let ry2 = ry * (0.85 + 0.20 * hash01(hash3(i as i32, 30, 0, seed)));
    let m2 = (-((u2 / rx2) * (u2 / rx2) + (v / ry2) * (v / ry2))).exp();
    // 靠近背面（w→0）平滑淡出，避免在切平面边界被硬切成直线海岸。
    m.max(m2) * smoothstep(0.0, 0.35, w)
}

/// 用已经算好的域扭曲坐标求「大陆场」（未减阈值）：越大越像陆地内部。
///
/// - 大陆形：N 个拉长的不规则大陆掩膜取最大值 + 噪声扰动海岸线；
/// - 盘古大陆：单个更大的不规则超级大陆掩膜 + 更强的低频噪声扰动；
/// - 群岛形：高频 fBm 与脊状噪声叠加，阈值切出海面上大量岛屿与岛弧。
fn continent_field_warped(
    noise: &Perlin3,
    warped: Vec3,
    dir: Vec3,
    params: &TerrainParams,
) -> f32 {
    let s = params.continent_scale;
    match params.planet_kind {
        PlanetKind::Archipelago => {
            let base = fbm(
                noise,
                warped * (2.6 * s),
                Fbm {
                    octaves: 5,
                    lacunarity: 2.0,
                    gain: 0.52,
                },
            );
            let ridge = ridged(
                noise,
                warped * (1.7 * s) + Vec3::new(4.3, 8.1, 2.7),
                Fbm {
                    octaves: 4,
                    lacunarity: 2.0,
                    gain: 0.5,
                },
                2.0,
            );
            base * 0.68 + (ridge - 0.45) * 0.62
        }
        PlanetKind::Continents | PlanetKind::Pangaea => {
            let pangaea = params.planet_kind == PlanetKind::Pangaea;
            let n = if pangaea {
                1
            } else {
                params
                    .continent_count
                    .clamp(MIN_CONTINENT_COUNT, MAX_CONTINENT_COUNT)
            };
            let freq = if pangaea { 0.85 * s } else { s };
            let amp = if pangaea { 0.42 } else { 0.26 };
            let base = fbm(
                noise,
                warped * freq,
                Fbm {
                    octaves: 6,
                    lacunarity: 2.0,
                    gain: 0.5,
                },
            );
            // 掩膜本身也吃一部分域扭曲：海岸线不再是光滑圆锥 / 椭圆。
            let shape_dir = (dir + (warped - dir) * 0.35).normalize_or_zero();
            let mut mask = 0.0f32;
            for i in 0..n {
                let m = continent_mask(shape_dir, i, n, params.seed);
                if m > mask {
                    mask = m;
                }
            }
            mask + amp * base
        }
    }
}

/// 单点大陆场（未减阈值），供阈值标定与测试使用。
pub fn continent_field(noise: &Perlin3, dir: Vec3, params: &TerrainParams) -> f32 {
    let warped = domain_warp(noise, dir, 1.7 * params.continent_scale, 0.45);
    continent_field_warped(noise, warped, dir, params)
}

/// 单点基础高度（米，世界坐标：海平面 0，已含 `-sea_level`）。
pub fn height_at(
    noise: &Perlin3,
    tectonics: &TectonicField,
    threshold: f32,
    dir: Vec3,
    params: &TerrainParams,
) -> f32 {
    let s = params.continent_scale;
    let warped = domain_warp(noise, dir, 1.7 * s, 0.45);
    let continent = continent_field_warped(noise, warped, dir, params);
    let cc = continent - threshold;

    let plate = tectonics.sample(dir);

    // 造山带宽度调制：让边界带断续、弯曲成弧，而不是等宽的一条带。
    let belt_noise = fbm(
        noise,
        warped * (4.2 * s) + Vec3::new(3.1, 7.7, 1.9),
        Fbm {
            octaves: 3,
            lacunarity: 2.0,
            gain: 0.5,
        },
    );
    let belt_var = (0.70 + 0.50 * belt_noise).clamp(0.20, 1.30);
    let orogeny = (plate.orogeny * belt_var).clamp(0.0, 1.0);
    let rift = plate.rift;

    // 山脉细节：大尺度脊线 + 中尺度破碎山脊
    let ridge = ridged(
        noise,
        warped * (3.3 * s) + Vec3::new(11.3, 5.0, 2.0),
        Fbm {
            octaves: 5,
            lacunarity: 2.1,
            gain: 0.5,
        },
        2.2,
    );
    let ridge2 = ridged(
        noise,
        warped * (7.6 * s) + Vec3::new(5.1, 2.3, 9.4),
        Fbm {
            octaves: 4,
            lacunarity: 2.1,
            gain: 0.55,
        },
        2.0,
    );

    // 细节起伏
    let detail = fbm(
        noise,
        dir * 22.0,
        Fbm {
            octaves: 4,
            lacunarity: 2.0,
            gain: 0.55,
        },
    );

    // 大陆内部盆地（克拉通凹陷）
    let basin_noise = fbm(
        noise,
        warped * (1.15 * s) + Vec3::new(41.0, 13.0, 7.0),
        Fbm {
            octaves: 4,
            lacunarity: 2.0,
            gain: 0.55,
        },
    );
    let basin = smoothstep(0.05, 0.55, basin_noise);

    let a = cc.abs();
    let detail_amp = 50.0 + 170.0 * smoothstep(0.0, 0.08, a);
    let mut h = detail * detail_amp;

    if cc < 0.0 {
        // 海洋：越远离海岸越深；张裂边界抬成洋中脊，汇聚边界压出海沟。
        let offshore = smoothstep(0.0, 0.18, -cc);
        h -= (-cc) * 7200.0;
        h += rift * 1200.0 * offshore;
        h -= plate.orogeny * 900.0 * offshore;
        h = h.min(0.0);
    } else {
        // 陆地：海岸平原 + 板块汇聚带山脉 + 板块内盆地 / 张裂谷地。
        let inland = smoothstep(0.0, 0.08, cc);
        h += cc * 1500.0;
        h += orogeny
            * params.mountain_amount
            * 10_500.0
            * (0.28 + 0.72 * ridge)
            * (0.42 + 0.58 * ridge2)
            * (0.35 + 0.65 * inland);
        h += orogeny * 800.0 * inland;
        h -= basin * 780.0 * smoothstep(0.0, 0.22, cc) * (1.0 - 0.8 * orogeny);
        h -= rift * 650.0 * smoothstep(0.0, 0.18, cc);
    }

    h.clamp(-11_000.0, 9_000.0) - params.sea_level
}

/// 生成六个面的基础高度图（米）。
pub fn generate_faces(res: u32, params: &TerrainParams) -> Vec<Vec<f32>> {
    let noise = Perlin3::new(params.seed);
    let tectonics = TectonicField::new(params.seed);
    let threshold = calibrate_land_threshold(params);
    Face::ALL
        .par_iter()
        .map(|&face| generate_face_with(res, face, &noise, &tectonics, threshold, params))
        .collect()
}

/// 生成单个面（按目标随机种子内部标定阈值）。
pub fn generate_face(res: u32, face: Face, params: &TerrainParams) -> Vec<f32> {
    let noise = Perlin3::new(params.seed);
    let tectonics = TectonicField::new(params.seed);
    let threshold = calibrate_land_threshold(params);
    generate_face_with(res, face, &noise, &tectonics, threshold, params)
}

/// 用已准备好的噪声/板块/阈值生成单个面（供批量生成复用）。
pub fn generate_face_with(
    res: u32,
    face: Face,
    noise: &Perlin3,
    tectonics: &TectonicField,
    threshold: f32,
    params: &TerrainParams,
) -> Vec<f32> {
    let mut out = vec![0.0f32; (res as usize) * (res as usize)];
    out.par_chunks_mut(res as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..res {
                let dir = dir_from_texel(face, x as i32, y as i32, res);
                row[x as usize] = height_at(noise, tectonics, threshold, dir, params);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn land_ratio(faces: &[Vec<f32>]) -> f32 {
        let total: usize = faces.iter().map(|f| f.len()).sum();
        let land = faces.iter().flatten().filter(|&&h| h > 0.0).count();
        land as f32 / total as f32
    }

    #[test]
    fn heights_are_in_range() {
        let p = TerrainParams::default();
        let faces = generate_faces(32, &p);
        for f in &faces {
            for &h in f {
                assert!((-11_000.0..=9_000.0).contains(&h), "height out of range: {h}");
            }
        }
    }

    #[test]
    fn generation_is_deterministic() {
        let p = TerrainParams::default();
        let a = generate_face(16, Face::Pz, &p);
        let b = generate_face(16, Face::Pz, &p);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seeds_differ() {
        let a = TerrainParams {
            seed: 1,
            ..Default::default()
        };
        let b = TerrainParams {
            seed: 2,
            ..Default::default()
        };
        let fa = generate_face(16, Face::Pz, &a);
        let fb = generate_face(16, Face::Pz, &b);
        let diff = fa
            .iter()
            .zip(&fb)
            .filter(|(x, y)| (*x - *y).abs() > 1.0)
            .count();
        assert!(diff > fa.len() / 2, "seeds too similar");
    }

    #[test]
    fn has_both_land_and_ocean() {
        let p = TerrainParams::default();
        let faces = generate_faces(48, &p);
        let ratio = land_ratio(&faces);
        assert!(
            (0.15..0.75).contains(&ratio),
            "陆地比例不合理: {ratio}"
        );
    }

    #[test]
    fn land_fraction_parameter_moves_the_coastline() {
        // 大样本下陆地比例应跟随参数（低分辨率只做宽松范围断言）。
        let land = TerrainParams {
            land_fraction: 0.62,
            ..Default::default()
        };
        let sea = TerrainParams {
            land_fraction: 0.22,
            ..Default::default()
        };
        let r_land = land_ratio(&generate_faces(64, &land));
        let r_sea = land_ratio(&generate_faces(64, &sea));
        assert!(
            r_land > r_sea + 0.22,
            "陆地比例参数没生效: land={r_land}, sea={r_sea}"
        );
        assert!((0.42..0.82).contains(&r_land), "land 比例偏差过大: {r_land}");
        assert!((0.08..0.45).contains(&r_sea), "sea 比例偏差过大: {r_sea}");
    }

    /// 六个面的高度分布必须彼此接近：任何一面明显不同都说明该面 UV 映射
    /// 或纹理上传出了问题（M1 曾经见过 +X 面整体发暗）。
    #[test]
    fn all_faces_have_similar_height_distribution() {
        let p = TerrainParams::default();
        let faces = generate_faces(64, &p);
        let mut stats = Vec::new();
        for (i, f) in faces.iter().enumerate() {
            let min = f.iter().cloned().fold(f32::MAX, f32::min);
            let max = f.iter().cloned().fold(f32::MIN, f32::max);
            let mean = f.iter().sum::<f32>() / f.len() as f32;
            let nan = f.iter().filter(|v| !v.is_finite()).count();
            println!("face {i}: min={min:.1} max={max:.1} mean={mean:.1} nan={nan}");
            assert_eq!(nan, 0, "face {i} 含非法高度");
            stats.push(mean);
        }
        let mean_all = stats.iter().sum::<f32>() / stats.len() as f32;
        let spread = stats.iter().map(|m| (m - mean_all).abs()).fold(0.0, f32::max);
        assert!(spread < 1200.0, "各面平均高度差异过大: {stats:?}");
    }

    #[test]
    fn seam_between_faces_is_continuous() {
        // 同一球面方向换一种方式算出来的高度必须一致。
        let p = TerrainParams::default();
        let noise = Perlin3::new(p.seed);
        let tectonics = TectonicField::new(p.seed);
        let threshold = calibrate_land_threshold(&p);
        let res = 64;
        let mut max_jump = 0.0f32;
        for i in 0..res {
            let dir_a = dir_from_texel(Face::Px, res as i32 - 1, i as i32, res);
            let (face_b, s, t) = crate::planet::cube::face_st_from_dir(dir_a);
            let dir_b = crate::planet::cube::dir_from_face_st(face_b, s, t);
            let ha = height_at(&noise, &tectonics, threshold, dir_a, &p);
            let hb = height_at(&noise, &tectonics, threshold, dir_b, &p);
            max_jump = max_jump.max((ha - hb).abs());
        }
        assert!(max_jump < 1.0, "跨面高度不连续: {max_jump}");
    }

    #[test]
    fn mountain_belts_stand_above_plate_interiors() {
        // 统计板块汇聚边界上（orogeny 高）与板块内部的地表高度：
        // 样本足够多时，造山带平均应明显高于内部。
        let p = TerrainParams::default();
        let noise = Perlin3::new(p.seed);
        let tectonics = TectonicField::new(p.seed);
        let threshold = calibrate_land_threshold(&p);
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let mut belt_land = (0.0f64, 0.0f64); // (sum, count)
        let mut inner_land = (0.0f64, 0.0f64);
        for i in 0..12_000 {
            let y = 1.0 - (i as f32 + 0.5) / 12_000.0 * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            let dir = Vec3::new(r * theta.cos(), y, r * theta.sin());
            let plate = tectonics.sample(dir);
            let h = height_at(&noise, &tectonics, threshold, dir, &p).max(0.0);
            if plate.orogeny > 0.22 {
                belt_land.0 += h as f64;
                belt_land.1 += 1.0;
            } else if plate.boundary < 0.01 {
                inner_land.0 += h as f64;
                inner_land.1 += 1.0;
            }
        }
        let belt_mean = belt_land.0 / belt_land.1.max(1.0);
        let inner_mean = inner_land.0 / inner_land.1.max(1.0);
        println!("造山带平均 {belt_mean:.0} m，板块内部平均 {inner_mean:.0} m");
        assert!(belt_land.1 > 100.0 && inner_land.1 > 100.0, "样本不足");
        assert!(
            belt_mean > inner_mean + 350.0,
            "山脉没成带: belt={belt_mean:.0} m, interior={inner_mean:.0} m"
        );
    }

    #[test]
    fn mountain_amount_scales_relief() {
        let low = TerrainParams {
            mountain_amount: 0.0,
            ..Default::default()
        };
        let high = TerrainParams {
            mountain_amount: 1.0,
            ..Default::default()
        };
        let max_of = |p: &TerrainParams| {
            generate_faces(48, p)
                .iter()
                .flatten()
                .cloned()
                .fold(f32::MIN, f32::max)
        };
        let max_low = max_of(&low);
        let max_high = max_of(&high);
        println!("山脉强度 0 → 最高 {max_low:.0} m；1 → 最高 {max_high:.0} m");
        assert!(
            max_high > max_low + 1500.0,
            "山脉强度没放大高差: {max_low:.0} vs {max_high:.0}"
        );
    }

    fn kind_params(kind: PlanetKind, seed: u32) -> TerrainParams {
        TerrainParams {
            seed,
            planet_kind: kind,
            ..Default::default()
        }
    }

    /// 沿每一行统计海陆切换次数：海岸线越破碎值越高。
    fn coastline_crossings(faces: &[Vec<f32>], res: u32) -> usize {
        let r = res as usize;
        let mut n = 0;
        for face in faces {
            for y in 0..r {
                for x in 0..r - 1 {
                    let a = face[y * r + x] > 0.0;
                    let b = face[y * r + x + 1] > 0.0;
                    if a != b {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    #[test]
    fn all_planet_kinds_hit_land_fraction_and_differ() {
        let expected = DEFAULT_LAND_FRACTION;
        let mut maps = Vec::new();
        for kind in PlanetKind::ALL {
            let p = kind_params(kind, 2026);
            let faces = generate_faces(64, &p);
            let ratio = land_ratio(&faces);
            println!("{kind:?}: 陆地比例 {ratio:.3}");
            assert!(
                (ratio - expected).abs() < 0.09,
                "{kind:?} 陆地比例偏离目标 {expected}: {ratio}"
            );
            maps.push((kind, faces));
        }
        // 三种形态的陆地/海洋分布必须明显不同。
        for i in 0..maps.len() {
            for j in i + 1..maps.len() {
                let (ka, fa) = &maps[i];
                let (_, fb) = &maps[j];
                let diff = fa
                    .iter()
                    .flatten()
                    .zip(fb.iter().flatten())
                    .filter(|(a, b)| (**a > 0.0) != (**b > 0.0))
                    .count();
                let total: usize = fa.iter().map(Vec::len).sum();
                println!("{ka:?} vs {:?}: 海陆分类差异 {:.1}%", maps[j].0, diff as f32 / total as f32 * 100.0);
                assert!(
                    diff as f32 / total as f32 > 0.12,
                    "{ka:?} 与 {:?} 形态过于相似: {diff}/{total}",
                    maps[j].0
                );
            }
        }
    }

    #[test]
    fn continent_count_changes_the_map_and_all_centers_are_land() {
        let one = generate_faces(
            64,
            &TerrainParams {
                continent_count: 1,
                ..Default::default()
            },
        );
        let eight = generate_faces(
            64,
            &TerrainParams {
                continent_count: 8,
                ..Default::default()
            },
        );
        let diff = one
            .iter()
            .flatten()
            .zip(eight.iter().flatten())
            .filter(|(a, b)| (**a > 0.0) != (**b > 0.0))
            .count();
        let total: usize = one.iter().map(Vec::len).sum();
        println!("1 块 vs 8 块海陆差异 {:.1}%", diff as f32 / total as f32 * 100.0);
        assert!(diff as f32 / total as f32 > 0.08, "大陆块数没改变地图: {diff}/{total}");

        // 每块大陆的球心方向必须落在陆地上（高斯掩膜中心）。
        let noise = Perlin3::new(2026);
        for n in 1..=8u32 {
            let p = TerrainParams {
                continent_count: n,
                ..Default::default()
            };
            let threshold = calibrate_land_threshold(&p);
            for i in 0..n {
                let dir = continent_center(i, n, p.seed);
                let f = continent_field(&noise, dir, &p);
                assert!(
                    f > threshold + 0.15,
                    "n={n} i={i} 大陆中心不在陆地上: field={f} threshold={threshold}"
                );
                let h = height_at(
                    &noise,
                    &TectonicField::new(p.seed),
                    threshold,
                    dir,
                    &p,
                );
                assert!(h > 0.0, "n={n} i={i} 大陆中心高度应高于海平面: {h} m");
            }
        }
    }

    #[test]
    fn continents_are_not_circular() {
        // 从每块大陆的球心沿 72 个方位角向外走，测到海岸线的角半径：
        // 正圆（或轻微扰动的圆）各方向半径几乎相同；拉长/梨形/不规则大陆
        // 的半径离散度（标准差 / 均值）必须明显大于圆。
        let p = TerrainParams::default();
        let noise = Perlin3::new(p.seed);
        let threshold = calibrate_land_threshold(&p);
        let n = p
            .continent_count
            .clamp(MIN_CONTINENT_COUNT, MAX_CONTINENT_COUNT);
        for i in 0..n {
            let c = continent_center(i, n, p.seed);
            let helper = if c.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            let t1 = c.cross(helper).normalize();
            let t2 = c.cross(t1);
            let mut radii = Vec::new();
            for k in 0..72 {
                let phi = k as f32 / 72.0 * TAU;
                let tangent = t1 * phi.cos() + t2 * phi.sin();
                let mut boundary = 0.0f32;
                for step in 1..=320 {
                    let theta = step as f32 * 0.005;
                    let dir = (c * theta.cos() + tangent * theta.sin()).normalize();
                    if continent_field(&noise, dir, &p) <= threshold {
                        boundary = theta;
                        break;
                    }
                }
                if boundary > 0.0 {
                    radii.push(boundary);
                }
            }
            assert!(radii.len() > 40, "大陆 {i} 采样半径太少: {}", radii.len());
            let mean = radii.iter().sum::<f32>() / radii.len() as f32;
            let var = radii.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / radii.len() as f32;
            let cv = var.sqrt() / mean.max(1e-6);
            let min = radii.iter().cloned().fold(f32::MAX, f32::min);
            let max = radii.iter().cloned().fold(f32::MIN, f32::max);
            println!(
                "大陆 {i}: 平均半径 {mean:.3} rad，变异系数 {cv:.3}，max/min {:.2}",
                max / min
            );
            assert!(
                cv > 0.16,
                "大陆 {i} 轮廓太接近圆形: 变异系数 {cv:.3}（max/min {:.2}）",
                max / min
            );
        }
    }

    #[test]
    fn archipelago_is_more_fragmented_than_continents() {
        let cont = generate_faces(96, &kind_params(PlanetKind::Continents, 2026));
        let arch = generate_faces(96, &kind_params(PlanetKind::Archipelago, 2026));
        let c_cont = coastline_crossings(&cont, 96);
        let c_arch = coastline_crossings(&arch, 96);
        println!("海岸线切换：大陆形 {c_cont}，群岛形 {c_arch}");
        assert!(
            c_arch > c_cont * 2,
            "群岛形应比大陆形破碎得多: 大陆 {c_cont} vs 群岛 {c_arch}"
        );
    }

    #[test]
    fn sea_level_shifts_heights() {
        let p = TerrainParams {
            sea_level: 300.0,
            ..Default::default()
        };
        let faces = generate_faces(32, &p);
        let max = faces.iter().flatten().cloned().fold(f32::MIN, f32::max);
        assert!(max <= 9_000.0 - 300.0 + 1e-3, "海平面偏移未生效: {max}");
    }
}
