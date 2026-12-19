//! 气候与生物群系：纬度温度带 + 海拔递减 + 地形雨影 → 生物群系。
//!
//! 输入是六面高度图（米，世界坐标）与海面高度，输出每个 texel 的生物群系
//! 分类。温度与降水都按球面方向计算（3D 噪声 + 沿盛行风向上游取高度），
//! 因此跨面天然一致。
//!
//! 这一层只推导分类，不改高度；渲染/导出目前仍用 `planet::material` 的
//! 高度-纬度色带，后续可把群系色接入。

use glam::Vec3;
use rayon::prelude::*;

use crate::gen::field::sample_height;
use crate::gen::terrain::smoothstep;
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{fbm, Fbm, Perlin3};

/// 生物群系（`repr(u8)` 便于以后压成遮罩纹理）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Biome {
    Ocean = 0,
    IceCap,
    Tundra,
    Taiga,
    TemperateForest,
    Grassland,
    Desert,
    Savanna,
    TropicalRainforest,
}

impl Biome {
    pub const COUNT: usize = 9;
    pub const ALL: [Biome; Self::COUNT] = [
        Biome::Ocean,
        Biome::IceCap,
        Biome::Tundra,
        Biome::Taiga,
        Biome::TemperateForest,
        Biome::Grassland,
        Biome::Desert,
        Biome::Savanna,
        Biome::TropicalRainforest,
    ];

    /// 稳定的 ASCII 标识（日志/调试用；界面文案仍走 i18n）。
    pub fn label(self) -> &'static str {
        match self {
            Biome::Ocean => "ocean",
            Biome::IceCap => "ice_cap",
            Biome::Tundra => "tundra",
            Biome::Taiga => "taiga",
            Biome::TemperateForest => "temperate_forest",
            Biome::Grassland => "grassland",
            Biome::Desert => "desert",
            Biome::Savanna => "savanna",
            Biome::TropicalRainforest => "tropical_rainforest",
        }
    }
}

/// 全星球生物群系分类（长度 `6 × res²`，面序同 `Face::ALL`）。
#[derive(Clone, Debug)]
pub struct ClimateMap {
    pub biomes: Vec<Biome>,
    pub res: u32,
}

impl ClimateMap {
    pub fn counts(&self) -> [usize; Biome::COUNT] {
        let mut counts = [0usize; Biome::COUNT];
        for &b in &self.biomes {
            counts[b as usize] += 1;
        }
        counts
    }

    #[inline]
    pub fn at(&self, face: Face, x: u32, y: u32) -> Biome {
        let r = self.res as usize;
        self.biomes[face as usize * r * r + y as usize * r + x as usize]
    }
}

/// 海面处（海拔 0）的年平均气温（°C）：赤道 28°C，极地 −27°C。
pub fn sea_level_temperature_c(dir: Vec3) -> f32 {
    let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees().abs();
    let z = lat_deg / 90.0;
    28.0 - 55.0 * z * z
}

/// 某点气温：海面温度 − 6.5°C / km 海拔递减。
#[inline]
pub fn temperature_c(dir: Vec3, height_above_sea_m: f32) -> f32 {
    sea_level_temperature_c(dir) - 0.0065 * height_above_sea_m.max(0.0)
}

/// 某点年降水指数 `[0, 1]`（1 = 非常湿润）。
///
/// - 纬向雨带：赤道辐合带湿润、副热带（约 25–30°）干燥、中纬（约 50°）湿润；
/// - 4 层 3D 噪声扰动；
/// - 雨影：沿该纬度盛行风向上游取约 4° 处的高度，迎风上坡增湿、背风下坡变干。
pub fn precipitation_at(
    faces: &[Vec<f32>],
    res: u32,
    dir: Vec3,
    height_above_sea_m: f32,
    water_level_m: f32,
    noise: &Perlin3,
) -> f32 {
    if height_above_sea_m < 0.0 {
        return 0.0;
    }
    let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees().abs();

    let equator = (-(lat_deg / 12.0).powi(2)).exp() * 0.95;
    let mid_lat = (-((lat_deg - 52.0) / 17.0).powi(2)).exp() * 0.55;
    let wet = (0.22 + 0.78 * (equator + mid_lat).min(1.0)).clamp(0.0, 1.0);

    let n = fbm(
        noise,
        dir * 3.1 + Vec3::new(9.0, 1.0, 4.0),
        Fbm {
            octaves: 4,
            lacunarity: 2.0,
            gain: 0.5,
        },
    );
    let mut precip = wet * (0.86 + 0.26 * n);

    // 盛行风：热带（<28°）与极地（≥62°）为东风带（风从东往西吹），
    // 中纬（28–62°）为西风带（风从西往东吹）。
    let east = dir.cross(Vec3::Y).normalize_or_zero();
    if east.length_squared() > 0.25 {
        let from_east = lat_deg < 28.0 || lat_deg >= 62.0;
        let delta = 0.07f32; // ≈ 4°
        let upwind = if from_east {
            (dir + east * delta).normalize()
        } else {
            (dir - east * delta).normalize()
        };
        let up_h = sample_height(faces, res, upwind) - water_level_m;
        // 迎风上坡（当前比上游高）→ 抬升增雨；背风下坡（当前比上游低）→ 雨影变干。
        let oro = ((height_above_sea_m - up_h.max(0.0)) / 1600.0).clamp(-0.75, 0.9);
        precip *= 1.0 + 0.6 * oro;
    }

    precip.clamp(0.0, 1.0)
}

/// 由气温、降水指数与海拔判定群系。
pub fn biome_of(temperature_c: f32, precipitation: f32, height_above_sea_m: f32) -> Biome {
    if height_above_sea_m < 0.0 {
        return Biome::Ocean;
    }
    if temperature_c < -12.0 {
        Biome::IceCap
    } else if temperature_c < -2.0 {
        Biome::Tundra
    } else if temperature_c < 5.0 {
        if precipitation >= 0.35 && temperature_c >= 0.0 {
            Biome::Taiga
        } else {
            Biome::Tundra
        }
    } else if temperature_c < 20.0 {
        if precipitation < 0.28 {
            Biome::Desert
        } else if precipitation < 0.50 {
            Biome::Grassland
        } else {
            Biome::TemperateForest
        }
    } else if precipitation < 0.25 {
        Biome::Desert
    } else if precipitation < 0.50 {
        Biome::Savanna
    } else {
        Biome::TropicalRainforest
    }
}

/// 对六面高度图做气候分类（rayon 并行）。
pub fn build_climate(
    faces: &[Vec<f32>],
    res: u32,
    water_level_m: f32,
    seed: u32,
) -> ClimateMap {
    let per_face: Vec<Vec<Biome>> = Face::ALL
        .par_iter()
        .map(|&face| {
            let noise = Perlin3::new(seed);
            let mut out = vec![Biome::Ocean; (res as usize) * (res as usize)];
            out.par_chunks_mut(res as usize)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..res {
                        let dir = dir_from_texel(face, x as i32, y as i32, res);
                        let h = sample_height(faces, res, dir);
                        let alt = h - water_level_m;
                        let temp = temperature_c(dir, alt);
                        let precip = precipitation_at(faces, res, dir, alt, water_level_m, &noise);
                        row[x as usize] = biome_of(temp, precip, alt);
                    }
                });
            out
        })
        .collect();
    ClimateMap {
        biomes: per_face.into_iter().flatten().collect(),
        res,
    }
}

/// 雨影强度的便捷量化：`smoothstep` 版本（调试/未来配色用）。
#[inline]
pub fn rain_shadow_factor(height_above_sea_m: f32, upwind_height_above_sea_m: f32) -> f32 {
    0.5 + 0.5 * smoothstep(-1200.0, 1200.0, height_above_sea_m - upwind_height_above_sea_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::terrain::{generate_faces, TerrainParams};

    fn dir(lon_deg: f32, lat_deg: f32) -> Vec3 {
        let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
        Vec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
    }

    fn faces_from_fn(res: u32, f: impl Fn(Vec3) -> f32) -> Vec<Vec<f32>> {
        Face::ALL
            .into_iter()
            .map(|face| {
                let mut out = vec![0.0f32; (res as usize) * (res as usize)];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        out[y as usize * res as usize + x as usize] = f(d);
                    }
                }
                out
            })
            .collect()
    }

    #[test]
    fn poles_are_colder_than_the_equator_and_altitude_cools() {
        let eq = sea_level_temperature_c(Vec3::X);
        let pole = sea_level_temperature_c(Vec3::Y);
        assert!(eq > 20.0 && pole < -20.0, "温度带异常: eq={eq}, pole={pole}");
        let sea = temperature_c(Vec3::X, 0.0);
        let high = temperature_c(Vec3::X, 3000.0);
        assert!((sea - high - 19.5).abs() < 0.1, "海拔递减率异常: {}", sea - high);
    }

    #[test]
    fn biome_table_is_sane() {
        assert_eq!(biome_of(25.0, 0.10, 100.0), Biome::Desert);
        assert_eq!(biome_of(25.0, 0.80, 100.0), Biome::TropicalRainforest);
        assert_eq!(biome_of(25.0, 0.35, 100.0), Biome::Savanna);
        assert_eq!(biome_of(12.0, 0.65, 100.0), Biome::TemperateForest);
        assert_eq!(biome_of(12.0, 0.40, 100.0), Biome::Grassland);
        assert_eq!(biome_of(0.0, 0.30, 100.0), Biome::Tundra);
        assert_eq!(biome_of(0.0, 0.50, 100.0), Biome::Taiga);
        assert_eq!(biome_of(-20.0, 0.50, 100.0), Biome::IceCap);
        assert_eq!(biome_of(25.0, 0.80, -10.0), Biome::Ocean);
        // 高山（海拔 4500 m）即使低纬也应当冷到冰盖/苔原
        let t = temperature_c(Vec3::X, 4500.0);
        assert!(matches!(biome_of(t, 0.5, 4500.0), Biome::IceCap | Biome::Tundra));
    }

    #[test]
    fn rain_shadow_makes_leeward_side_drier() {
        // 中纬西风带（45°N）：风从西往东吹。造一块西侧高原（lon < 0.05 为 2500 m，
        // 东侧低地 200 m），东侧低地的上游就是高原 → 应当被雨影变干。
        let res = 96;
        let faces = faces_from_fn(res, |d| {
            let lon = d.z.atan2(d.x);
            if lon < 0.05 {
                2500.0
            } else {
                200.0
            }
        });
        let noise = Perlin3::new(7);
        // 测试点：45°N，lon = 0.12（背风坡低地）；对照点：同纬度的高原上 lon = -0.12
        let d_leeward = dir(0.12f32.to_degrees(), 45.0);
        let d_plateau = dir((-0.12f32).to_degrees(), 45.0);
        let p_leeward = precipitation_at(&faces, res, d_leeward, 200.0, 0.0, &noise);
        let p_plateau = precipitation_at(&faces, res, d_plateau, 2500.0, 0.0, &noise);
        println!("背风低地降水 {p_leeward:.3} vs 高原对照 {p_plateau:.3}");
        assert!(
            p_leeward < p_plateau - 0.05,
            "雨影没有让背风侧变干: leeward={p_leeward}, plateau={p_plateau}"
        );
    }

    #[test]
    fn dry_subtropics_get_less_rain_than_equator() {
        let res = 32;
        let faces = faces_from_fn(res, |_| 50.0);
        let noise = Perlin3::new(2026);
        let mut eq = 0.0;
        let mut sub = 0.0;
        for k in 0..24 {
            let lon = k as f32 * 15.0;
            eq += precipitation_at(&faces, res, dir(lon, 0.0), 50.0, 0.0, &noise);
            sub += precipitation_at(&faces, res, dir(lon, 27.0), 50.0, 0.0, &noise);
        }
        assert!(eq / 24.0 > sub / 24.0 + 0.2, "赤道 {eq} 应明显比副热带 {sub} 湿润");
    }

    #[test]
    fn climate_map_covers_all_cells_and_is_deterministic() {
        let p = TerrainParams::default();
        let res = 32;
        let faces = generate_faces(res, &p);
        let a = build_climate(&faces, res, p.sea_level, p.seed);
        let b = build_climate(&faces, res, p.sea_level, p.seed);
        assert_eq!(a.biomes.len(), 6 * (res as usize) * (res as usize));
        assert_eq!(a.biomes, b.biomes);
        let counts = a.counts();
        let total: usize = counts.iter().sum();
        assert_eq!(total, a.biomes.len());
        assert!(counts[Biome::Ocean as usize] > total / 10, "海洋格太少");
        let land_biomes = counts
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != Biome::Ocean as usize && *i != Biome::IceCap as usize)
            .filter(|(_, &c)| c > 0)
            .count();
        println!(
            "群系统计: {:?}",
            Biome::ALL.iter().map(|b| (b.label(), counts[*b as usize])).collect::<Vec<_>>()
        );
        assert!(land_biomes >= 3, "陆地群系太单一: {land_biomes} 种");
        // 极区应出现冰盖
        assert!(counts[Biome::IceCap as usize] > 0, "没有冰盖");
    }
}
