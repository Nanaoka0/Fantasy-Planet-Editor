//! 地形高度生成。
//!
//! 直接按球面方向采样 3D 噪声，因此六张面之间天然连续，不需要接缝处理。
//! 这一版是 CPU 实现（rayon 并行），M2 会迁移到 GPU compute。

use glam::Vec3;
use rayon::prelude::*;

use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{domain_warp, fbm, ridged, Fbm, Perlin3};

/// 高度生成参数。
#[derive(Clone, Copy, Debug)]
pub struct TerrainParams {
    pub seed: u32,
    /// 海平面（米）。
    pub sea_level: f32,
    /// 大陆尺度，越大越破碎。
    pub continent_scale: f32,
    /// 山脉强度，0~1。
    pub mountain_amount: f32,
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            seed: 2026,
            sea_level: 0.0,
            continent_scale: 1.5,
            mountain_amount: 0.85,
        }
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 生成六个面的高度图，单位为米。
pub fn generate_faces(res: u32, params: &TerrainParams) -> Vec<Vec<f32>> {
    Face::ALL
        .par_iter()
        .map(|&face| generate_face(res, face, params))
        .collect()
}

/// 生成单个面。
pub fn generate_face(res: u32, face: Face, params: &TerrainParams) -> Vec<f32> {
    let noise = Perlin3::new(params.seed);
    let mut out = vec![0.0f32; (res as usize) * (res as usize)];

    out.par_chunks_mut(res as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..res {
                let dir = dir_from_texel(face, x as i32, y as i32, res);
                row[x as usize] = height_at(&noise, dir, params);
            }
        });

    out
}

/// 单点高度（米）。
pub fn height_at(noise: &Perlin3, dir: Vec3, params: &TerrainParams) -> f32 {
    let s = params.continent_scale;

    // 大陆形状：域扭曲 + 低频 fBm
    let warped = domain_warp(noise, dir, 1.7 * s, 0.45);
    let continent = fbm(
        noise,
        warped * s,
        Fbm {
            octaves: 6,
            lacunarity: 2.0,
            gain: 0.5,
        },
    );

    // 山脉：脊状噪声，只在大陆上生效
    let ridge = ridged(
        noise,
        warped * (2.6 * s) + Vec3::splat(11.3),
        Fbm {
            octaves: 5,
            lacunarity: 2.1,
            gain: 0.5,
        },
        2.2,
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

    let land = smoothstep(-0.02, 0.30, continent);
    // 让海洋略多于陆地
    let cc = continent - 0.10;

    let mut h = if cc < 0.0 {
        // 海底：越负越深，加入缓坡
        cc * 6200.0 + detail * 250.0
    } else {
        let base = cc * 1800.0;
        let mountains =
            cc * (400.0 + 8200.0 * ridge * params.mountain_amount) * land;
        base + mountains + detail * 180.0 * land
    };

    // 海岸线附近压平一点，避免出现"悬崖入海"
    if h.abs() < 400.0 {
        h = h * 0.85;
    }

    h.clamp(-11_000.0, 9_000.0) - params.sea_level
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let total: usize = faces.iter().map(|f| f.len()).sum();
        let land = faces
            .iter()
            .flat_map(|f| f.iter())
            .filter(|&&h| h > 0.0)
            .count();
        let ratio = land as f32 / total as f32;
        assert!(
            (0.15..0.75).contains(&ratio),
            "陆地比例不合理: {ratio}"
        );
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
        // 沿 +X 面右边缘与相邻面采样，高度必须相近（同一方向附近）
        let p = TerrainParams::default();
        let noise = Perlin3::new(p.seed);
        let res = 64;
        for i in 0..res {
            let dir_a = dir_from_texel(Face::Px, res as i32 - 1, i as i32, res);
            let (face_b, s, t) = crate::planet::cube::face_st_from_dir(dir_a);
            let dir_b = crate::planet::cube::dir_from_face_st(face_b, s, t);
            let ha = height_at(&noise, dir_a, &p);
            let hb = height_at(&noise, dir_b, &p);
            assert!(
                (ha - hb).abs() < 1.0,
                "跨面高度不连续: {ha} vs {hb}"
            );
        }
    }
}
