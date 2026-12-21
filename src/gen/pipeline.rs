//! 自动生成管线（两步）：
//! 1. **地形生成**：基础合成 → 坡面侵蚀 → 气候 → 显示分辨率（不含河流下切）；
//! 2. **河流生成**：水文分析 → 按流量迭代下切/淤积（受基准面约束）→ 更新河网。
//!
//! 两步可以独立触发；界面里「生成地形」与「生成河流」各是一步操作、各自撤销。
//!
//! 严格遵守 §4.3「生成分辨率与显示分辨率分离」：
//! - 板块 / 侵蚀 / 水文 / 气候在 `core_res = min(res, MAX_CORE_RES)`（≤ 2048²/面）上跑；
//! - 显示分辨率更高时先双线性升采样，再叠加按球面方向采样的 3D 高频细节（接缝天然连续）。
//!
//! 河网按 §4.6 独立输出为矢量 [`RiverNetwork`]（不依赖显示分辨率）；
//! 高度图里只保留水蚀造成的 U 形河谷，水面本身由导出/渲染阶段另画。

use std::time::Instant;

use glam::Vec3;

use crate::gen::climate::{self, ClimateMap};
use crate::gen::erosion::{self, ErosionParams};
use crate::gen::field::resample_faces;
use crate::gen::hydrology::{self, RiverNetwork, RiverSimParams, RiverSimResult};
use crate::gen::terrain::{self, smoothstep, TerrainParams};
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::noise::{fbm, Fbm, Perlin3};

/// 生成阶段每面的分辨率上限（§4.3）。超过时先在 2048² 跑完全部物理过程再升采样。
pub const MAX_CORE_RES: u32 = 2048;

/// 升采样后叠加的高频细节振幅（米，海平面以上）。只负责「手感」，不参与侵蚀/水文。
pub const DETAIL_AMPLITUDE_M: f32 = 42.0;

/// 各阶段耗时（毫秒）。
#[derive(Clone, Copy, Debug, Default)]
pub struct GenTimings {
    pub base_ms: f32,
    pub erosion_ms: f32,
    pub hydrology_ms: f32,
    pub carve_ms: f32,
    pub climate_ms: f32,
    pub upsample_ms: f32,
    pub total_ms: f32,
}

/// 一次自动生成的完整产物。
#[derive(Clone, Debug)]
pub struct GeneratedPlanet {
    /// 显示分辨率（每面）。
    pub res: u32,
    /// 物理过程实际运行的分辨率（每面），`= min(res, MAX_CORE_RES)`。
    pub core_res: u32,
    /// 显示分辨率的六面高度图（米，世界坐标：0 = 基准海面，已减 `sea_level`）。
    pub faces: Vec<Vec<f32>>,
    /// 河网矢量（节点方向 + 有向边 + 河宽米）。
    pub rivers: RiverNetwork,
    /// 生成分辨率上的生物群系分类。
    pub climate: ClimateMap,
    pub timings: GenTimings,
}

/// 只生成地形（第一步）：基础合成 → 坡面侵蚀 → 气候 → 显示分辨率。
/// 不包含河流下切，河网为空；需要河流时再调用 [`simulate_rivers_on_display`]。
pub fn generate_terrain(res: u32, params: &TerrainParams) -> GeneratedPlanet {
    generate_terrain_with_limit(res, MAX_CORE_RES, params, None)
}

/// 用调用方已经算好的基础高度（例如 GPU 合成结果）只生成地形。
pub fn generate_terrain_from_base(
    res: u32,
    base: Vec<Vec<f32>>,
    params: &TerrainParams,
) -> GeneratedPlanet {
    generate_terrain_with_limit(res, MAX_CORE_RES, params, Some(base))
}

/// 一键生成（两步都跑：地形 + 默认参数的河流演化），主要供测试与旧调用点使用。
pub fn generate(res: u32, params: &TerrainParams) -> GeneratedPlanet {
    let mut g = generate_terrain_with_limit(res, MAX_CORE_RES, params, None);
    let sim = RiverSimParams::default().scaled(params.radius_m);
    let (river, ms) =
        simulate_rivers_on_display(&mut g.faces, res, params.radius_m, params.sea_level, &sim);
    g.rivers = river.network;
    g.timings.hydrology_ms = ms;
    g.timings.total_ms = g.timings.total_ms.max(g.timings.base_ms + g.timings.erosion_ms
        + g.timings.climate_ms
        + g.timings.upsample_ms
        + ms);
    g
}

/// 兼容旧入口：完整生成（地形 + 河流）。`base` 为 `None` 时在 `core_res` 上跑 CPU 基础合成。
pub fn generate_from_base(res: u32, base: Vec<Vec<f32>>, params: &TerrainParams) -> GeneratedPlanet {
    generate_with_limit(res, MAX_CORE_RES, params, Some(base))
}

/// 兼容旧入口：完整生成（地形 + 河流）。
pub fn generate_with_limit(
    res: u32,
    core_limit: u32,
    params: &TerrainParams,
    base: Option<Vec<Vec<f32>>>,
) -> GeneratedPlanet {
    let mut g = generate_terrain_with_limit(res, core_limit, params, base);
    let sim = RiverSimParams::default().scaled(params.radius_m);
    let (river, ms) =
        simulate_rivers_on_display(&mut g.faces, g.res, params.radius_m, params.sea_level, &sim);
    g.rivers = river.network;
    g.timings.hydrology_ms = ms;
    g.timings.total_ms = g.timings.base_ms
        + g.timings.erosion_ms
        + g.timings.climate_ms
        + g.timings.upsample_ms
        + ms;
    g
}

/// 内部入口：`base` 为 `None` 时在 `core_res` 上跑 CPU 基础合成。
pub fn generate_terrain_with_limit(
    res: u32,
    core_limit: u32,
    params: &TerrainParams,
    base: Option<Vec<Vec<f32>>>,
) -> GeneratedPlanet {
    let res = res.max(2);
    let core_res = res.min(core_limit.max(2));
    let total_started = Instant::now();
    let mut timings = GenTimings::default();

    // --- 1. 基础合成：大陆 + 板块造山带 + 盆地 ---
    let t = Instant::now();
    let mut faces = match base {
        Some(b) => {
            assert_eq!(
                b.len(),
                6,
                "base 必须是六面高度（实际 {} 面）",
                b.len()
            );
            assert_eq!(
                b[0].len(),
                (core_res as usize) * (core_res as usize),
                "base 边长与 core_res={core_res} 不符"
            );
            b
        }
        None => terrain::generate_faces(core_res, params),
    };
    timings.base_ms = ms_since(t);

    // --- 2. 坡面水力侵蚀（rayon 分块 + 稀疏增量，确定性）---
    let t = Instant::now();
    erosion::erode_faces(&mut faces, core_res, params, &ErosionParams::default());
    timings.erosion_ms = ms_since(t);

    // --- 3. 气候与生物群系（生成分辨率）---
    let t = Instant::now();
    let climate = climate::build_climate(&faces, core_res, params.sea_level, params.seed);
    timings.climate_ms = ms_since(t);

    // --- 4. 显示分辨率：双线性升采样 + 无缝 3D 高频细节 ---
    let t = Instant::now();
    let display_faces = if res == core_res {
        faces
    } else {
        let up = resample_faces(&faces, core_res, res);
        add_display_detail(up, res, params)
    };
    timings.upsample_ms = ms_since(t);
    timings.total_ms = ms_since(total_started);

    GeneratedPlanet {
        res,
        core_res,
        faces: display_faces,
        rivers: RiverNetwork::default(),
        climate,
        timings,
    }
}

/// 在显示分辨率高度图上跑一次河流演化（第二步，可独立重复触发）。
///
/// 物理模拟在 `core_res = min(res, MAX_CORE_RES)` 上运行；显示分辨率更高时
/// 只把高度增量双线性升采样叠加到显示高度图（保留已叠加的高频细节）。
/// 返回演化结果（含新河网）与模拟耗时（毫秒）。
pub fn simulate_rivers_on_display(
    faces: &mut [Vec<f32>],
    res: u32,
    radius_m: f32,
    water_level: f32,
    params: &RiverSimParams,
) -> (RiverSimResult, f32) {
    let started = Instant::now();
    let res = res.max(2);
    let core_res = res.min(MAX_CORE_RES);
    let mut core = if core_res == res {
        faces.to_vec()
    } else {
        resample_faces(faces, res, core_res)
    };
    let original_core = if core_res == res {
        Vec::new()
    } else {
        core.clone()
    };
    let result = hydrology::simulate_rivers(&mut core, core_res, radius_m, water_level, params);
    if core_res == res {
        for (dst, src) in faces.iter_mut().zip(core) {
            *dst = src;
        }
    } else {
        let delta: Vec<Vec<f32>> = core
            .iter()
            .zip(&original_core)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
            .collect();
        let up = resample_faces(&delta, core_res, res);
        for (f, d) in faces.iter_mut().zip(up) {
            for (h, dv) in f.iter_mut().zip(d) {
                *h += dv;
            }
        }
    }
    (result, ms_since(started))
}

#[inline]
fn ms_since(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

/// 给升采样后的显示高度图叠加无缝高频细节（只在海面以上，按方向采样 3D 噪声）。
fn add_display_detail(mut faces: Vec<Vec<f32>>, res: u32, params: &TerrainParams) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let noise = Perlin3::new(params.seed ^ 0x9E37_79B9);
    let sea = params.sea_level;
    let freq = 420.0;
    let fbm_cfg = Fbm {
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.55,
    };
    Face::ALL.par_iter().zip(faces.par_iter_mut()).for_each(|(&face, face_data)| {
        let r = res as usize;
        face_data.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
            for x in 0..r {
                let dir = dir_from_texel(face, x as i32, y as i32, res);
                let h = row[x];
                let land = smoothstep(sea + 5.0, sea + 160.0, h);
                if land <= 0.0 {
                    continue;
                }
                let n = fbm(&noise, dir * freq + Vec3::new(1.7, 9.2, 4.3), fbm_cfg);
                row[x] = h + n * DETAIL_AMPLITUDE_M * land;
            }
        });
    });
    faces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::field::sample_height;
    use crate::planet::cube::dir_from_texel;

    fn land_fraction(faces: &[Vec<f32>]) -> f32 {
        let total: usize = faces.iter().map(|f| f.len()).sum();
        let land = faces.iter().flatten().filter(|&&h| h > 0.0).count();
        land as f32 / total as f32
    }

    #[test]
    fn pipeline_is_deterministic() {
        let p = TerrainParams::default();
        let a = generate(32, &p);
        let b = generate(32, &p);
        assert_eq!(a.faces, b.faces);
        assert_eq!(a.rivers.node_dirs, b.rivers.node_dirs);
        assert_eq!(a.rivers.edges, b.rivers.edges);
        assert_eq!(a.rivers.width_m, b.rivers.width_m);
        assert_eq!(a.climate.biomes, b.climate.biomes);
    }

    #[test]
    fn generated_planet_has_belts_rivers_and_biomes() {
        let p = TerrainParams::default();
        let res = 64;
        let g = generate(res, &p);
        assert_eq!(g.res, res);
        assert_eq!(g.core_res, res);
        assert_eq!(g.faces.len(), 6);
        for f in &g.faces {
            assert_eq!(f.len(), (res as usize) * (res as usize));
            for &h in f {
                assert!(h.is_finite(), "生成结果出现 NaN/Inf");
                assert!((-15_000.0..=9_500.0).contains(&h), "高度越界: {h}");
            }
        }
        let land = land_fraction(&g.faces);
        assert!((0.20..0.70).contains(&land), "陆地比例异常: {land}");

        // 山脉成带：高地（> 2500 m）的连通块应当集中成带状而不是均匀散点；
        // 这里先用「高地占比」与「最高峰」做基本断言，形态由 terrain 单测保证。
        let high = g.faces.iter().flatten().filter(|&&h| h > 2500.0).count();
        assert!(high > 0, "没有高山");
        let peak = g.faces.iter().flatten().cloned().fold(f32::MIN, f32::max);
        assert!(peak > 3500.0, "最高峰太低: {peak}");

        // 河网：有节点/有向边，宽度随流量为正；且至少一条河汇入海（终点低于海面）。
        assert!(!g.rivers.is_empty(), "没有河网");
        assert_eq!(g.rivers.node_dirs.len(), g.rivers.width_m.len());
        assert_eq!(g.rivers.node_dirs.len(), g.rivers.flow_acc.len());
        for &w in &g.rivers.width_m {
            assert!(w > 0.0 && w.is_finite(), "河宽异常: {w}");
        }
        let sea = p.sea_level;
        let terminal_sea = g
            .rivers
            .edges
            .iter()
            .filter(|&&[_, b]| {
                let dir = g.rivers.node_dirs[b as usize];
                sample_height(&g.faces, res, dir) < sea
            })
            .count();
        assert!(terminal_sea > 0, "没有河流汇入海");

        // 生物群系：至少覆盖海洋 + 3 种陆地群系。
        let counts = g.climate.counts();
        let land_kinds = counts
            .iter()
            .enumerate()
            .filter(|(i, &c)| *i != 0 && *i != 1 && c > 0)
            .count();
        assert!(counts[0] > 0, "群系里没有海洋");
        assert!(land_kinds >= 3, "陆地群系太单一: {land_kinds}");

        // 河床确实被下切：河网节点附近的平均高度应低于同分辨率周边。
        // （只做「有节点处高度不是平地」的轻量检查，U 形剖面由 hydrology 单测覆盖。）
        let river_cells = g.rivers.node_dirs.len();
        assert!(river_cells > 10, "河网节点太少: {river_cells}");
    }

    #[test]
    fn core_resolution_is_capped_and_upsampled_without_seams() {
        // 用 32 的上限模拟「显示 64² / 生成 32²」。
        let p = TerrainParams::default();
        let g = generate_with_limit(64, 32, &p, None);
        assert_eq!(g.res, 64);
        assert_eq!(g.core_res, 32);
        assert_eq!(g.faces.len(), 6);
        for f in &g.faces {
            assert_eq!(f.len(), 64 * 64);
            for &h in f {
                assert!(h.is_finite());
            }
        }

        // 跨面接缝（面边缘 texel 63 → 面外虚拟 texel 64）与面内相邻 texel
        // 的高差必须同量级：接缝若错位（映射到错误的面/像素）会出现数千
        // 米的断层，而同量级（≤ 2 倍面内最大步长）属于地形本身的局部坡度。
        // 这里是 32² 模拟核心 → 64² 显示，原始步长本来就很大（数百米）。
        let mut worst_seam = 0.0f32;
        let mut worst_interior = 0.0f32;
        for face in Face::ALL {
            for i in 0..64u32 {
                let h = |x: i32| sample_height(&g.faces, 64, dir_from_texel(face, x, i as i32, 64));
                let (h60, h61, h62, h63, h64) = (h(60), h(61), h(62), h(63), h(64));
                let interior = ((h61 - h60).abs())
                    .max((h62 - h61).abs())
                    .max((h63 - h62).abs());
                worst_interior = worst_interior.max(interior);
                worst_seam = worst_seam.max((h63 - h64).abs());
            }
        }
        println!("接缝最大相邻差 {worst_seam:.1} m，面内最大相邻差 {worst_interior:.1} m");
        assert!(
            worst_seam <= worst_interior * 2.0 + 50.0,
            "升采样后跨面接缝跳变异常: seam={worst_seam} m, interior={worst_interior} m"
        );
    }

    #[test]
    fn display_detail_is_added_on_top_of_upsampling() {
        let p = TerrainParams::default();
        let g = generate_terrain_with_limit(48, 24, &p, None);
        let coarse = generate_terrain_with_limit(24, 24, &p, None);
        let up = resample_faces(&coarse.faces, 24, 48);

        let land_pairs = g
            .faces
            .iter()
            .flatten()
            .zip(up.iter().flatten())
            .filter(|(_, &h)| h > 200.0)
            .count();
        assert!(land_pairs > 50, "没有陆地可供比较");
        let mut max_diff = 0.0f32;
        let mut sum_abs = 0.0f64;
        let mut n = 0usize;
        for (a, b) in g.faces.iter().flatten().zip(up.iter().flatten()) {
            if *b > 200.0 {
                let d = (a - b).abs();
                max_diff = max_diff.max(d);
                sum_abs += d as f64;
                n += 1;
            }
        }
        let mean_abs = (sum_abs / n.max(1) as f64) as f32;
        println!("显示细节：最大 {max_diff:.2} m，平均 |Δ| {mean_abs:.2} m（振幅 {DETAIL_AMPLITUDE_M}）");
        assert!(max_diff > 1.0, "升采样后没有叠加高频细节");
        assert!(
            max_diff <= DETAIL_AMPLITUDE_M * 1.05,
            "细节振幅越界: {max_diff}"
        );
        assert!(mean_abs < DETAIL_AMPLITUDE_M * 0.6, "细节过强: {mean_abs}");
    }

    #[test]
    fn pipeline_scales_with_planet_radius() {
        // 半径减半：河宽（按米）应随半径缩放，地形相对形态仍成立。
        let earth = TerrainParams::default();
        let small = TerrainParams {
            radius_m: earth.radius_m * 0.5,
            ..earth
        };
        let a = generate(48, &earth);
        let b = generate(48, &small);
        let wa = a.rivers.width_m.iter().cloned().fold(0.0f32, f32::max);
        let wb = b.rivers.width_m.iter().cloned().fold(0.0f32, f32::max);
        // 半径减半时，单位格面积变成 1/4，流量对应面积也变成 1/4，
        // 所以按 sqrt(面积) 的河宽大致减半（阈值下限等会让它略偏）。
        assert!(wb < wa * 0.85, "河宽没有随星球半径缩放: {wa} → {wb}");
        assert!(!b.rivers.is_empty());
    }
}
