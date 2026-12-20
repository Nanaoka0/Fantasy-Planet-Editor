//! 贴图烘焙：把 CPU 权威高度场采样成经纬网格，并从中求法线 / 坡度。
//!
//! 纯计算，不写文件（文件 IO 在 `crate::export`），因此可以完整单测。
//! 8192×4096 有 3355 万个像素，采样走 `rayon` 按行并行。

use glam::Vec3;
use rayon::prelude::*;

use crate::planet::equirect::{EquirectGrid, TAU};
use crate::planet::height::{HeightField, HeightRange};

/// 导出预设。
///
/// 放在领域层而不是 `export` 适配层：编辑器状态（`app::Editor`）需要保存
/// 用户选择的预设，而应用层不允许反向依赖适配层。
///
/// 只保留两种最小交付：用户要的是「能直接贴到球上的一两张图」，
/// 而不是十几个派生文件。法线 / 水遮罩 / 六面图都可以由高度图推导，
/// 需要时在引擎或 DCC 里一键生成。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportPreset {
    /// 只输出一张 2:1 彩色经纬图。
    Albedo,
    /// 彩色经纬图 + 同名 16-bit 高度图。
    AlbedoHeight,
}

impl ExportPreset {
    pub const ALL: [ExportPreset; 2] = [ExportPreset::Albedo, ExportPreset::AlbedoHeight];

    /// 语言包键。
    pub fn label_key(self) -> &'static str {
        match self {
            ExportPreset::Albedo => "export.preset.albedo",
            ExportPreset::AlbedoHeight => "export.preset.albedo_height",
        }
    }

    /// 是否额外输出 16-bit 高度图。
    pub fn writes_height(self) -> bool {
        matches!(self, ExportPreset::AlbedoHeight)
    }
}

/// 把高度场烘焙成「米」制经纬网格（行优先，行 0 = 北极）。
///
/// 用 [`HeightField::height_m`] 采样：面内双线性、面边界不读 halo，
/// 与渲染器看到的表面一致。
pub fn bake_heights(field: &HeightField, grid: EquirectGrid) -> Vec<f32> {
    let w = grid.width as usize;
    let mut out = vec![0.0f32; grid.pixel_count()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = field.height_m(grid.dir_at(x as u32, y as u32));
        }
    });
    out
}

/// 小地图预览：把高度场烘焙成 2:1 彩色经纬缩略图（RGBA8，行优先）。
///
/// 与导出彩色图同一套分层设色（`palette`），只是尺寸小、不烧河网。
pub fn preview_rgba(
    field: &HeightField,
    width: u32,
    sea_level_m: f32,
    planet_radius_m: f32,
    palette: &crate::planet::palette::HypsometricScheme,
) -> Vec<u8> {
    let lut = palette.lut();
    let grid = EquirectGrid::from_width(width.max(2));
    let heights = bake_heights(field, grid);
    let w = grid.width as usize;
    let h = grid.height as usize;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dir = grid.dir_at(x as u32, y as u32);
            let n = normal_at(&heights, grid, x as u32, y as u32, planet_radius_m);
            let slope = slope01(n, dir);
            let c = crate::planet::material::albedo(
                heights[y * w + x],
                sea_level_m,
                slope,
                dir,
                &lut,
            );
            let rgb = crate::planet::material::to_rgb8(c);
            row[x * 4..x * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    });
    out
}

/// 米制高度 -> 量化值。量程必须与源高度场一致，否则导出值无法回灌。
pub fn quantize(heights: &[f32], range: HeightRange) -> Vec<u16> {
    let mut out = vec![0u16; heights.len()];
    out.par_iter_mut()
        .zip(heights.par_iter())
        .for_each(|(q, &h)| *q = range.to_u16(h));
    out
}

/// 从经纬高度网格求某个像素的世界空间法线。
///
/// 用的是一阶解析式而不是对世界坐标做弦差分：
///
/// ```text
/// n ∝ dir - east · (∂h/∂lon) / ((R+h)·cos lat)
///         - north · (∂h/∂lat) / (R+h)
/// ```
///
/// 原因：弦差分 `p(x+1) - p(x-1)` 带有球面弯曲的矢高，纬度越高
/// `cos lat` 越小，一行像素对应的弧长越短，矢高就会把法线抬歪
/// （64 行网格的极点行曾偏 1.4°）。解析式对**常数高度场**严格返回
/// 球面法线，与网格行数无关。
///
/// - 经度方向**环绕**（`x = 0` 的左邻是 `x = w-1`），180° 经线处无接缝；
/// - 纬度方向在首末行改用单边差分，避免夹紧邻居把梯度算成一半。
///
/// 返回单位向量，且保证与球面法线同向（指向外）。
pub fn normal_at(heights: &[f32], grid: EquirectGrid, x: u32, y: u32, radius_m: f32) -> Vec3 {
    let w = grid.width;
    let h = grid.height;
    let dir = grid.dir_at(x, y);

    let sample = |xx: i64, yy: i64| -> f32 {
        let xi = xx.rem_euclid(w as i64) as u32;
        let yi = yy.clamp(0, h as i64 - 1) as u32;
        heights[yi as usize * w as usize + xi as usize]
    };

    let dlon = TAU / w as f32;
    let dlat = std::f32::consts::PI / h as f32;

    let h_center = sample(x as i64, y as i64);
    let dh_dlon = (sample(x as i64 + 1, y as i64) - sample(x as i64 - 1, y as i64))
        / (2.0 * dlon);
    let dh_dlat = if y == 0 {
        // 只能向南取一步：Δlat = -dlat
        (h_center - sample(x as i64, 1)) / dlat
    } else if y == h - 1 {
        // 只能向北取一步：Δlat = +dlat
        (sample(x as i64, h as i64 - 2) - h_center) / dlat
    } else {
        (sample(x as i64, y as i64 - 1) - sample(x as i64, y as i64 + 1)) / (2.0 * dlat)
    };

    // 单位切向：东向 = ∂dir/∂lon / |∂dir/∂lon|，北向 = ∂dir/∂lat（单位长）。
    let cos_lat = (dir.x * dir.x + dir.z * dir.z).sqrt().max(1e-6);
    let east = Vec3::new(dir.z, 0.0, -dir.x) / cos_lat;
    let north = (Vec3::Y - dir * dir.y).normalize_or_zero();

    let r = (radius_m + h_center).max(1.0);
    let mut n = dir - east * (dh_dlon / (r * cos_lat)) - north * (dh_dlat / r);
    if n.length_squared() < 1e-20 {
        return dir;
    }
    n = n.normalize();
    if n.dot(dir) < 0.0 {
        n = -n;
    }
    n
}

/// 坡度：`1 - dot(法线, 球面法线)`，0 = 平地，1 = 垂直崖壁。
#[inline]
pub fn slope01(normal: Vec3, dir: Vec3) -> f32 {
    (1.0 - normal.dot(dir).clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::cube::Face;
    use crate::planet::equirect::{dir_from_equirect, equirect_uv_from_dir};

    const R: f32 = 6_371_000.0;

    fn flat_field(res: u32, meters: f32) -> HeightField {
        let mut f = HeightField::new(res, 4);
        let q = f.range().to_u16(meters);
        let data = vec![q; (res * res) as usize];
        for face in Face::ALL {
            f.face_mut(face).write_res(&data);
        }
        f
    }

    /// 按解析式造一张经纬高度网格：`h = f(lon, lat)`。
    fn analytic_grid(grid: EquirectGrid, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(grid.pixel_count());
        for y in 0..grid.height {
            for x in 0..grid.width {
                let (u, v) = (
                    (x as f32 + 0.5) / grid.width as f32,
                    (y as f32 + 0.5) / grid.height as f32,
                );
                let d = dir_from_equirect(u, v);
                let lon = (-d.z).atan2(d.x);
                let lat = d.y.asin();
                out.push(f(lon, lat));
            }
        }
        out
    }

    #[test]
    fn flat_terrain_normals_point_outward() {
        let field = flat_field(64, 1000.0);
        let grid = EquirectGrid::new(128, 64);
        let heights = bake_heights(&field, grid);
        for (i, &h) in heights.iter().enumerate() {
            assert!((h - 1000.0).abs() < 1.0, "第 {i} 个采样 {h}");
            let x = (i as u32) % grid.width;
            let y = (i as u32) / grid.width;
            let n = normal_at(&heights, grid, x, y, R);
            let d = grid.dir_at(x, y);
            assert!((n.length() - 1.0).abs() < 1e-4);
            assert!(n.dot(d) > 0.9999, "({x},{y}) 法线 {n:?} 偏离球面法线 {d:?}");
        }
    }

    #[test]
    fn height_is_sampled_consistently_with_height_m() {
        let field = {
            let mut f = HeightField::new(32, 4);
            let range = f.range();
            // 造一个方向相关的场：h = 2000 * y（北高南低）
            for face in Face::ALL {
                for y in 0..32 {
                    for x in 0..32 {
                        let d = crate::planet::cube::dir_from_texel(face, x, y, 32);
                        f.face_mut(face).set(x, y, range.to_u16(d.y * 2000.0));
                    }
                }
            }
            f
        };
        let grid = EquirectGrid::new(32, 16);
        let heights = bake_heights(&field, grid);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let d = grid.dir_at(x, y);
                let expect = field.height_m(d);
                let got = heights[y as usize * grid.width as usize + x as usize];
                assert!((got - expect).abs() < 1e-3, "({x},{y}) {got} != {expect}");
            }
        }
    }

    #[test]
    fn seam_has_no_normal_discontinuity() {
        // 以 0° 经线为中心的正弦山包。x=0 的中央差分必须跨过 180° 经线取到
        // x=w-1，若没有环绕（夹紧左邻）就退化成单边差分，法线倾角会小一半。
        let grid = EquirectGrid::new(256, 128);
        let h = |u: f32, v: f32| {
            let d = dir_from_equirect(u, v);
            100_000.0 * (-d.z).atan2(d.x).sin()
        };
        let heights = {
            let mut out = Vec::with_capacity(grid.pixel_count());
            for y in 0..grid.height {
                for x in 0..grid.width {
                    out.push(h(
                        (x as f32 + 0.5) / grid.width as f32,
                        (y as f32 + 0.5) / grid.height as f32,
                    ));
                }
            }
            out
        };

        let y = grid.height / 2;
        let x = 0;
        let (u0, v0) = (0.5 / grid.width as f32, (y as f32 + 0.5) / grid.height as f32);
        let du = 1.0 / grid.width as f32;
        let dv = 1.0 / grid.height as f32;
        let p = |u: f32, v: f32| dir_from_equirect(u, v) * (R + h(u, v));
        let east = p(u0 + du, v0) - p(u0 - du, v0);
        let south = p(u0, v0 + dv) - p(u0, v0 - dv);
        // 右手系：北向 = -south，east × north 才是外法线（east × south 朝内）。
        let north = -south;
        let want = east.cross(north).normalize();

        let got = normal_at(&heights, grid, x, y, R);
        let err = got.dot(want).clamp(-1.0, 1.0).acos();
        assert!(err < 1e-3, "接缝处法线与解析值差 {err} rad：{got:?} vs {want:?}");
    }

    #[test]
    fn ridge_tilts_normal_westward() {
        // 经度 -π..π 之间 h = 40000·lon：越往东越高，法线应朝西倾斜。
        let grid = EquirectGrid::new(256, 128);
        let heights = analytic_grid(grid, |lon, _lat| 40_000.0 * lon);
        let y = grid.height / 2;
        let x = grid.width / 2;
        let n = normal_at(&heights, grid, x, y, R);
        let d = grid.dir_at(x, y);
        let tilt = n.dot(d).clamp(-1.0, 1.0).acos();
        let expected = (40_000.0 / R).atan();
        assert!(
            (tilt - expected).abs() < expected * 0.1,
            "倾角 {tilt} 与解析值 {expected} 不符"
        );
        let slope = slope01(n, d);
        assert!(slope > 0.0 && slope < 1.0);
        // 不能直接和世界 +Z 比：像素经度略大于 0，径向法线本身就有 +Z 分量。
        // 要比较的是法线相对**当地东向切向**的倾斜（右手系：东 = (d.z, 0, -d.x)）。
        let east = Vec3::new(d.z, 0.0, -d.x).normalize();
        assert!(
            n.dot(east) < 0.0,
            "西高东低时法线应偏向西，实际 {n:?}，当地东向 {east:?}"
        );
    }

    #[test]
    fn quantize_respects_the_same_range() {
        let heights = [-11_000.0, -3000.0, 0.0, 2500.0, 9000.0];
        let q = quantize(&heights, HeightRange::DEFAULT);
        assert_eq!(q[0], 0);
        assert_eq!(*q.last().unwrap(), u16::MAX);
        for (&h, &qq) in heights.iter().zip(&q) {
            let back = HeightRange::DEFAULT.to_meters(qq);
            assert!(
                (back - h).abs() <= HeightRange::DEFAULT.step_m(),
                "{h} -> {qq} -> {back}"
            );
        }
    }

    #[test]
    fn preview_rgba_is_a_2_to_1_opaque_thumbnail() {
        let res = 16;
        let mut f = HeightField::new(res, 4);
        for face in Face::ALL {
            for y in 0..res {
                for x in 0..res {
                    let d = crate::planet::cube::dir_from_texel(face, x as i32, y as i32, res);
                    let h = if d.y > 0.0 { 800.0 } else { -2500.0 };
                    f.face_mut(face)
                        .set(x as i32, y as i32, HeightRange::DEFAULT.to_u16(h));
                }
            }
        }
        let rgba = preview_rgba(
            &f,
            64,
            0.0,
            6_371_000.0,
            &crate::planet::palette::HypsometricScheme::default(),
        );
        assert_eq!(rgba.len(), 64 * 32 * 4);
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
        // 北半球中低纬行是陆地色（绿 > 蓝），南半球中纬行是海洋色（蓝 > 绿）。
        let row = 64 * 4;
        let top = &rgba[12 * row..12 * row + 4];
        let bottom = &rgba[22 * row..22 * row + 4];
        assert!(top[1] > top[2], "北半球陆地行应为绿色调: {top:?}");
        assert!(bottom[2] > bottom[1], "南半球海洋行应为蓝色调: {bottom:?}");
    }

    #[test]
    fn uv_round_trip_matches_cube_selection() {
        // 烘焙与 cube 面选择必须落在同一个方向上（防止 180° 经线差一个符号）
        for u in [0.0, 0.1, 0.49, 0.5, 0.51, 0.9] {
            for v in [0.05, 0.5, 0.95] {
                let d = dir_from_equirect(u, v);
                let (u2, v2) = equirect_uv_from_dir(d);
                let back = dir_from_equirect(u2, v2);
                assert!((back - d).length() < 1e-4, "u={u} v={v}");
            }
        }
    }
}
