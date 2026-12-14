//! 贴图导出（适配层）。
//!
//! 输出刻意保持最小：**最多两个 PNG**，都能直接拖进 Blender / UE / Unity。
//!
//! | 文件 | 格式 | 说明 |
//! |---|---|---|
//! | `planet_<seed>_<w>x<h>.png` | RGB8 (sRGB) | 2:1 彩色经纬图，无光照 |
//! | `planet_<seed>_<w>x<h>_height16.png` | 16-bit 灰度 | 2:1 高度经纬图，单位米（相对海平面） |
//!
//! 高度图的量化量与编辑器内部一致：`u16 = (米 - (-11000)) / 20000 * 65535`，
//! 即 `-11000 m .. +9000 m`。法线、水遮罩、立方图六面都能由高度图推导，
//! 不再单独导出——用户拿到的是「一两张能用的图」，而不是十几个中间文件。
//!
//! # 为什么在 CPU 上烘焙
//!
//! 8192×4096 共 3355 万像素，`rayon` 按行并行约 0.2 秒级；而 GPU 路线要额外
//! 写一个 compute pipeline、上传高度纹理、再把 100 MB 读回来，收益抵不上复杂度。
//! 导出是低频操作，不占用渲染帧预算。
//!
//! 这一层只依赖领域层与 `image`，不碰 wgpu/egui（架构测试会检查）。

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use crate::planet::bake::{self, ExportPreset};
use crate::planet::equirect::EquirectGrid;
use crate::planet::height::HeightField;
use crate::planet::material;

/// 一次导出的全部参数。
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// 经纬图宽度（高度取一半）。建议 2048 / 4096 / 8192 / 16384。
    pub width: u32,
    pub preset: ExportPreset,
    pub planet_radius_m: f32,
    pub sea_level_m: f32,
    pub seed: u32,
    pub out_dir: PathBuf,
}

/// 导出结果，供状态栏与日志展示。
#[derive(Clone, Debug)]
pub struct ExportReport {
    pub dir: PathBuf,
    /// 文件名 + 字节数。
    pub files: Vec<(String, u64)>,
    pub grid: (u32, u32),
    pub total_ms: f32,
    pub bake_ms: f32,
}

impl ExportReport {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|(_, b)| *b).sum()
    }
}

/// 执行导出。失败时返回一句可显示给用户的中文原因。
pub fn export(field: &HeightField, opts: &ExportOptions) -> Result<ExportReport, String> {
    let started = Instant::now();
    let grid = EquirectGrid::from_width(opts.width.max(2));
    let (w, h) = grid.size();

    std::fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("无法创建导出目录 {}: {e}", opts.out_dir.display()))?;

    let mut files: Vec<(String, u64)> = Vec::new();
    let bake_started = Instant::now();

    // --- 1. 经纬高度网格 + 彩色图（彩色图也从高度派生坡度）---
    let heights = bake::bake_heights(field, grid);
    let albedo = bake_albedo(grid, &heights, opts);
    let bake_ms = bake_started.elapsed().as_secs_f32() * 1000.0;

    // --- 2. 16-bit 高度图（可选）---
    if opts.preset.writes_height() {
        let quantized = bake::quantize(&heights, field.range());
        let name = format!("planet_{}_{w}x{h}_height16.png", opts.seed);
        write_png(
            &opts.out_dir.join(&name),
            w,
            h,
            bytemuck::cast_slice(&quantized),
            image::ExtendedColorType::L16,
        )?;
        files.push((name.clone(), file_len(&opts.out_dir, &name)?));
    }

    // --- 3. 彩色经纬图 ---
    let name = format!("planet_{}_{w}x{h}.png", opts.seed);
    write_png(
        &opts.out_dir.join(&name),
        w,
        h,
        &albedo,
        image::ExtendedColorType::Rgb8,
    )?;
    files.push((name.clone(), file_len(&opts.out_dir, &name)?));

    let report = ExportReport {
        dir: opts.out_dir.clone(),
        files,
        grid: (w, h),
        total_ms: started.elapsed().as_secs_f32() * 1000.0,
        bake_ms,
    };
    println!(
        "[export] {}×{}，{} 个文件 / {:.1} MB，用时 {:.0} ms（烘焙 {bake_ms:.0} ms）→ {}",
        w,
        h,
        report.files.len(),
        report.total_bytes() as f32 / (1024.0 * 1024.0),
        report.total_ms,
        opts.out_dir.display()
    );
    Ok(report)
}

fn file_len(dir: &Path, name: &str) -> Result<u64, String> {
    std::fs::metadata(dir.join(name))
        .map(|m| m.len())
        .map_err(|e| format!("读取 {name} 大小失败: {e}"))
}

/// 逐行烘焙彩色经纬图（RGB8 sRGB）。
///
/// 颜色只依赖高度、坡度和纬度，所以先由高度网格求法线/坡度，再查调色板。
fn bake_albedo(grid: EquirectGrid, heights: &[f32], opts: &ExportOptions) -> Vec<u8> {
    let w = grid.width as usize;
    let mut out = vec![0u8; w * grid.height as usize * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let xi = x as u32;
            let yi = y as u32;
            let dir = grid.dir_at(xi, yi);
            let n = bake::normal_at(heights, grid, xi, yi, opts.planet_radius_m);
            let slope = bake::slope01(n, dir);
            let height_m = heights[y * w + x];
            let c = material::albedo(height_m, opts.sea_level_m, slope, dir);
            row[x * 3..x * 3 + 3].copy_from_slice(&material::to_rgb8(c));
        }
    });
    out
}

fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    data: &[u8],
    color: image::ExtendedColorType,
) -> Result<(), String> {
    use image::ImageEncoder;

    let file = File::create(path).map_err(|e| format!("创建 {} 失败: {e}", path.display()))?;
    let writer = BufWriter::new(file);
    let encoder = image::codecs::png::PngEncoder::new_with_quality(
        writer,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    );
    encoder
        .write_image(data, width, height, color)
        .map_err(|e| format!("编码 {} 失败: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::cube::Face;
    use crate::planet::height::HeightRange;
    use image::GenericImageView;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const R: f32 = 6_371_000.0;

    /// 造一个小星球：北半球抬高，赤道附近挖一个海盆。
    fn demo_field(res: u32) -> HeightField {
        let mut f = HeightField::new(res, 4);
        for face in Face::ALL {
            for y in 0..res {
                for x in 0..res {
                    let d = crate::planet::cube::dir_from_texel(face, x as i32, y as i32, res);
                    let h = if d.y > 0.2 {
                        2000.0 * d.y
                    } else if d.y.abs() < 0.1 {
                        -3000.0
                    } else {
                        300.0
                    };
                    f.face_mut(face)
                        .set(x as i32, y as i32, HeightRange::DEFAULT.to_u16(h));
                }
            }
        }
        f
    }

    fn temp_dir() -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fpe-export-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn options(dir: PathBuf, preset: ExportPreset, width: u32) -> ExportOptions {
        ExportOptions {
            width,
            preset,
            planet_radius_m: R,
            sea_level_m: 0.0,
            seed: 7,
            out_dir: dir,
        }
    }

    #[test]
    fn albedo_preset_writes_exactly_one_png() {
        let field = demo_field(16);
        let dir = temp_dir();
        let report = export(&field, &options(dir.clone(), ExportPreset::Albedo, 32)).unwrap();

        assert_eq!(report.grid, (32, 16));
        assert_eq!(report.files.len(), 1, "默认导出必须只有一个文件");
        assert_eq!(report.files[0].0, "planet_7_32x16.png");

        let img = image::open(dir.join("planet_7_32x16.png")).unwrap();
        assert_eq!(img.dimensions(), (32, 16));
        assert_eq!(img.color(), image::ColorType::Rgb8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn albedo_height_preset_writes_two_pngs() {
        let field = demo_field(16);
        let dir = temp_dir();
        let report = export(
            &field,
            &options(dir.clone(), ExportPreset::AlbedoHeight, 32),
        )
        .unwrap();

        assert_eq!(report.files.len(), 2);
        let names: Vec<&str> = report.files.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"planet_7_32x16.png"));
        assert!(names.contains(&"planet_7_32x16_height16.png"));

        let height = image::open(dir.join("planet_7_32x16_height16.png")).unwrap();
        assert_eq!(height.color(), image::ColorType::L16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn height_values_match_the_cpu_field() {
        let field = demo_field(32);
        let dir = temp_dir();
        export(
            &field,
            &options(dir.clone(), ExportPreset::AlbedoHeight, 64),
        )
        .unwrap();

        let img = image::open(dir.join("planet_7_64x32_height16.png")).unwrap();
        // `DynamicImage::get_pixel` 会把 L16 转成 Rgba8（值约除以 257），
        // 必须显式取 16-bit 视图，否则测的不是文件里的原始量化值。
        let img = img.to_luma16();
        let g = EquirectGrid::new(64, 32);
        let range = field.range();
        let mut max_err = 0.0f32;
        let mut worst = (0u32, 0u32, 0u16, 0u16);
        for y in 0..32 {
            for x in 0..64 {
                let q_expect = range.to_u16(field.height_m(g.dir_at(x, y)));
                let expect = range.to_meters(q_expect);
                let q_got = img.get_pixel(x, y).0[0];
                let got = range.to_meters(q_got);
                if (expect - got).abs() > max_err {
                    max_err = (expect - got).abs();
                    worst = (x, y, q_expect, q_got);
                }
            }
        }
        assert!(
            max_err <= range.step_m(),
            "最大误差 {max_err} m，最差点 {worst:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn albedo_marks_oceans_and_land() {
        let field = demo_field(32);
        let dir = temp_dir();
        export(&field, &options(dir.clone(), ExportPreset::Albedo, 64)).unwrap();

        let img = image::open(dir.join("planet_7_64x32.png"))
            .unwrap()
            .to_rgb8();
        // 赤道（图像中部）是海盆：蓝明显多于红。
        let sea = img.get_pixel(32, 16).0;
        assert!(sea[2] as u32 > sea[0] as u32 * 2, "赤道应为偏蓝的海：{sea:?}");
        // 中纬度是陆地：绿多于蓝（极地会因雪线变白，不能拿 y=1 断言）。
        let land = img.get_pixel(32, 10).0;
        assert!(land[1] > land[2], "中纬度应为偏绿的陆地：{land:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exported_albedo_has_no_longitude_seam() {
        // 经纬图左右两列在球面上相邻。逐行比较接缝跨度与普通相邻列，
        // 若方向映射写错（例如经度差一个符号），接缝会出现一列突兀的色带。
        let field = demo_field(64);
        let dir = temp_dir();
        export(&field, &options(dir.clone(), ExportPreset::Albedo, 256)).unwrap();

        let img = image::open(dir.join("planet_7_256x128.png"))
            .unwrap()
            .to_rgb8();
        let w = 256u32;
        let dist = |a: [u8; 3], b: [u8; 3]| -> u32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs())
                .sum()
        };
        for y in 0..128u32 {
            let seam = dist(img.get_pixel(0, y).0, img.get_pixel(w - 1, y).0);
            let inside = dist(img.get_pixel(0, y).0, img.get_pixel(1, y).0);
            assert!(
                seam <= inside * 3 + 12,
                "第 {y} 行接缝色差 {seam}（内部相邻 {inside}）"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_is_reproducible() {
        let field = demo_field(16);
        let a = temp_dir();
        let b = temp_dir();
        let ra = export(&field, &options(a.clone(), ExportPreset::AlbedoHeight, 32)).unwrap();
        let rb = export(&field, &options(b.clone(), ExportPreset::AlbedoHeight, 32)).unwrap();
        assert_eq!(ra.files.len(), rb.files.len());
        for ((na, ba), (nb, bb)) in ra.files.iter().zip(rb.files.iter()) {
            assert_eq!(na, nb);
            assert_eq!(ba, bb, "{na} 两次导出大小不同");
        }
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    #[test]
    #[ignore = "手动基准：cargo test --lib export::tests::benchmark -- --ignored --nocapture"]
    fn benchmark_8192_export() {
        let res = 8192u32;
        let field = HeightField::new(res, 4);
        let dir = temp_dir();
        let started = Instant::now();
        let report = export(
            &field,
            &options(dir.clone(), ExportPreset::AlbedoHeight, res),
        )
        .unwrap();
        println!(
            "benchmark: 8192²×6 导出 {:.2} s（烘焙 {:.0} ms），{} 个文件 / {:.1} MB",
            started.elapsed().as_secs_f32(),
            report.bake_ms,
            report.files.len(),
            report.total_bytes() as f64 / (1024.0 * 1024.0),
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
