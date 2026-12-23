//! GPU 会话：一个窗口 + 一块交换链 + 一个渲染器的全部生命周期。
//!
//! 这是**适配层**：把领域层的 `gen` / `render` 接到 wgpu 与 egui 上。
//! 它不知道输入事件怎么来（那是 `app::App` 的职责），只负责"画一帧"。

use std::sync::{mpsc, Arc};
use std::time::Instant;

use crate::app::editor::{Editor, ExportSummary, ViewMode};
use crate::edit::apply::{apply_dab_recorded, DabStrength, StrokeCtx, NO_DIRTY};
use crate::edit::brush::stroke_dabs;
use crate::edit::layers::apply_layers;
use crate::edit::region::apply_region;
use crate::edit::river::apply_rivers;
use crate::edit::undo::StrokeRecorder;
use crate::export::{self, ExportOptions, ExportReport};
use crate::gen::hydrology::RiverNetwork;
use crate::gen::layers::{sample_weight_grid, weight_grid, MaskSource};
use crate::gen::pipeline;
use crate::i18n::Lang;
use crate::planet::cube::{dir_from_texel, Face};
use crate::planet::height::{DirtyRect, HeightField, HeightRange};
use crate::planet::mask::{RasterMask, DEFAULT_PAINTED_RES};
use crate::planet::pick::{self, Ray, Relief, SurfaceHit};
use crate::planet::region::{CameraView, RegionMask};
use crate::render::camera::OrbitCamera;
use crate::render::cursor::CursorRenderer;
use crate::render::planet_renderer::PlanetRenderer;
use crate::render::terrain_gen::TerrainGen;
use crate::ui;

use glam::Vec3;
use winit::window::Window;

/// 一次按住左键拖动所产生的编辑状态。
struct ActiveStroke {
    /// 整笔不变的目标高度/起点方向等。
    ctx: StrokeCtx,
    /// 落笔前的 tile 快照，松手后入撤销栈。
    recorder: StrokeRecorder,
    /// 上一个 dab 的方向：下一帧从这里沿大圆补间到新位置。
    last_dir: Vec3,
}

/// 一次区域框选拖拽（物理像素坐标：x 向右、y 向下）。
#[derive(Clone, Copy, Debug)]
struct RegionDrag {
    start_px: (f32, f32),
    current_px: (f32, f32),
}

/// 平滑/压平/坡度每秒的插值速率（与帧率无关）。
const MIX_PER_SECOND: f32 = 8.0;

/// 单帧允许的最大时间步。切回窗口时会出现几百毫秒的空档，
/// 不夹住的话一笔就能抬升几百米。
const MAX_STEP_SECONDS: f32 = 0.05;

/// 一次 dab 的作用量：把「每秒」强度按时间步摊到本次 dab 上。
///
/// 抬升/降低/峡谷用米/秒；平滑/压平/坡度用归一化/秒，
/// 这样同一个滑块在任何帧率下手感都一致。
fn dab_strength(tool: crate::edit::Tool, strength_per_second: f32, dt: f32) -> DabStrength {
    match tool {
        crate::edit::Tool::Smooth
        | crate::edit::Tool::Flatten
        | crate::edit::Tool::Slope
        | crate::edit::Tool::Terrace => DabStrength {
            meters: 0.0,
            mix: (MIX_PER_SECOND * dt).clamp(0.0, 1.0),
        },
        _ => DabStrength {
            meters: strength_per_second * dt,
            mix: 0.0,
        },
    }
}

/// 绑定到某个窗口的全部 GPU 资源与 egui 状态。
pub struct Session {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    pub camera: OrbitCamera,
    pub planet: PlanetRenderer,
    /// GPU 地形生成器。设备创建失败时为 `None`，此时走 CPU 回退。
    terrain_gen: Option<TerrainGen>,
    /// 上次显示光标的位置（物理像素）。窗口坐标 → 射线要用它。
    cursor_px: Option<(f32, f32)>,
    /// 当前命中的地表点；`None` 表示鼠标没落在星球上。
    hover: Option<SurfaceHit>,
    /// 逐点贴地的笔刷圆环。
    cursor: CursorRenderer,
    /// CPU 权威高度场：拾取、光标贴地、后续笔刷编辑都读它。
    ///
    /// 用 `Arc` 是为了让导出线程持有一份只读快照：导出期间不复制 800 MB，
    /// 也不加锁——主线程只是**禁止编辑**，读取（拾取/光标）仍然并发安全。
    heights: Arc<HeightField>,
    /// 右上角小地图纹理（2:1 彩色经纬缩略图，每次生成后刷新）。
    minimap: Option<egui::TextureHandle>,
    /// 地图模式的 2:1 经纬图纹理（CPU 烘焙，带分层设色与可选蒙版叠加）。
    map_tex: Option<egui::TextureHandle>,
    /// 上次烘焙地图纹理的时刻（刷地形时限频重烘）。
    map_last_bake: Option<Instant>,
    /// 当前地形的河网矢量（§4.6：独立于高度图保存，导出时烧进彩色贴图）。
    rivers: RiverNetwork,
    /// 正在运行的导出任务；`None` 表示没有导出。
    export_rx: Option<mpsc::Receiver<(Arc<HeightField>, Result<ExportReport, String>)>>,
    /// 左键是否按住（按住 = 正在刷地形）。
    painting: bool,
    /// 当前笔画；`None` 表示没有进行中的拖动。
    stroke: Option<ActiveStroke>,
    /// 正在进行中的区域框选拖拽；`None` 表示没有在框选。
    region_drag: Option<RegionDrag>,
    /// 蒙版绘制上一帧的球面方向（沿大圆补间）。
    mask_last_dir: Option<Vec3>,
    /// 自动化截图用的「自动按住左键」截止时刻（仅 debug 构建）。
    #[cfg(debug_assertions)]
    demo_paint_until: Option<Instant>,
    /// 自动化截图用的「松手后自动撤销」时刻（仅 debug 构建）。
    #[cfg(debug_assertions)]
    demo_undo_at: Option<Instant>,
    /// 上一帧结束时刻，用于帧时间统计。
    last_frame_at: Option<Instant>,
}

impl Session {
    /// 创建窗口上的 GPU 会话。
    pub fn new(window: Arc<Window>, egui_ctx: egui::Context, editor: &mut Editor) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let surface = instance
            .create_surface(window.clone())
            .expect("创建渲染表面失败");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("找不到可用的 GPU 适配器");

        let info = adapter.get_info();
        println!(
            "[gpu] {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );

        // R32Float 默认不可线性过滤，必须显式请求该特性。
        let available = adapter.features();
        let float_filterable = wgpu::Features::FLOAT32_FILTERABLE;
        if !available.contains(float_filterable) {
            panic!("GPU 不支持 FLOAT32_FILTERABLE，无法对浮点高度图做线性过滤");
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("planet-device"),
            required_features: float_filterable,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .expect("创建 GPU 设备失败");

        let config = surface
            .get_default_config(&adapter, width, height)
            .expect("表面不支持任何可用配置");
        surface.configure(&device, &config);

        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let egui_renderer =
            egui_wgpu::Renderer::new(&device, config.format, egui_wgpu::RendererOptions::default());

        let planet = PlanetRenderer::new(&device, config.format, width, height);
        let terrain_gen = TerrainGen::new(&device);
        let cursor_renderer = CursorRenderer::new(&device, config.format);

        let mut camera = OrbitCamera::default();
        camera.planet_radius = editor.planet_radius_m;
        camera.distance = editor.planet_radius_m * 2.2;
        camera.viewport_h = height as f32;

        let mut session = Self {
            window,            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_state,
            egui_renderer,
            camera,
            planet,
            terrain_gen: Some(terrain_gen),
            cursor_px: None,
            hover: None,
            cursor: cursor_renderer,
            heights: Arc::new(HeightField::with_range(
                editor.display_res,
                crate::DEFAULT_HALO,
                HeightRange::DEFAULT,
            )),
            minimap: None,
            map_tex: None,
            map_last_bake: None,
            rivers: RiverNetwork::default(),
            export_rx: None,
            painting: false,
            stroke: None,
            region_drag: None,
            mask_last_dir: None,
            #[cfg(debug_assertions)]
            demo_paint_until: demo_paint_deadlines().0,
            #[cfg(debug_assertions)]
            demo_undo_at: demo_paint_deadlines().1,
            last_frame_at: None,
        };

        // 初始地形：走同一条 regenerate 路径（GPU 优先，失败自动回退 CPU）。
        session.regenerate(editor);

        session
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    /// 把 winit 事件先给 egui；返回值表示事件是否已被界面消费。
    pub fn on_window_event(&mut self, event: &winit::event::WindowEvent) -> bool {
        self.egui_state.on_window_event(&self.window, event).consumed
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        // 拖动灵敏度按视口高度换算，窗口一变就要更新。
        self.camera.viewport_h = height as f32;
        self.surface.configure(&self.device, &self.config);
        self.planet.resize(&self.device, width, height);
    }

    /// 消费编辑器的"待重新生成"标记：跑 M6 生成管线
    /// （基础合成 → 侵蚀 → 水文/河网 → 河流 U 形下切 → 气候 → 显示分辨率）。
    ///
    /// GPU 只在「显示分辨率 ≤ 2048 且开关打开」时负责第一步基础合成；
    /// 生成**地形**（第一步：基础合成 → 坡面侵蚀 → 气候 → 显示分辨率，不含河流下切）。
    ///
    /// GPU 只在「显示分辨率 ≤ 2048 且开关打开」时负责第一步基础合成；
    /// 侵蚀、气候固定走 CPU + rayon（见 `gen::pipeline`）。
    /// 河流由独立的 [`Session::run_rivers`] 触发，两步各自撤销。
    pub fn regenerate(&mut self, editor: &mut Editor) {
        // 导出线程正拿着旧高度场的只读快照：此时替换/编辑会踩到它。
        // 界面已经禁用了生成按钮，这里再兜一层。
        if self.export_rx.is_some() {
            return;
        }
        let res = editor.display_res.max(2);
        let core_res = res.min(pipeline::MAX_CORE_RES);
        let params = editor.terrain_params();
        let started = Instant::now();

        // 新地形与旧的撤销快照无关：撤销回一张「拼了一半」的图毫无意义。
        self.stroke = None;
        self.painting = false;
        editor.undo.clear();

        let device = &self.device;
        let queue = &self.queue;
        self.planet.ensure_height(device, res);

        // CPU 权威高度场跟着分辨率走（拾取与后续笔刷都读它）
        if self.heights.res() != res {
            self.heights = Arc::new(HeightField::with_range(
                res,
                crate::DEFAULT_HALO,
                HeightRange::DEFAULT,
            ));
        }

        // GPU 基础合成：必须直接写进与生成分辨率同尺寸的渲染纹理并读回，
        // 所以只在 res == core_res（≤ 2048）时可用；更高显示分辨率走 CPU 合成再升采样。
        let gpu_ready = res == core_res
            && editor.use_gpu
            && self.terrain_gen.as_ref().is_some_and(|g| g.supports(core_res));
        let base = if gpu_ready {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain-gen-encoder"),
            });
            self.terrain_gen
                .as_mut()
                .expect("gpu_ready 为真时必然存在生成器")
                .generate(
                    device,
                    queue,
                    &mut encoder,
                    self.planet.height_texture(),
                    core_res,
                    &params,
                );
            queue.submit(Some(encoder.finish()));
            // 等 GPU 真正写完再读回：后续侵蚀/水文在 CPU 上要用这份基础高度。
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            Some(self.readback_heights(core_res))
        } else {
            None
        };

        let generated = match base {
            Some(base) => pipeline::generate_terrain_from_base(res, base, &params),
            None => pipeline::generate_terrain(res, &params),
        };

        // CPU 权威高度场 + 渲染纹理都换成管线最终结果（侵蚀/升采样之后，未刻河）。
        Arc::get_mut(&mut self.heights)
            .expect("导出期间已禁止 regenerate，Arc 应当独占")
            .set_all_meters(&generated.faces);
        self.planet.upload(device, queue, res, &generated.faces);

        self.update_minimap(editor);
        self.rivers = generated.rivers;
        editor.gen_on_gpu = gpu_ready;
        editor.river_edges = self.rivers.edges.len();
        editor.gen_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
        editor.mask_view_dirty = true;

        let t = generated.timings;
        println!(
            "[gen] 地形 显示 {}² × 6 / 生成 {}² 用时 {:.1} ms（{}；基础 {:.0} / 侵蚀 {:.0} / 气候 {:.0} / 升采样 {:.0} ms；未含河流，河网 0 边）",
            res,
            core_res,
            editor.gen_ms.unwrap(),
            if gpu_ready { "GPU 基础 + CPU 管线" } else { "CPU" },
            t.base_ms,
            t.erosion_ms,
            t.climate_ms,
            t.upsample_ms,
        );
    }

    /// 用当前 CPU 权威高度场刷新右上角小地图纹理（2:1 彩色缩略图）。
    fn update_minimap(&mut self, editor: &Editor) {
        const MAP_W: u32 = 384;
        const MAP_H: u32 = MAP_W / 2;
        let rgba = crate::planet::bake::preview_rgba(
            &self.heights,
            MAP_W,
            editor.sea_level_m,
            editor.planet_radius_m,
            &editor.palette,
        );
        let image = egui::ColorImage::from_rgba_unmultiplied([MAP_W as usize, MAP_H as usize], &rgba);
        match &mut self.minimap {
            Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.minimap = Some(self.egui_ctx.load_texture(
                    "minimap",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
    }

    /// 烘焙地图模式的 2:1 经纬纹理：分层设色 +（可选）当前选中图层的蒙版权重叠加。
    fn update_map_texture(&mut self, editor: &Editor, width: u32) {
        let started = Instant::now();
        let width = width.max(64);
        let mut rgba = crate::planet::bake::preview_rgba(
            &self.heights,
            width,
            editor.sea_level_m,
            editor.planet_radius_m,
            &editor.palette,
        );
        let mut overlay_ms = 0.0f32;
        if editor.map_show_mask {
            if let Some(layer) = editor.layers.selected() {
                let ostarted = Instant::now();
                // 蒙版权重在 256²/面 的粗网格上求，再按方向双线性采样到地图像素。
                const W_RES: u32 = 256;
                let wr = W_RES as usize;
                let faces: Vec<Vec<f32>> = Face::ALL
                    .iter()
                    .map(|&face| {
                        let mut data = vec![0.0f32; wr * wr];
                        for y in 0..W_RES {
                            for x in 0..W_RES {
                                let d = dir_from_texel(face, x as i32, y as i32, W_RES);
                                data[y as usize * wr + x as usize] = self.heights.height_m(d);
                            }
                        }
                        data
                    })
                    .collect();
                let weights = weight_grid(
                    layer,
                    &faces,
                    W_RES,
                    editor.planet_radius_m,
                    editor.sea_level_m,
                    editor.selection.as_ref(),
                );
                let grid = crate::planet::equirect::EquirectGrid::from_width(width);
                let w = width as usize;
                let h = (width / 2) as usize;
                use rayon::prelude::*;
                rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
                    for x in 0..w {
                        let dir = grid.dir_at(x as u32, y as u32);
                        let wt = sample_weight_grid(&weights, W_RES, dir);
                        if wt > 0.004 {
                            let a = (wt * 0.55).clamp(0.0, 0.75);
                            let p = &mut row[x * 4..x * 4 + 4];
                            // 橙色热力叠加：与蒙版模式同一套视觉语言。
                            let tint = [255.0, 190.0, 90.0];
                            p[0] = (p[0] as f32 * (1.0 - a) + tint[0] * a).min(255.0) as u8;
                            p[1] = (p[1] as f32 * (1.0 - a) + tint[1] * a).min(255.0) as u8;
                            p[2] = (p[2] as f32 * (1.0 - a) + tint[2] * a).min(255.0) as u8;
                        }
                    }
                });
                let _ = h;
                overlay_ms = ostarted.elapsed().as_secs_f32() * 1000.0;
            }
        }
        let h = (width / 2) as usize;
        let image = egui::ColorImage::from_rgba_unmultiplied([width as usize, h], &rgba);
        match &mut self.map_tex {
            Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.map_tex = Some(self.egui_ctx.load_texture(
                    "map_view",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        println!(
            "[map] 烘焙 {}×{} 经纬图 / 用时 {:.1} ms（蒙版叠加 {:.1} ms）",
            width,
            width / 2,
            started.elapsed().as_secs_f32() * 1000.0,
            overlay_ms,
        );
    }

    /// 地图模式：把光标位置换算成球面方向与海拔（与星球模式的射线拾取对应）。
    fn map_hover(&self, editor: &Editor) -> Option<SurfaceHit> {
        let (x, y) = self.cursor_px?;
        let vp = editor.map_viewport_px;
        if !(vp[2] > vp[0] && vp[3] > vp[1]) {
            return None;
        }
        let dir = editor.map_view.dir_from_px(vp, x, y)?;
        let h = self.heights.height_m(dir);
        let point = dir * (editor.planet_radius_m + h);
        Some(SurfaceHit {
            dir,
            point,
            height_m: h,
            t: 0.0,
        })
    }

    /// 地图模式：右键/中键拖动平移地图。
    pub fn pan_map(&mut self, editor: &mut Editor, dx: f32, dy: f32) {
        let vp = editor.map_viewport_px;
        if !(vp[2] > vp[0] && vp[3] > vp[1]) {
            return;
        }
        editor.map_view.pan_px(vp, dx, dy);
        self.egui_ctx.request_repaint();
    }

    /// 地图模式：滚轮以光标为焦点缩放地图（`delta` 与相机缩放同一量纲）。
    pub fn zoom_map(&mut self, editor: &mut Editor, delta: f32) {
        let vp = editor.map_viewport_px;
        if !(vp[2] > vp[0] && vp[3] > vp[1]) {
            return;
        }
        let factor = (delta * 0.6).exp();
        let (px, py) = self.cursor_px.unwrap_or((
            0.5 * (vp[0] + vp[2]),
            0.5 * (vp[1] + vp[3]),
        ));
        editor.map_view.zoom_at(vp, factor, px, py);
        self.egui_ctx.request_repaint();
    }

    /// 把高度纹理读回 CPU（六个面，米）。
    ///
    /// `copy_texture_to_buffer` 要求每行 256 字节对齐，所以按需填充行尾。
    fn readback_heights(&self, res: u32) -> Vec<Vec<f32>> {
        let row_bytes = res as usize * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let layer_bytes = padded_row * res as usize;
        let total = layer_bytes * 6;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("height-readback"),
            size: total as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("height-readback-encoder"),
            });
        for layer in 0..6u32 {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: self.planet.height_texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: (layer as usize * layer_bytes) as u64,
                        bytes_per_row: Some(padded_row as u32),
                        rows_per_image: Some(res),
                    },
                },
                wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = Vec::with_capacity(6);
        {
            let data = slice
                .get_mapped_range()
                .expect("高度回读缓冲映射失败");
            for layer in 0..6usize {
                let base = layer * layer_bytes;
                let mut face = Vec::with_capacity(res as usize * res as usize);
                for row in 0..res as usize {
                    let start = base + row * padded_row;
                    let row_data: &[f32] =
                        bytemuck::cast_slice(&data[start..start + row_bytes]);
                    face.extend_from_slice(row_data);
                }
                out.push(face);
            }
        }
        staging.unmap();
        out
    }

    /// 记录鼠标位置（物理像素）；下一帧重新拾取。
    pub fn set_cursor(&mut self, x: f32, y: f32) {
        self.cursor_px = Some((x, y));
    }

    /// 鼠标离开窗口 / 移到界面上：隐藏光标并丢弃命中。
    pub fn clear_cursor(&mut self) {
        self.cursor_px = None;
        self.hover = None;
        self.cursor.clear();
    }

    /// 左键按下：开始（或继续）一笔。实际的 dab 由渲染循环按帧施加。
    pub fn begin_stroke(&mut self) {
        self.painting = true;
    }

    /// 左键抬起：结束这一笔，下一帧把它整体写入撤销栈。
    pub fn end_stroke(&mut self) {
        self.painting = false;
    }

    /// 是否正在用左键拖拽框选区域。
    pub fn is_region_dragging(&self) -> bool {
        self.region_drag.is_some()
    }

    /// 当前相机参数快照（贴到球面选区上，之后转动相机也不会改变已定选区）。
    fn region_camera_view(&self) -> CameraView {
        let w = self.config.width.max(1) as f32;
        let h = self.config.height.max(1) as f32;
        let aspect = w / h;
        let forward = self.camera.forward();
        let up = self.camera.up();
        let right = forward.cross(up).normalize_or_zero();
        let tan_y = (self.camera.fov_y() * 0.5).tan();
        CameraView {
            eye: self.camera.eye(),
            right,
            up,
            forward,
            tan_x: tan_y * aspect,
            tan_y,
            radius_m: self.camera.planet_radius.max(1e-3),
        }
    }

    /// 左键按下：开始框选区域。以当前光标位置为起点。
    pub fn begin_region_drag(&mut self) {
        if self.export_rx.is_some() {
            return;
        }
        let Some((x, y)) = self.cursor_px else {
            return;
        };
        self.region_drag = Some(RegionDrag {
            start_px: (x, y),
            current_px: (x, y),
        });
    }

    /// 拖拽中：更新矩形终点。
    pub fn update_region_drag(&mut self, x: f32, y: f32) {
        if let Some(drag) = &mut self.region_drag {
            drag.current_px = (x, y);
        }
    }

    /// 右键 / Esc：取消正在进行的框选拖拽（已确定并保留的选区不受影响）。
    pub fn cancel_region_drag(&mut self) {
        self.region_drag = None;
    }

    /// 左键抬起：结束框选，把屏幕矩形构造成锚定球面的 `RegionMask`。
    pub fn end_region_drag(&mut self, editor: &mut Editor, lang: &Lang) {
        let Some(drag) = self.region_drag.take() else {
            return;
        };
        let (sx, sy) = drag.start_px;
        let (cx, cy) = drag.current_px;
        let min_x = sx.min(cx);
        let max_x = sx.max(cx);
        let min_y = sy.min(cy);
        let max_y = sy.max(cy);
        if (max_x - min_x) < crate::planet::region::MIN_PIXELS
            || (max_y - min_y) < crate::planet::region::MIN_PIXELS
        {
            editor.region_notice = Some((false, lang.t("region.too_small").to_string()));
            return;
        }
        let mask = if editor.view_mode == ViewMode::Map {
            let vp = editor.map_viewport_px;
            let a = editor.map_view.uv_from_px(vp, min_x, min_y);
            let b = editor.map_view.uv_from_px(vp, max_x, max_y);
            let u0 = a[0].clamp(0.0, 1.0);
            let v0 = a[1].clamp(0.0, 1.0);
            let u1 = b[0].clamp(0.0, 1.0);
            let v1 = b[1].clamp(0.0, 1.0);
            if u1 - u0 > 0.5 {
                editor.region_notice = Some((false, lang.t("region.too_wide").to_string()));
                return;
            }
            RegionMask::from_equirect_rect(u0, v0, u1, v1)
        } else {
            let w = self.config.width.max(1) as f32;
            let h = self.config.height.max(1) as f32;
            let x0 = 2.0 * min_x / w - 1.0;
            let x1 = 2.0 * max_x / w - 1.0;
            // NDC 的 y 向上：屏幕上方对应 y1，下方对应 y0。
            let y0 = 1.0 - 2.0 * max_y / h;
            let y1 = 1.0 - 2.0 * min_y / h;
            RegionMask::from_screen_rect(self.region_camera_view(), [x0, y0, x1, y1])
        };
        match mask {
            Some(mask) => {
                editor.selection = Some(mask);
                editor.region_notice = None;
                editor.mask_view_dirty = true;
                if editor
                    .layers
                    .layers
                    .iter()
                    .any(|l| l.mask.source == MaskSource::Selection)
                {
                    editor.layers.mark_dirty();
                }
            }
            None => {
                editor.region_notice = Some((false, lang.t("region.no_surface").to_string()));
            }
        }
        self.egui_ctx.request_repaint();
    }

    /// 执行一次区域生成：只改选区内高度场、平滑融合边界，并作为一步撤销记录。
    fn run_region(&mut self, editor: &mut Editor, lang: &Lang) {
        editor.region_requested = false;
        let Some(mask) = editor.selection.clone() else {
            editor.region_notice = Some((false, lang.t("region.no_selection").to_string()));
            return;
        };
        if self.export_rx.is_some() || editor.export_running {
            editor.region_notice = Some((false, lang.t("region.busy").to_string()));
            return;
        }
        let params = editor.region_params;
        let radius_m = editor.planet_radius_m;
        let started = Instant::now();
        let Some(field) = Arc::get_mut(&mut self.heights) else {
            editor.region_notice = Some((false, lang.t("region.busy").to_string()));
            return;
        };
        let mut recorder = StrokeRecorder::new();
        let applied = apply_region(field, &mask, &params, radius_m, &mut recorder);
        if applied.is_empty() {
            editor.region_notice = Some((false, lang.t("region.no_change").to_string()));
            return;
        }
        let stroke = recorder.finish();
        editor.undo.record(stroke);

        // 选区内的旧河网与新地形不再对应：删除选区内节点及相连河段。
        let removed_edges = self.rivers.remove_inside(&mask);
        editor.river_edges = self.rivers.edges.len();

        let rects = applied.rects;
        let touched_faces = rects.iter().filter(|r| !r.is_empty()).count();
        self.upload_rects(
            rects
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (!r.is_empty()).then_some((Face::ALL[i], *r))),
        );
        self.update_minimap(editor);
        self.verify_height_upload();
        editor.mask_view_dirty = true;

        let ms = started.elapsed().as_secs_f32() * 1000.0;
        let (w_deg, h_deg) = mask.size_deg();
        println!(
            "[region] 选区 {:.1}°×{:.1}° 改动 {} texel / {} 个面 / 过滤河段 {}（剩余 {} 边）/ 风格 {:?} 种子 {} / 用时 {:.1} ms，撤销栈 {} 步",
            w_deg,
            h_deg,
            applied.changed_texels,
            touched_faces,
            removed_edges,
            self.rivers.edges.len(),
            params.preset,
            params.seed,
            ms,
            editor.undo.len(),
        );
        editor.region_notice = Some((
            true,
            format!(
                "{} · {} texel · {:.0} ms",
                lang.t("region.ok"),
                applied.changed_texels,
                ms
            ),
        ));
        self.egui_ctx.request_repaint();
    }

    /// 执行一次河流生成（第二步）：按流量迭代下切/淤积，受基准面约束，作为一步撤销。
    fn run_rivers(&mut self, editor: &mut Editor, lang: &Lang) {
        editor.river_requested = false;
        if self.export_rx.is_some() || editor.export_running {
            editor.river_notice = Some((false, lang.t("river.busy").to_string()));
            return;
        }
        let params = editor.river_params.scaled(editor.planet_radius_m);
        let radius_m = editor.planet_radius_m;
        let sea_level_m = editor.sea_level_m;
        let started = Instant::now();
        let Some(field) = Arc::get_mut(&mut self.heights) else {
            editor.river_notice = Some((false, lang.t("river.busy").to_string()));
            return;
        };
        let mut recorder = StrokeRecorder::new();
        let applied = apply_rivers(field, &params, radius_m, sea_level_m, &mut recorder);
        if applied.is_empty() {
            editor.river_notice = Some((false, lang.t("river.no_change").to_string()));
            return;
        }
        let stroke = recorder.finish();
        editor.undo.record(stroke);
        self.rivers = applied.network;
        editor.river_edges = self.rivers.edges.len();

        let rects = applied.rects;
        let touched_faces = rects.iter().filter(|r| !r.is_empty()).count();
        self.upload_rects(
            rects
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (!r.is_empty()).then_some((Face::ALL[i], *r))),
        );
        self.update_minimap(editor);
        self.verify_height_upload();
        editor.mask_view_dirty = true;

        let ms = started.elapsed().as_secs_f32() * 1000.0;
        let max_q = self
            .rivers
            .discharge_m3s
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);
        let max_inc = self.rivers.incision_m.iter().cloned().fold(0.0f32, f32::max);
        let max_dep = self
            .rivers
            .deposition_m
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);
        println!(
            "[river] 河网 {} 节点 {} 边 / 改动 {} texel / {} 个面 / 最大流量 {:.0} m³/s / 最大下切 {:.1} m / 最大淤积 {:.1} m / 迭代 {} / 预设 {:?} / 用时 {:.1} ms（模拟 {:.1} ms），撤销栈 {} 步",
            self.rivers.node_dirs.len(),
            self.rivers.edges.len(),
            applied.changed_texels,
            touched_faces,
            max_q,
            max_inc,
            max_dep,
            params.iterations,
            editor.river_preset,
            ms,
            applied.sim_ms,
            editor.undo.len(),
        );
        editor.river_notice = Some((
            true,
            format!(
                "{} · {} texel · {:.0} ms",
                lang.t("river.ok"),
                applied.changed_texels,
                ms
            ),
        ));
        self.egui_ctx.request_repaint();
    }

    /// 执行一次图层栈模拟（界面「开启模拟」）：顺序跑所有启用图层，写回高度场并作为一步撤销。
    fn run_layers(&mut self, editor: &mut Editor, lang: &Lang) {
        editor.sim_requested = false;
        if self.export_rx.is_some() || editor.export_running {
            editor.sim_notice = Some((false, lang.t("sim.busy").to_string()));
            return;
        }
        if editor.layers.enabled_count() == 0 {
            editor.sim_notice = Some((false, lang.t("sim.no_layers").to_string()));
            return;
        }
        let radius_m = editor.planet_radius_m;
        let sea_level_m = editor.sea_level_m;
        let selection = editor.selection.clone();
        let started = Instant::now();
        let Some(field) = Arc::get_mut(&mut self.heights) else {
            editor.sim_notice = Some((false, lang.t("sim.busy").to_string()));
            return;
        };
        let mut recorder = StrokeRecorder::new();
        let applied = apply_layers(
            field,
            &editor.layers,
            radius_m,
            sea_level_m,
            selection.as_ref(),
            &mut recorder,
        );
        if applied.is_empty() {
            editor.layers.dirty = false;
            editor.mask_view_dirty = true;
            editor.sim_notice = Some((false, lang.t("sim.no_change").to_string()));
            println!(
                "[sim] 图层栈模拟无量化变化 / 用时 {:.1} ms（模拟 {:.1} ms），撤销栈 {} 步",
                started.elapsed().as_secs_f32() * 1000.0,
                applied.sim_ms,
                editor.undo.len(),
            );
            self.egui_ctx.request_repaint();
            return;
        }
        let stroke = recorder.finish();
        editor.undo.record(stroke);
        if let Some(net) = applied.network {
            self.rivers = net;
            editor.river_edges = self.rivers.edges.len();
        }

        let rects = applied.rects;
        let touched_faces = rects.iter().filter(|r| !r.is_empty()).count();
        self.upload_rects(
            rects
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (!r.is_empty()).then_some((Face::ALL[i], *r))),
        );
        self.update_minimap(editor);
        self.verify_height_upload();
        editor.layers.dirty = false;
        editor.mask_view_dirty = true;

        let ms = started.elapsed().as_secs_f32() * 1000.0;
        let detail: Vec<String> = applied
            .layers
            .iter()
            .map(|r| {
                let name = if r.name.is_empty() {
                    r.kind.debug_name().to_string()
                } else {
                    r.name.clone()
                };
                format!("{}#{}:{}texel/{:.0}ms", name, r.index, r.moved_texels, r.ms)
            })
            .collect();
        println!(
            "[sim] 图层 {} 个 / 改动 {} texel / {} 个面 / 最大 Δ{:.0} m 平均 Δ{:.1} m / 用时 {:.1} ms（模拟 {:.1} ms）[{}]，撤销栈 {} 步",
            applied.layers.len(),
            applied.changed_texels,
            touched_faces,
            applied.max_delta_m,
            applied.mean_delta_m,
            ms,
            applied.sim_ms,
            detail.join(" "),
            editor.undo.len(),
        );
        editor.sim_notice = Some((
            true,
            format!(
                "{} · {} texel · {:.0} ms",
                lang.t("sim.ok"),
                applied.changed_texels,
                ms
            ),
        ));
        self.egui_ctx.request_repaint();
    }

    /// 重新计算并上传「当前选中图层的强度 × 蒙版权重」到 GPU（蒙版模式显示用）。
    fn update_mask_texture(&mut self, editor: &Editor) {
        const MASK_RES: u32 = 128;
        let r = MASK_RES as usize;
        let faces_low: Vec<Vec<f32>> = Face::ALL
            .iter()
            .map(|&face| {
                let mut data = vec![0.0f32; r * r];
                for y in 0..MASK_RES {
                    for x in 0..MASK_RES {
                        let d = dir_from_texel(face, x as i32, y as i32, MASK_RES);
                        data[y as usize * r + x as usize] = self.heights.height_m(d);
                    }
                }
                data
            })
            .collect();
        let weights = match editor.layers.selected() {
            Some(layer) => weight_grid(
                layer,
                &faces_low,
                MASK_RES,
                editor.planet_radius_m,
                editor.sea_level_m,
                editor.selection.as_ref(),
            ),
            None => (0..6).map(|_| vec![0.0f32; r * r]).collect(),
        };
        self.planet
            .upload_mask(&self.device, &self.queue, MASK_RES, &weights);
    }

    /// 蒙版模式：按住左键在当前选中图层的手绘蒙版上绘制/擦除。
    fn apply_mask_brush(&mut self, editor: &mut Editor, hover: Option<SurfaceHit>, dt: f32) {
        if self.export_rx.is_some() {
            return;
        }
        if !self.painting {
            self.mask_last_dir = None;
            return;
        }
        let Some(hit) = hover else {
            return;
        };
        let dir = hit.dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return;
        }
        let radius_rad = editor.brush.angular_radius(editor.planet_radius_m);
        let target = if editor.mask_erase {
            0.0
        } else {
            editor.mask_weight.clamp(0.05, 1.0)
        };
        let dt = dt.clamp(0.0, MAX_STEP_SECONDS);
        let spacing = (radius_rad * 0.25).max(1e-6);
        let mut dabs: Vec<Vec3> = match self.mask_last_dir {
            Some(prev) => stroke_dabs(prev, dir, spacing),
            None => vec![dir],
        };
        if dabs.is_empty() {
            dabs.push(dir);
        }
        let n = dabs.len() as f32;
        // 每帧向目标权重收敛的比例：几帧内就能稳定到目标值。
        let alpha = (dt * 18.0 / n).clamp(0.02, 0.9);
        let Some(layer) = editor.layers.selected_mut() else {
            return;
        };
        // 直接开始画：蒙版来源不是手绘时自动切过去（没有手绘蒙版就新建），
        // 否则用户在蒙版模式/地图里涂了半天什么都改不了。
        let mut switched = false;
        if layer.mask.source != MaskSource::Painted {
            layer.mask.source = MaskSource::Painted;
            switched = true;
            println!("[mask] 绘制自动切换当前图层蒙版来源为「手绘栅格蒙版」");
        }
        let painted = layer
            .mask
            .painted
            .get_or_insert_with(|| RasterMask::new(DEFAULT_PAINTED_RES));
        let mut changed = 0usize;
        for dab in &dabs {
            changed += painted.blend_dab(*dab, radius_rad, target, alpha);
        }
        self.mask_last_dir = Some(dir);
        if switched || changed > 0 {
            editor.layers.mark_dirty();
            editor.mask_view_dirty = true;
            editor.map_dirty = true;
        }
    }

    /// 每帧把「按住左键 + 当前命中点」翻译成一次或多次 dab。
    ///
    /// - 起步时以命中点为笔刷中心立刻来一下，不用等鼠标移动；
    /// - 之后按 `笔刷角半径 / 4` 的间距沿大圆补间，快速拖动也不会断线；
    /// - 每帧的「每秒强度」按 dab 数摊平，因此手感与帧率、拖动速度无关；
    /// - 写入后只上传脏矩形，8192² 下一次 dab 也只有几十 KB。
    ///
    /// 抬笔时把整笔的 tile 快照交给 `Editor::undo`。
    fn apply_brush(&mut self, editor: &mut Editor, hover: Option<SurfaceHit>, dt: f32) {
        if self.export_rx.is_some() || editor.view_mode == ViewMode::Mask {
            return;
        }
        if !self.painting || !editor.tool.sculpts_height() {
            if let Some(stroke) = self.stroke.take() {
                let stroke = stroke.recorder.finish();
                if !stroke.is_empty() {
                    println!(
                        "[stroke] 记录 {} 个 tile / {:.1} KB，撤销栈 {} 步 / {:.1} MB",
                        stroke.tiles.len(),
                        stroke.bytes() as f32 / 1024.0,
                        editor.undo.len() + 1,
                        (editor.undo.bytes() + stroke.bytes()) as f32 / (1024.0 * 1024.0),
                    );
                    editor.undo.record(stroke);
                    self.verify_height_upload();
                    editor.mask_view_dirty = true;
                }
            }
            return;
        }

        let Some(hit) = hover else {
            // 指针暂时离开星球：保留这一笔，回来继续，但不要在半空乱刷。
            return;
        };
        let dir = hit.dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return;
        }

        let planet_radius_m = editor.planet_radius_m;
        let brush = editor.brush;
        let tool = editor.tool;
        let spacing = (brush.angular_radius(planet_radius_m) * 0.25).max(1e-6);
        let dt = dt.clamp(0.0, MAX_STEP_SECONDS);
        let mut dirty = NO_DIRTY;
        let field = Arc::get_mut(&mut self.heights).expect("导出期间由 export_rx 拦截，不会走到这里");

        if self.stroke.is_none() {
            // 起笔：快照锚点高度（压平的目标、坡度的基准）
            let ctx = StrokeCtx::start(dir, field.height_m(dir));
            let mut recorder = StrokeRecorder::new();
            let strength = dab_strength(tool, brush.strength, dt);
            dirty = apply_dab_recorded(
                field,
                tool,
                &brush,
                planet_radius_m,
                dir,
                strength,
                &ctx,
                Some(&mut recorder),
            );
            self.stroke = Some(ActiveStroke {
                ctx,
                recorder,
                last_dir: dir,
            });
        } else {
            let stroke = self.stroke.as_mut().expect("上面刚判过非空");
            let mut dabs = stroke_dabs(stroke.last_dir, dir, spacing);
            if dabs.is_empty() {
                // 鼠标没动：原地每帧来一下，按住不放才会持续抬升。
                dabs.push(dir);
            }
            let share = 1.0 / dabs.len() as f32;
            let strength = dab_strength(tool, brush.strength, dt * share);
            for dab in &dabs {
                let mut ctx = stroke.ctx;
                ctx.current_dir = *dab;
                let one = apply_dab_recorded(
                    field,
                    tool,
                    &brush,
                    planet_radius_m,
                    *dab,
                    strength,
                    &ctx,
                    Some(&mut stroke.recorder),
                );
                for face in Face::ALL {
                    dirty[face as usize] = dirty[face as usize].union(one[face as usize]);
                }
            }
            stroke.last_dir = dir;
        }

        self.upload_rects(dirty.iter().enumerate().filter_map(|(i, r)| {
            (!r.is_empty()).then_some((Face::ALL[i], *r))
        }));
        if dirty.iter().any(|r| !r.is_empty()) {
            editor.mask_view_dirty = true;
            editor.map_dirty = true;
        }
    }

    /// 把 CPU 高度场里的若干矩形增量上传到 GPU 高度纹理。
    fn upload_rects(&self, rects: impl IntoIterator<Item = (Face, DirtyRect)>) {
        let range = self.heights.range();
        let res = self.heights.res();
        for (face, rect) in rects {
            let rect = rect.clamp_to(res);
            if rect.is_empty() {
                continue;
            }
            let data = self.heights.face(face).read_region(rect);
            self.planet
                .upload_region(&self.queue, face, rect, &data, range);
        }
    }

    /// 笔画结束后，把高度纹理整张读回与 CPU 对比（`FPE_VERIFY=1` 时启用）。
    ///
    /// 这是「脏矩形上传」的端到端自检：只要 `write_texture` 的 origin、
    /// 行对齐或矩形范围有一处写错，这里就会报出可观的偏差。
    /// 调试构建外不编译，正常跑没有这次 6×res²×4 字节的传输。
    #[cfg(debug_assertions)]
    fn verify_height_upload(&self) {
        if std::env::var_os("FPE_VERIFY").is_none() {
            return;
        }
        let res = self.heights.res();
        let gpu = self.readback_heights(res);
        let range = self.heights.range();
        let mut max_diff = 0.0f32;
        for (layer, face) in Face::ALL.iter().enumerate() {
            let fh = self.heights.face(*face);
            for y in 0..res {
                for x in 0..res {
                    let expect = range.to_meters(fh.get(x as i32, y as i32));
                    let got = gpu[layer][(y * res + x) as usize];
                    max_diff = max_diff.max((expect - got).abs());
                }
            }
        }
        println!("[verify] 高度纹理 vs CPU 最大偏差 {max_diff:.4} m");
    }

    /// release 构建没有回读自检，保留空实现让调用点无需条件编译。
    #[cfg(not(debug_assertions))]
    fn verify_height_upload(&self) {}

    /// 屏幕像素 -> 世界射线 -> 位移表面求交。
    fn pick_at(&self, editor: &Editor) -> Option<SurfaceHit> {
        let (x, y) = self.cursor_px?;
        let w = self.config.width.max(1) as f32;
        let h = self.config.height.max(1) as f32;
        // NDC：x 向右、y 向上
        let ndc = glam::Vec2::new(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h);
        let ray: Ray = self.camera.ray_from_ndc(ndc, w / h);
        let range = self.heights.range();
        let relief = Relief {
            min_m: range.min_m,
            max_m: range.max_m,
        };
        pick::ray_surface(&ray, editor.planet_radius_m, &*self.heights, relief)
    }

    /// 把「约 N 个屏幕像素」换算成命中点处的角宽，让光标线宽缩放时恒定。
    fn cursor_width_rad(&self, editor: &Editor, point: glam::Vec3) -> f32 {
        let screen_h = self.config.height.max(1) as f32;
        let depth = (self.camera.eye() - point).length().max(1.0);
        // 视锥在该深度上的世界高度 = 2 * d * tan(fov/2)
        let world_per_px = 2.0 * depth * (self.camera.fov_y() * 0.5).tan() / screen_h;
        let half_width_px = 1.3;
        (world_per_px * half_width_px / editor.planet_radius_m.max(1.0)).clamp(1e-7, 0.05)
    }

    /// 重置视角到默认的"看一个完整星球"的位置。
    pub fn reset_camera(&mut self, editor: &Editor) {
        self.camera = OrbitCamera::default();
        self.camera.planet_radius = editor.planet_radius_m;
        self.camera.distance = editor.planet_radius_m * 2.2;
    }

    /// 滚轮缩放：以光标下的地表点为焦点，Google Earth 那样“指着哪放大哪”。
    pub fn zoom_camera(&mut self, delta: f32) {
        let cursor = self.cursor_on_sphere();
        self.camera.zoom_toward(delta, cursor);
    }

    /// 光标射线与基础球面（未位移）的交点方向。
    ///
    /// 缩放焦点用**基础球面**而不是位移表面就够了：这里只需要一个经纬度，
    /// 而 `ray_surface` 每一步要点采样高度图，滚轮事件里没必要付这个代价。
    fn cursor_on_sphere(&self) -> Option<Vec3> {
        let (x, y) = self.cursor_px?;
        let w = self.config.width.max(1) as f32;
        let h = self.config.height.max(1) as f32;
        let ndc = glam::Vec2::new(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h);
        let ray = self.camera.ray_from_ndc(ndc, w / h);
        let t = ray.sphere(self.camera.planet_radius)?;
        Some(ray.at(t).normalize_or_zero())
    }

    /// 视角滑块 → 相机；再把相机状态写回编辑器供界面显示。
    ///
    /// 双向同步只在「滑块真的变了」（`view_dirty`）时才覆盖相机，
    /// 否则每帧都会把鼠标拖出来的视角弹回上一帧的滑块值。
    fn sync_view(&mut self, editor: &mut Editor) {
        if std::mem::take(&mut editor.view_dirty) {
            self.camera
                .set_lonlat_deg(editor.view_lon_deg, editor.view_lat_deg);
            self.camera.set_pitch_deg(editor.view_pitch_deg);
            self.camera.set_yaw_deg(editor.view_yaw_deg);
            self.camera.set_bearing_deg(editor.view_bearing_deg);
            // 目标点永远在球面上：相机距离既定位置也定海拔；焦距只改投影。
            self.camera.set_distance_m(editor.view_distance_km * 1000.0);
            self.camera.set_focal_mm(editor.view_focal_mm);
        }
        editor.view_lon_deg = (self.camera.lon.to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
        editor.view_lat_deg = self.camera.lat.to_degrees();
        editor.view_pitch_deg = self.camera.pitch.to_degrees();
        editor.view_yaw_deg = self.camera.yaw.to_degrees();
        editor.view_bearing_deg = self.camera.bearing.to_degrees();
        editor.view_distance_km = self.camera.distance / 1000.0;
        editor.view_focal_mm = self.camera.focal_mm;
    }

    /// 把导出任务丢到后台线程。
    ///
    /// 高度场是 `Arc<HeightField>`，线程拿的是一份只读共享，不复制、不加锁。
    /// 代价是导出期间必须禁止编辑（`editor.export_running`），否则主线程
    /// 会通过 `Arc::get_mut` 拿到 `None`。这是有意的取舍：8192² 的高度场
    /// 复制一份要 805 MB，而导出本来就是低频操作。
    fn start_export(&mut self, editor: &mut Editor) {
        editor.export_requested = false;
        if self.export_rx.is_some() {
            return;
        }

        // 收尾正在进行的笔画：导出的必须是「松手之后」的确定状态。
        self.painting = false;
        self.apply_brush(editor, None, 0.0);

        let opts = ExportOptions {
            width: editor.export_res.max(2),
            preset: editor.export_preset,
            planet_radius_m: editor.planet_radius_m,
            sea_level_m: editor.sea_level_m,
            seed: editor.seed,
            out_dir: export_dir(),
            palette: editor.palette.clone(),
            rivers: self.rivers.clone(),
        };

        editor.export_running = true;
        editor.export_result = None;
        editor.export_error = None;

        let snapshot = Arc::clone(&self.heights);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let report = export::export(&snapshot, &opts);
            // 把 Arc 一起送回来，任务结束后主线程立刻恢复独占。
            let _ = tx.send((snapshot, report));
        });
        self.export_rx = Some(rx);
        self.egui_ctx.request_repaint();
    }

    /// 非阻塞地检查导出线程。
    fn poll_export(&mut self, editor: &mut Editor) {
        let Some(rx) = &self.export_rx else {
            return;
        };
        match rx.try_recv() {
            Ok((_snapshot, result)) => {
                self.export_rx = None;
                editor.export_running = false;
                match result {
                    Ok(report) => {
                        editor.export_result = Some(ExportSummary {
                            dir: report.dir.display().to_string(),
                            files: report.files.len(),
                            bytes: report.total_bytes(),
                            width: report.grid.0,
                            height: report.grid.1,
                            total_ms: report.total_ms,
                            bake_ms: report.bake_ms,
                        });
                        editor.export_error = None;
                    }
                    Err(err) => {
                        eprintln!("[export] 失败: {err}");
                        editor.export_error = Some(err);
                    }
                }
            }
            Err(mpsc::TryRecvError::Empty) => {
                // 让 egui 持续重绘，转圈动画才不会停。
                self.egui_ctx.request_repaint();
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                // 线程 panic 时通道断开。`Arc` 仍由主线程持有，数据不会丢。
                self.export_rx = None;
                editor.export_running = false;
                editor.export_error = Some("导出线程异常退出（详见控制台）".to_string());
            }
        }
    }

    /// 绘制一帧：星球 + 界面。
    pub fn redraw(&mut self, lang: &Lang, editor: &mut Editor) {
        // 帧时间：指数滑动平均，避免状态栏数字乱跳。
        let now = Instant::now();
        let mut dt = 0.0f32;
        if let Some(prev) = self.last_frame_at {
            let ms = now.duration_since(prev).as_secs_f32() * 1000.0;
            // 窗口被遮挡/最小化时会出现几百毫秒的空档，直接忽略。
            if ms < 500.0 {
                dt = ms / 1000.0;
                editor.frame_ms = if editor.frame_ms > 0.0 {
                    editor.frame_ms * 0.9 + ms * 0.1
                } else {
                    ms
                };
            }
        }
        self.last_frame_at = Some(now);

        self.poll_export(editor);

        // 导出期间禁止一切会写高度场的操作：后台线程持有同一个 Arc 的只读快照。
        if editor.export_running {
            editor.regenerate = false;
            editor.undo_requested = false;
            editor.redo_requested = false;
        }
        if std::mem::take(&mut editor.export_requested) {
            self.start_export(editor);
        }

        // 自动化复验：`FPE_EXPORT=<宽度>` 启动后自动导出一次（仅 debug 构建）。
        // 导出完成后 `export_result` 非空，不会重复触发。
        #[cfg(debug_assertions)]
        if let Some(width) = demo_export_width() {
            if self.export_rx.is_none()
                && editor.export_result.is_none()
                && editor.export_error.is_none()
            {
                editor.export_res = width;
                editor.export_requested = true;
            }
        }

        // 自动化截图：把「按住左键」钉在一段固定时间里，用来复验笔刷真的改了高度。
        #[cfg(debug_assertions)]
        if let Some(until) = self.demo_paint_until {
            if now >= until {
                self.demo_paint_until = None;
                self.painting = false;
            } else {
                self.painting = true;
            }
        }

        if std::mem::take(&mut editor.regenerate) {
            self.regenerate(editor);
        }

        // 分层设色改动只重烘小地图 / 重传 GPU 色带，绝不重新生成地形。
        if std::mem::take(&mut editor.palette_dirty) {
            self.update_minimap(editor);
            self.egui_ctx.request_repaint();
        }

        // 区域生成：只改选区内的 CPU 高度场并增量上传，绝不触发全星球重新生成。
        if std::mem::take(&mut editor.region_requested) {
            self.run_region(editor, lang);
        }

        // 河流生成（第二步）：按流量迭代下切/淤积，一步撤销。
        if std::mem::take(&mut editor.river_requested) {
            self.run_rivers(editor, lang);
        }

        // 图层栈模拟（界面「开启模拟」）：顺序执行启用图层，一步撤销。
        if std::mem::take(&mut editor.sim_requested) {
            self.run_layers(editor, lang);
        }

        // 自动化验证：`FPE_RIVER=1` 启动后自动执行一次河流生成（仅 debug 构建）。
        #[cfg(debug_assertions)]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static RIVER_APPLIED: AtomicBool = AtomicBool::new(false);
            if !RIVER_APPLIED.swap(true, Ordering::Relaxed) && demo_river_enabled() {
                editor.river_requested = true;
            }
            static SIM_TRIGGERED: AtomicBool = AtomicBool::new(false);
            if !SIM_TRIGGERED.swap(true, Ordering::Relaxed) && demo_sim_enabled() {
                editor.sim_requested = true;
            }
        }

        if std::mem::take(&mut editor.reset_view) {
            self.reset_camera(editor);
        }
        if std::mem::take(&mut editor.reset_north) {
            self.camera.reset_north();
        }

        // 自动化截图：`FPE_VIEW="经度,纬度,俯仰,相机离球心(R)"` 只在启动后套用一次。
        #[cfg(debug_assertions)]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static APPLIED: AtomicBool = AtomicBool::new(false);
            if !APPLIED.swap(true, Ordering::Relaxed) {
                if let Some((lon, lat, pitch, zoom)) = demo_view() {
                    // 直接改相机，随后 `sync_view` 会把数字写回面板。
                    self.camera.set_lonlat_deg(lon, lat);
                    self.camera.set_pitch_deg(pitch);
                    self.camera.set_zoom(zoom);
                }
                if let Some(roll) = demo_roll() {
                    self.camera.set_bearing_deg(roll);
                }
                if let Some(focal) = demo_focal() {
                    self.camera.set_focal_mm(focal);
                }
                if let Some(tool) = demo_tool() {
                    editor.tool = tool;
                }
                let (radius, strength) = demo_brush();
                if let Some(r) = radius {
                    editor.brush.radius_m = r;
                }
                if let Some(s) = strength {
                    editor.brush.strength = s;
                }
                if let Some(preset) = demo_river_preset() {
                    preset.apply_to(&mut editor.river_params);
                    editor.river_preset = preset;
                }
                if let Ok(open) = std::env::var("FPE_OPEN") {
                    match open.as_str() {
                        "river" => editor.show_river_options = true,
                        "region" => editor.show_region_dialog = true,
                        "gen" => editor.show_generation_options = true,
                        "palette" => editor.show_palette_editor = true,
                        _ => {}
                    }
                }
                if let Some(kind) = demo_layer() {
                    let mut stack = crate::gen::layers::LayerStack::default();
                    stack.add(kind);
                    stack.dirty = false;
                    editor.layers = stack;
                }
                if let Some(src) = demo_mask_source() {
                    if let Some(layer) = editor.layers.selected_mut() {
                        layer.mask.source = src;
                        if src == MaskSource::Painted {
                            let mut m = RasterMask::new(DEFAULT_PAINTED_RES);
                            m.paint_dab(self.camera.target(), 0.42, 1.0);
                            layer.mask.painted = Some(m);
                        }
                    }
                    editor.mask_view_dirty = true;
                    editor.map_dirty = true;
                }
                if let Some(mode) = demo_view_mode() {
                    editor.view_mode = mode;
                    editor.mask_view_dirty = true;
                    editor.map_dirty = true;
                }
                if let Some((zoom, cu, cv)) = demo_map_view() {
                    editor.map_view.zoom = zoom;
                    editor.map_view.center_u = cu;
                    editor.map_view.center_v = cv;
                }
                if std::env::var_os("FPE_MAP_PAINT").is_some() {
                    editor.map_paint_mask = true;
                    editor.map_show_mask = true;
                }
                if let Ok(raw) = std::env::var("FPE_MASK_WEIGHT") {
                    if let Ok(w) = raw.trim().parse::<f32>() {
                        editor.mask_weight = w.clamp(0.05, 1.0);
                    }
                }
            }
        }

        // 上一帧界面里的视角滑块：先落到相机上，拾取/光标这一帧才跟得上。
        self.sync_view(editor);

        // 自动化验证：`FPE_DRAG="dx,dy"` 启动后套用一次模拟拖动，
        // 走的是真实拖动同一个 `orbit`，但不需要碰真鼠标。
        #[cfg(debug_assertions)]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static APPLIED: AtomicBool = AtomicBool::new(false);
            if !APPLIED.swap(true, Ordering::Relaxed) {
                if let Some((dx, dy)) = demo_drag() {
                    let before = self.camera.target();
                    self.camera.orbit(dx, dy);
                    let deg = before
                        .dot(self.camera.target())
                        .clamp(-1.0, 1.0)
                        .acos()
                        .to_degrees();
                    println!(
                        "[drag] dx={dx} dy={dy} sens={:.5} rad/px（{:.3}°/px）\
                         -> lon={:.2} lat={:.2}，地面走了 {deg:.2}°",
                        self.camera.drag_sens(),
                        self.camera.drag_sens().to_degrees(),
                        self.camera.lon.to_degrees(),
                        self.camera.lat.to_degrees(),
                    );
                }
            }
        }

        // 自动化验证：`FPE_MIDDLE="dx,dy"` 启动后套用一次中键拖动（俯仰 + 摆头）。
        // 只转镜头、不移动相机：日志里经纬度和 `eye` 必须保持不变。
        #[cfg(debug_assertions)]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static APPLIED: AtomicBool = AtomicBool::new(false);
            if !APPLIED.swap(true, Ordering::Relaxed) {
                if let Some((dx, dy)) = demo_middle() {
                    let before = (self.camera.lon, self.camera.lat);
                    let eye = self.camera.eye();
                    self.camera.pitch_by(dy);
                    self.camera.yaw_by(dx);
                    println!(
                        "[middle] dx={dx} dy={dy} -> pitch={:.1}° yaw={:.1}° roll={:.1}°，lon={:.2} lat={:.2}（球体未动: {}，相机未动: {}）",
                        self.camera.pitch.to_degrees(),
                        self.camera.yaw.to_degrees(),
                        self.camera.bearing.to_degrees(),
                        self.camera.lon.to_degrees(),
                        self.camera.lat.to_degrees(),
                        before == (self.camera.lon, self.camera.lat),
                        (self.camera.eye() - eye).length() < 1e-3,
                    );
                }
            }
        }

        // 自动化验证：`FPE_REGION="x0,y0,x1,y1"`（客户区像素）套用一次框选并生成；
        // 可选 `FPE_REGION_PRESET` / `FPE_REGION_SEED` / `FPE_REGION_UNDO=1`。
        #[cfg(debug_assertions)]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static APPLIED: AtomicBool = AtomicBool::new(false);
            if !APPLIED.load(Ordering::Relaxed) {
                // 地图模式要等界面把中央视口矩形写回来，才能把像素换算成经纬。
                let ready = editor.view_mode != ViewMode::Map
                    || editor.map_viewport_px[2] > editor.map_viewport_px[0];
                if ready {
                if let Some((x0, y0, x1, y1)) = demo_region_rect() {
                    APPLIED.store(true, Ordering::Relaxed);
                    editor.tool = crate::edit::Tool::Select;
                    if let Some(preset) = demo_region_preset() {
                        preset.apply_to(&mut editor.region_params);
                    }
                    if let Some(seed) = demo_region_seed() {
                        editor.region_params.seed = seed;
                    }
                    self.region_drag = Some(RegionDrag {
                        start_px: (x0, y0),
                        current_px: (x1, y1),
                    });
                    self.end_region_drag(editor, lang);
                    editor.region_requested = true;
                }
                }
            }
            static UNDO_DONE: AtomicBool = AtomicBool::new(false);
            if !UNDO_DONE.load(Ordering::Relaxed) {
                if let Some(at) = demo_region_undo_at() {
                    if now >= at && editor.undo.can_undo() {
                        UNDO_DONE.store(true, Ordering::Relaxed);
                        editor.undo_requested = true;
                    }
                }
            }
        }

        // 撤销/重做：领域层换好 CPU 数据，这里只负责把脏矩形重新传上 GPU。
        if std::mem::take(&mut editor.undo_requested) {
            if let Some(field) = Arc::get_mut(&mut self.heights) {
                if let Some(rects) = editor.undo.undo(field) {
                    self.upload_rects(rects);
                    self.verify_height_upload();
                    editor.mask_view_dirty = true;
                }
            }
        }
        if std::mem::take(&mut editor.redo_requested) {
            if let Some(field) = Arc::get_mut(&mut self.heights) {
                if let Some(rects) = editor.undo.redo(field) {
                    self.upload_rects(rects);
                    self.verify_height_upload();
                    editor.mask_view_dirty = true;
                }
            }
        }

        // 自动化截图：松手后延时撤销一笔（`FPE_UNDO=1`）。
        #[cfg(debug_assertions)]
        if let Some(at) = self.demo_undo_at {
            if !self.painting && now >= at {
                self.demo_undo_at = None;
                editor.undo_requested = true;
            }
        }

        self.camera.set_radius(editor.planet_radius_m);

        // 截图的确定性开关：`FPE_CURSOR="x,y"` 会把光标钉在该客户区像素上，
        // 免得自动截图时被真人鼠标抢走。只在 debug 构建里生效。
        // 每帧都覆盖：笔刷落点和状态栏海拔必须是同一个点，否则前后对比没意义。
        #[cfg(debug_assertions)]
        if let Some(px) = demo_cursor() {
            self.cursor_px = Some(px);
        }

        // 拾取：星球模式把鼠标映射成射线打到位移表面上；地图模式直接按经纬图换算。
        // 命中后按当前笔刷重建贴地圆环；没命中就隐藏光标。
        let hover = if editor.view_mode == ViewMode::Map {
            self.map_hover(editor)
        } else {
            self.pick_at(editor)
        };
        self.hover = hover;
        editor.map_hover_uv = if editor.view_mode == ViewMode::Map {
            hover.map(|h| {
                let (u, v) = crate::planet::equirect::equirect_uv_from_dir(h.dir);
                [u, v]
            })
        } else {
            None
        };

        // 笔刷：按住左键 → 改 CPU 高度场 → 脏矩形增量上传 GPU。
        // 放在光标更新之前，圆环这一帧就能贴到刚刷出来的地形上。
        // 蒙版模式 / 地图模式开启「绘制蒙版」时左键改为绘制手绘蒙版，不改高度场。
        if editor.paints_mask() {
            self.apply_mask_brush(editor, hover, dt);
        } else {
            self.apply_brush(editor, hover, dt);
        }

        editor.hover_elev_m = hover.map(|h| h.height_m);
        match hover {
            Some(hit) => {
                let width_rad = self.cursor_width_rad(editor, hit.point);
                self.cursor.update(
                    &self.queue,
                    &self.heights,
                    editor.planet_radius_m,
                    hit.dir,
                    editor.brush.radius_m,
                    editor.brush.hardness,
                    width_rad,
                );
            }
            None => self.cursor.clear(),
        }

        // 拿一帧交换链纹理
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                eprintln!("[gpu] 表面校验失败，跳过该帧");
                return;
            }
        };

        let raw_input = self.egui_state.take_egui_input(&self.window);

        // 地图模式：界面绘制之前把 2:1 纹理烘好。刷地形时限频重烘（1024 宽），
        // 松手后再烘一次全尺寸（2048 宽），交互不卡顿。
        if editor.view_mode == ViewMode::Map && editor.map_dirty {
            let allow = !self.painting
                || self
                    .map_last_bake
                    .map_or(true, |t| now.duration_since(t).as_secs_f32() >= 0.2);
            if allow {
                let width = if self.painting { 1024 } else { 2048 };
                self.update_map_texture(editor, width);
                editor.map_dirty = false;
                self.map_last_bake = Some(Instant::now());
            }
        }

        let minimap = self.minimap.as_ref();
        let map_tex = self.map_tex.as_ref();
        let mut full_output = self
            .egui_ctx
            .run_ui(raw_input, |root| ui::draw_ui(root, lang, editor, minimap, map_tex));

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        // 区域选区叠加层：拖拽中的屏幕矩形 + 已定选区在球面上的投影轮廓。
        if self.region_drag.is_some() || editor.selection.is_some() {
            let ppp = full_output.pixels_per_point.max(0.01);
            let screen_w = self.config.width.max(1) as f32;
            let screen_h = self.config.height.max(1) as f32;
            let accent = egui::Color32::from_rgb(255, 196, 64);
            let painter = self.egui_ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("region_overlay"),
            ));
            if let Some(drag) = &self.region_drag {
                let x0 = drag.start_px.0.min(drag.current_px.0) / ppp;
                let x1 = drag.start_px.0.max(drag.current_px.0) / ppp;
                let y0 = drag.start_px.1.min(drag.current_px.1) / ppp;
                let y1 = drag.start_px.1.max(drag.current_px.1) / ppp;
                let rect = egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));
                painter.rect_filled(
                    rect,
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(255, 196, 64, 26),
                );
                painter.rect_stroke(
                    rect,
                    0.0,
                    egui::Stroke::new(1.5, accent),
                    egui::StrokeKind::Inside,
                );
            }
            if let Some(mask) = &editor.selection {
                // 地图模式的选区轮廓按经纬映射画在界面里（CentralPanel），这里只管星球模式。
                if editor.view_mode == ViewMode::Map {
                    // 跳过
                } else {
                let aspect = screen_w / screen_h;
                let vp = self.camera.view_proj(aspect);
                let r = self.camera.planet_radius.max(1e-3);
                let stroke = egui::Stroke::new(1.6, accent);
                for arc in mask.outline(28) {
                    let mut prev: Option<egui::Pos2> = None;
                    for d in arc {
                        let clip = vp * glam::Vec4::new(d.x * r, d.y * r, d.z * r, 1.0);
                        if clip.w <= 1e-6 {
                            prev = None;
                            continue;
                        }
                        let ndc = clip.truncate() / clip.w;
                        let px = (ndc.x * 0.5 + 0.5) * screen_w;
                        let py = (1.0 - (ndc.y * 0.5 + 0.5)) * screen_h;
                        let p = egui::pos2(px / ppp, py / ppp);
                        if let Some(q) = prev {
                            painter.line_segment([q, p], stroke);
                        }
                        prev = Some(p);
                    }
                }
                }
            }
        }

        // 界面里的视角滑块在本帧生效，再把相机状态回写给状态栏/滑块显示。
        self.sync_view(editor);

        // 蒙版视图纹理：蒙版模式且被标脏时重算（界面里的改动下一帧生效）；
        // 消费脏标记后顺带把地图纹理也标脏。
        if editor.view_mode == ViewMode::Mask && std::mem::take(&mut editor.mask_view_dirty) {
            self.update_mask_texture(editor);
            editor.map_dirty = true;
        }

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame-encoder"),
            });

        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let mask_mode = editor.view_mode == ViewMode::Mask;
        let map_mode = editor.view_mode == ViewMode::Map;
        self.planet.prepare(
            &self.queue,
            &self.camera,
            editor.planet_radius_m,
            editor.sea_level_m,
            aspect,
            &editor.palette,
            if mask_mode { 1.0 } else { 0.0 },
        );
        self.cursor.prepare(&self.queue, &self.camera, aspect);

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        {
            // 通道 1：清屏 + 画星球（带深度）
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("planet-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.02,
                            b: 0.04,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.planet.depth_view(),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            // 地图模式：中央区域由 egui 画 2:1 经纬图，这里只清屏。
            if !map_mode {
                self.planet.draw(&mut pass, !mask_mode);
                // 光标画在水面之后：海里也能看见；深度测试会被山挡住
                self.cursor.draw(&mut pass);
            }
        }

        {
            // 通道 2：egui 叠加层。wgpu 30 要求管线与通道的深度附件格式一致，
            // 而 egui 管线没有深度状态，所以必须单独开一个无深度通道。
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        // egui 0.38 要求显式消费完增量，否则 TexturesDelta 的 Drop 会 panic
        full_output.textures_delta.clear();

        // 任何「视图需要刷新」的改动（高度/调色板/图层/蒙版/选区）都顺带标脏地图纹理；
        // 地图纹理下一帧在界面绘制前重烘。
        if std::mem::take(&mut editor.mask_view_dirty) {
            editor.map_dirty = true;
        }
    }
}

/// 读取 `FPE_SIM=1`：启动后自动执行一次图层栈模拟（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_sim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FPE_SIM").is_some())
}

/// 读取 `FPE_LAYER=river|wind|glacial`：只保留该类型的一个图层（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_layer() -> Option<crate::gen::layers::LayerKind> {
    use std::sync::OnceLock;
    static LAYER: OnceLock<Option<crate::gen::layers::LayerKind>> = OnceLock::new();
    *LAYER.get_or_init(|| {
        let name = std::env::var("FPE_LAYER").ok()?;
        let kind = crate::gen::layers::LayerKind::parse_debug(&name);
        if kind.is_none() {
            eprintln!("[layer] 未知的 FPE_LAYER: {name}");
        }
        kind
    })
}

/// 读取 `FPE_MASK=none|selection|painted|elevation|slope|landsea`：设置选中图层的蒙版来源。
#[cfg(debug_assertions)]
fn demo_mask_source() -> Option<MaskSource> {
    use std::sync::OnceLock;
    static SOURCE: OnceLock<Option<MaskSource>> = OnceLock::new();
    *SOURCE.get_or_init(|| {
        let name = std::env::var("FPE_MASK").ok()?;
        let src = match name.trim().to_ascii_lowercase().as_str() {
            "none" => Some(MaskSource::None),
            "selection" => Some(MaskSource::Selection),
            "painted" => Some(MaskSource::Painted),
            "elevation" => Some(MaskSource::Elevation),
            "slope" => Some(MaskSource::Slope),
            "landsea" => Some(MaskSource::LandSea),
            _ => None,
        };
        if src.is_none() {
            eprintln!("[mask] 未知的 FPE_MASK: {name}");
        }
        src
    })
}

/// 读取 `FPE_MAP="zoom,center_u,center_v"`：启动时设置地图模式缩放与中心（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_map_view() -> Option<(f32, f32, f32)> {
    static VIEW: std::sync::OnceLock<Option<(f32, f32, f32)>> = std::sync::OnceLock::new();
    *VIEW.get_or_init(|| {
        let raw = std::env::var("FPE_MAP").ok()?;
        let parts: Vec<f32> = raw
            .split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        if parts.len() == 3 {
            Some((parts[0], parts[1], parts[2]))
        } else {
            eprintln!("[map] FPE_MAP 需要 \"zoom,center_u,center_v\": {raw}");
            None
        }
    })
}

/// 读取 `FPE_VIEW_MODE=planet|map|mask`：启动时切换视图模式（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_view_mode() -> Option<ViewMode> {
    use std::sync::OnceLock;
    static MODE: OnceLock<Option<ViewMode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let name = std::env::var("FPE_VIEW_MODE").ok()?;
        let mode = ViewMode::parse_debug(&name);
        if mode.is_none() {
            eprintln!("[view] 未知的 FPE_VIEW_MODE: {name}");
        }
        mode
    })
}

/// 读取 `FPE_RIVER=1`：启动后自动执行一次河流生成（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_river_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FPE_RIVER").is_some())
}

/// 读取 `FPE_RIVER_PRESET=youthful|mature|old`：启动时套用一次河流预设。
#[cfg(debug_assertions)]
fn demo_river_preset() -> Option<crate::gen::hydrology::RiverPreset> {
    use crate::gen::hydrology::RiverPreset;
    static PRESET: std::sync::OnceLock<Option<RiverPreset>> = std::sync::OnceLock::new();
    *PRESET.get_or_init(|| match std::env::var("FPE_RIVER_PRESET").ok()?.as_str() {
        "youthful" => Some(RiverPreset::Youthful),
        "mature" => Some(RiverPreset::Mature),
        "old" => Some(RiverPreset::Old),
        _ => None,
    })
}

/// 读取 `FPE_EXPORT="宽度"`，启动后自动导出一次，用于自动化复验。
#[cfg(debug_assertions)]
fn demo_export_width() -> Option<u32> {
    use std::sync::OnceLock;
    static WIDTH: OnceLock<Option<u32>> = OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("FPE_EXPORT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|w| w.clamp(64, 16384))
    })
}

/// 默认导出目录：`<工作目录>/exports`。
///
/// 文件名里已经带种子和尺寸，所以不再按星球建子目录；重复导出会覆盖
/// 同名文件，不会堆出一堆几百 MB 的历史目录。
fn export_dir() -> std::path::PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("exports")
}

/// 读取 `FPE_CURSOR="x,y"`（客户区像素）作为虚拟光标位置，用于自动化截图。
///
/// 只在 debug 构建里生效：真跑截图脚本时物理鼠标会被操作者抢走，
/// 钉不住位置就拍不到笔刷光标。release 构建没有这个开关。
/// 读取 `FPE_PAINT="毫秒"`，在启动后的这段时间里假装按住左键；
/// 若再带 `FPE_UNDO=1`，松手后会延时自动撤销一笔。
///
/// 配合 `FPE_CURSOR` 用：截图脚本没法真的按住鼠标并保持不动，
/// 有了它就能确定性地拍出「一笔刷过之后」和「撤销之后」的画面。
///
/// 返回 `(松手时刻, 自动撤销时刻)`。
#[cfg(debug_assertions)]
fn demo_paint_deadlines() -> (Option<Instant>, Option<Instant>) {
    use std::sync::OnceLock;
    static DEADLINES: OnceLock<(Option<Instant>, Option<Instant>)> = OnceLock::new();
    *DEADLINES.get_or_init(|| {
        let Some(ms) = std::env::var("FPE_PAINT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        else {
            return (None, None);
        };
        let until = Instant::now() + std::time::Duration::from_millis(ms);
        let undo = std::env::var_os("FPE_UNDO")
            .map(|_| until + std::time::Duration::from_millis(400));
        (Some(until), undo)
    })
}

#[cfg(debug_assertions)]
fn demo_cursor() -> Option<(f32, f32)> {
    use std::sync::OnceLock;
    static POS: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    *POS.get_or_init(|| {
        let raw = std::env::var("FPE_CURSOR").ok()?;
        let (x, y) = raw.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    })
}

/// `FPE_DRAG="dx,dy"`：启动后套用一次模拟拖动（仅 debug 构建）。
///
/// 走的是 `CursorMoved` 里同一个 `OrbitCamera::orbit`，但不依赖窗口焦点、
/// 指针捕获和真实光标位置——自动化验证不必去抢用户鼠标。
#[cfg(debug_assertions)]
fn demo_drag() -> Option<(f32, f32)> {
    use std::sync::OnceLock;
    static DRAG: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    *DRAG.get_or_init(|| {
        let raw = std::env::var("FPE_DRAG").ok()?;
        let (x, y) = raw.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    })
}

/// `FPE_VIEW="经度,纬度,俯仰,相机离球心(R)"`：启动后套用一次视角，用于自动化截图。
///
/// 第 3 个数是镜头自身的俯仰（度），第 4 个数是相机离球心的距离（星球半径倍数，
/// `set_zoom` 把目标点固定在球面上并反推 `distance`），所以 `1.6` = 相机在 1.6 R 处。
#[cfg(debug_assertions)]
fn demo_view() -> Option<(f32, f32, f32, f32)> {
    use std::sync::OnceLock;
    static VIEW: OnceLock<Option<(f32, f32, f32, f32)>> = OnceLock::new();
    *VIEW.get_or_init(|| {
        let raw = std::env::var("FPE_VIEW").ok()?;
        let mut it = raw.split(',');
        let mut next = || it.next()?.trim().parse::<f32>().ok();
        Some((next()?, next()?, next()?, next()?))
    })
}

/// `FPE_ROLL="度"`：启动后套用一次滚转（绕视线轴的方位），用于复验歪头效果。
#[cfg(debug_assertions)]
fn demo_roll() -> Option<f32> {
    use std::sync::OnceLock;
    static ROLL: OnceLock<Option<f32>> = OnceLock::new();
    *ROLL.get_or_init(|| std::env::var("FPE_ROLL").ok()?.trim().parse().ok())
}

/// `FPE_FOCAL="毫米"`：启动后套用一次等效全画幅焦距，用于复验视角缩放。
#[cfg(debug_assertions)]
fn demo_focal() -> Option<f32> {
    use std::sync::OnceLock;
    static FOCAL: OnceLock<Option<f32>> = OnceLock::new();
    *FOCAL.get_or_init(|| std::env::var("FPE_FOCAL").ok()?.trim().parse().ok())
}

/// `FPE_MIDDLE="dx,dy"`：启动后套用一次中键拖动（上下俯仰、左右摆头）。
#[cfg(debug_assertions)]
fn demo_middle() -> Option<(f32, f32)> {
    use std::sync::OnceLock;
    static MIDDLE: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    *MIDDLE.get_or_init(|| {
        let raw = std::env::var("FPE_MIDDLE").ok()?;
        let (x, y) = raw.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    })
}

/// `FPE_REGION="x0,y0,x1,y1"`：启动后模拟一次框选区域并生成（仅 debug 构建）。
#[cfg(debug_assertions)]
fn demo_region_rect() -> Option<(f32, f32, f32, f32)> {
    use std::sync::OnceLock;
    static RECT: OnceLock<Option<(f32, f32, f32, f32)>> = OnceLock::new();
    *RECT.get_or_init(|| {
        let raw = std::env::var("FPE_REGION").ok()?;
        let mut it = raw.split(',');
        let mut next = || it.next()?.trim().parse::<f32>().ok();
        Some((next()?, next()?, next()?, next()?))
    })
}

/// `FPE_REGION_PRESET=hills|mountains|archipelago|plateau|basin`。
#[cfg(debug_assertions)]
fn demo_region_preset() -> Option<crate::gen::region::RegionPreset> {
    use crate::gen::region::RegionPreset;
    use std::sync::OnceLock;
    static PRESET: OnceLock<Option<RegionPreset>> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let name = std::env::var("FPE_REGION_PRESET").ok()?;
        match name.trim().to_ascii_lowercase().as_str() {
            "hills" => Some(RegionPreset::Hills),
            "mountains" => Some(RegionPreset::Mountains),
            "archipelago" => Some(RegionPreset::Archipelago),
            "plateau" => Some(RegionPreset::Plateau),
            "basin" => Some(RegionPreset::Basin),
            _ => None,
        }
    })
}

/// `FPE_REGION_SEED=<u32>`。
#[cfg(debug_assertions)]
fn demo_region_seed() -> Option<u32> {
    use std::sync::OnceLock;
    static SEED: OnceLock<Option<u32>> = OnceLock::new();
    *SEED.get_or_init(|| {
        std::env::var("FPE_REGION_SEED")
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()
    })
}

/// `FPE_REGION_UNDO=1`：区域生成后约 0.9 秒自动撤销一次。
#[cfg(debug_assertions)]
fn demo_region_undo_at() -> Option<Instant> {
    use std::sync::OnceLock;
    static AT: OnceLock<Option<Instant>> = OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var_os("FPE_REGION_UNDO").map(|_| Instant::now() + std::time::Duration::from_millis(900))
    })
}

/// `FPE_TOOL=<名字>`：启动时选中指定笔刷，用于自动化截图复验新工具。
#[cfg(debug_assertions)]
fn demo_tool() -> Option<crate::edit::Tool> {
    use crate::edit::Tool;
    use std::sync::OnceLock;
    static TOOL: OnceLock<Option<Tool>> = OnceLock::new();
    *TOOL.get_or_init(|| {
        let name = std::env::var("FPE_TOOL").ok()?;
        let name = name.trim().to_ascii_lowercase();
        Tool::ALL
            .into_iter()
            .find(|t| t.debug_name() == name)
            .or_else(|| {
                eprintln!("[tool] 未知的 FPE_TOOL: {name}");
                None
            })
    })
}

/// `FPE_BRUSH="半径米,强度"`：启动时设置笔刷参数，用于自动化截图。
#[cfg(debug_assertions)]
fn demo_brush() -> (Option<f32>, Option<f32>) {
    use std::sync::OnceLock;
    static PARAMS: OnceLock<(Option<f32>, Option<f32>)> = OnceLock::new();
    *PARAMS.get_or_init(|| {
        let Some(raw) = std::env::var("FPE_BRUSH").ok() else {
            return (None, None);
        };
        let mut it = raw.split(',');
        let mut next = || it.next().and_then(|v| v.trim().parse::<f32>().ok());
        (next(), next())
    })
}
