//! GPU 会话：一个窗口 + 一块交换链 + 一个渲染器的全部生命周期。
//!
//! 这是**适配层**：把领域层的 `gen` / `render` 接到 wgpu 与 egui 上。
//! 它不知道输入事件怎么来（那是 `app::App` 的职责），只负责"画一帧"。

use std::sync::Arc;
use std::time::Instant;

use crate::app::editor::Editor;
use crate::gen::terrain::generate_faces;
use crate::i18n::Lang;
use crate::planet::height::{HeightField, HeightRange};
use crate::planet::pick::{self, Ray, Relief, SurfaceHit};
use crate::render::camera::OrbitCamera;
use crate::render::cursor::CursorRenderer;
use crate::render::planet_renderer::PlanetRenderer;
use crate::render::terrain_gen::TerrainGen;
use crate::ui;

use winit::window::Window;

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
    heights: HeightField,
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
        camera.distance = editor.planet_radius_m * 3.2;

        let mut session = Self {
            window,
            surface,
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
            heights: HeightField::with_range(
                editor.display_res,
                crate::DEFAULT_HALO,
                HeightRange::DEFAULT,
            ),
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
        self.surface.configure(&self.device, &self.config);
        self.planet.resize(&self.device, width, height);
    }

    /// 消费编辑器的"待重新生成"标记：GPU compute 优先，任何一步不支持就回退 CPU。
    pub fn regenerate(&mut self, editor: &mut Editor) {
        let res = editor.display_res;
        let params = editor.terrain_params();
        let started = Instant::now();

        let device = &self.device;
        let queue = &self.queue;
        self.planet.ensure_height(device, res);

        // CPU 权威高度场跟着分辨率走（拾取与后续笔刷都读它）
        if self.heights.res() != res {
            self.heights = HeightField::with_range(res, crate::DEFAULT_HALO, HeightRange::DEFAULT);
        }

        let gpu_ready = editor.use_gpu && self.terrain_gen.as_ref().is_some_and(|g| g.supports(res));

        if gpu_ready {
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
                    res,
                    &params,
                );
            queue.submit(Some(encoder.finish()));
            // 等 GPU 真正写完：既给出真实耗时，也保证本帧渲染能读到新地形。
            let _ = device.poll(wgpu::PollType::wait_indefinitely());

            // 把 GPU 结果读回 CPU 高度场。代价是一次 6×res²×4 字节的传输
            // （2048² 约 100 MB），换来拾取和笔刷不需要任何 GPU 同步。
            let faces = self.readback_heights(res);
            self.heights.set_all_meters(&faces);
        } else {
            let faces = generate_faces(res, &params);
            self.heights.set_all_meters(&faces);
            self.planet.upload(device, queue, res, &faces);
        }

        editor.gen_on_gpu = gpu_ready;
        editor.gen_ms = Some(started.elapsed().as_secs_f32() * 1000.0);

        println!(
            "[gen] {}² × 6 用时 {:.1} ms（{}）",
            res,
            editor.gen_ms.unwrap(),
            if gpu_ready { "GPU" } else { "CPU" }
        );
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
        pick::ray_surface(&ray, editor.planet_radius_m, &self.heights, relief)
    }

    /// 把「约 N 个屏幕像素」换算成命中点处的角宽，让光标线宽缩放时恒定。
    fn cursor_width_rad(&self, editor: &Editor, point: glam::Vec3) -> f32 {
        let screen_h = self.config.height.max(1) as f32;
        let depth = (self.camera.eye() - point).length().max(1.0);
        // 视锥在该深度上的世界高度 = 2 * d * tan(fov/2)
        let world_per_px = 2.0 * depth * (self.camera.fov_y * 0.5).tan() / screen_h;
        let half_width_px = 1.3;
        (world_per_px * half_width_px / editor.planet_radius_m.max(1.0)).clamp(1e-7, 0.05)
    }

    /// 重置视角到默认的"看一个完整星球"的位置。
    pub fn reset_camera(&mut self, editor: &Editor) {
        self.camera = OrbitCamera::default();
        self.camera.planet_radius = editor.planet_radius_m;
        self.camera.distance = editor.planet_radius_m * 3.2;
    }

    /// 绘制一帧：星球 + 界面。
    pub fn redraw(&mut self, lang: &Lang, editor: &mut Editor) {
        // 帧时间：指数滑动平均，避免状态栏数字乱跳。
        let now = Instant::now();
        if let Some(prev) = self.last_frame_at {
            let ms = now.duration_since(prev).as_secs_f32() * 1000.0;
            // 窗口被遮挡/最小化时会出现几百毫秒的空档，直接忽略。
            if ms < 500.0 {
                editor.frame_ms = if editor.frame_ms > 0.0 {
                    editor.frame_ms * 0.9 + ms * 0.1
                } else {
                    ms
                };
            }
        }
        self.last_frame_at = Some(now);

        if std::mem::take(&mut editor.regenerate) {
            self.regenerate(editor);
        }

        if std::mem::take(&mut editor.reset_view) {
            self.reset_camera(editor);
        }

        self.camera.set_radius(editor.planet_radius_m);

        // 截图的确定性开关：`FPE_CURSOR="x,y"` 会把光标钉在该客户区像素上，
        // 免得自动截图时被真人鼠标抢走。只在 debug 构建里生效。
        #[cfg(debug_assertions)]
        if self.cursor_px.is_none() {
            if let Some(px) = demo_cursor() {
                self.cursor_px = Some(px);
            }
        }

        // 拾取：把鼠标映射成射线打到位移表面上。
        // 命中后按当前笔刷重建贴地圆环；没命中就隐藏光标。
        let hover = self.pick_at(editor);
        self.hover = hover;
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

        let mut full_output = self
            .egui_ctx
            .run_ui(raw_input, |root| ui::draw_ui(root, lang, editor));

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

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
        self.planet.prepare(
            &self.queue,
            &self.camera,
            editor.planet_radius_m,
            0.0,
            aspect,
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
            self.planet.draw(&mut pass);
            // 光标画在水面之后：海里也能看见；深度测试会被山挡住
            self.cursor.draw(&mut pass);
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
    }
}

/// 读取 `FPE_CURSOR="x,y"`（客户区像素）作为虚拟光标位置，用于自动化截图。
///
/// 只在 debug 构建里生效：真跑截图脚本时物理鼠标会被操作者抢走，
/// 钉不住位置就拍不到笔刷光标。release 构建没有这个开关。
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
