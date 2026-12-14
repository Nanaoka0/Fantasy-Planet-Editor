//! GPU 会话：一个窗口 + 一块交换链 + 一个渲染器的全部生命周期。
//!
//! 这是**适配层**：把领域层的 `gen` / `render` 接到 wgpu 与 egui 上。
//! 它不知道输入事件怎么来（那是 `app::App` 的职责），只负责"画一帧"。

use std::sync::Arc;
use std::time::Instant;

use crate::app::editor::Editor;
use crate::gen::terrain::generate_faces;
use crate::i18n::Lang;
use crate::render::camera::OrbitCamera;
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
        } else {
            let faces = generate_faces(res, &params);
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
