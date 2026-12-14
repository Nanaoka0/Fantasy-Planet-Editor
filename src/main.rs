//! 应用入口：窗口、wgpu 初始化、egui 集成、事件循环。
//!
//! M0 阶段的目标只有一个：**能开窗口、能画清屏、能显示 egui 面板**。
//! 球体渲染在 M1 加入。

use std::sync::Arc;

use fantasy_planet_editor::edit::brush::Brush;
use fantasy_planet_editor::i18n::Lang;
use fantasy_planet_editor::{DEFAULT_FACE_RES, DEFAULT_PLANET_RADIUS_M};

use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// 当前选中的地形工具。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Slope,
    Canyon,
    River,
}

impl Tool {
    const ALL: [Tool; 7] = [
        Tool::Raise,
        Tool::Lower,
        Tool::Smooth,
        Tool::Flatten,
        Tool::Slope,
        Tool::Canyon,
        Tool::River,
    ];

    fn label_key(self) -> &'static str {
        match self {
            Tool::Raise => "tool.raise",
            Tool::Lower => "tool.lower",
            Tool::Smooth => "tool.smooth",
            Tool::Flatten => "tool.flatten",
            Tool::Slope => "tool.slope",
            Tool::Canyon => "tool.canyon",
            Tool::River => "tool.river",
        }
    }
}

/// 编辑器状态（与 GPU 无关的部分）。
struct Editor {
    tool: Tool,
    brush: Brush,
    planet_radius_m: f32,
    sea_level_m: f32,
    face_res: u32,
    seed: u32,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            tool: Tool::Raise,
            brush: Brush::default(),
            planet_radius_m: DEFAULT_PLANET_RADIUS_M,
            sea_level_m: 0.0,
            face_res: DEFAULT_FACE_RES,
            seed: 2026,
        }
    }
}

/// 绑定到某个窗口的全部 GPU 资源与 egui 状态。
struct Inner {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

impl Inner {
    fn new(window: Arc<Window>, egui_ctx: egui::Context) -> Self {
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

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("planet-device"),
            required_features: wgpu::Features::empty(),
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

        Self {
            window,
            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_state,
            egui_renderer,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    fn redraw(&mut self, lang: &Lang, editor: &mut Editor) {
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

        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            draw_ui(ui, lang, editor);
        });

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

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.05,
                            a: 1.0,
                        }),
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

/// 绘制界面。M0 只有面板骨架，按钮暂时不触发渲染动作。
fn draw_ui(root: &mut egui::Ui, lang: &Lang, editor: &mut Editor) {
    egui::Panel::top("topbar").show(root, |ui| {
        ui.horizontal(|ui| {
            ui.heading(lang.t("app.title"));
            ui.label(lang.t("app.subtitle"));
            ui.separator();
            if ui.button(lang.t("action.generate")).clicked() {
                // M6 接入生成管线
            }
            if ui.button(lang.t("action.export")).clicked() {
                // M5 接入导出
            }
            if ui.button(lang.t("action.undo")).clicked() {}
            if ui.button(lang.t("action.redo")).clicked() {}
        });
    });

    egui::Panel::left("tools").show(root, |ui| {
        ui.heading(lang.t("panel.tools"));
        ui.add_space(4.0);

        for tool in Tool::ALL {
            ui.selectable_value(&mut editor.tool, tool, lang.t(tool.label_key()));
        }

        ui.separator();
        ui.add_space(4.0);

        ui.label(lang.t("brush.radius"));
        ui.add(
            egui::Slider::new(&mut editor.brush.radius_m, 1_000.0..=1_000_000.0)
                .logarithmic(true)
                .suffix(" m"),
        );

        ui.label(lang.t("brush.strength"));
        ui.add(egui::Slider::new(&mut editor.brush.strength, 1.0..=5_000.0).logarithmic(true));

        ui.label(lang.t("brush.hardness"));
        ui.add(egui::Slider::new(&mut editor.brush.hardness, 0.0..=0.99));
    });

    egui::Panel::right("planet").show(root, |ui| {
        ui.heading(lang.t("panel.planet"));
        ui.add_space(4.0);

        ui.label(lang.t("planet.radius"));
        ui.add(
            egui::Slider::new(&mut editor.planet_radius_m, 100_000.0..=20_000_000.0)
                .logarithmic(true)
                .suffix(" m"),
        );

        ui.label(lang.t("planet.sea_level"));
        ui.add(egui::Slider::new(&mut editor.sea_level_m, -11_000.0..=9_000.0).suffix(" m"));

        ui.label(lang.t("planet.resolution"));
        egui::ComboBox::from_id_salt("face_res")
            .selected_text(format!("{}", editor.face_res))
            .show_ui(ui, |ui| {
                for res in [1024u32, 2048, 4096, 8192] {
                    ui.selectable_value(&mut editor.face_res, res, format!("{res}"));
                }
            });

        ui.label(lang.t("planet.seed"));
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut editor.seed).speed(1.0));
            if ui.button(lang.t("planet.regenerate")).clicked() {}
        });
    });

    egui::Panel::bottom("status").show(root, |ui| {
        ui.horizontal(|ui| {
            ui.label(format!("{} · M0 骨架", lang.t("status.ready")));
            ui.separator();
            ui.label(format!(
                "{}: {:.0} km",
                lang.t("planet.radius"),
                editor.planet_radius_m / 1000.0
            ));
            ui.separator();
            ui.label(format!("{}: {}", lang.t("planet.resolution"), editor.face_res));
            ui.separator();
            ui.label(lang.t("hint.right_drag"));
        });
    });
}

struct App {
    lang: Lang,
    editor: Editor,
    inner: Option<Inner>,
    egui_ctx: egui::Context,
    last_mouse: Option<(f64, f64)>,
    mouse_down: bool,
}

impl App {
    fn new() -> Self {
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        install_cjk_font(&egui_ctx);
        Self {
            lang: Lang::zh_cn(),
            editor: Editor::default(),
            inner: None,
            egui_ctx,
            last_mouse: None,
            mouse_down: false,
        }
    }
}

/// 给 egui 挂一个中文字体作为回退。
///
/// egui 自带的字体不含 CJK，不装字体界面会全是方块。
/// 优先选纯 TTF（TTC 字体集合在老版本字形后端上支持不稳），
/// 全部找不到时只警告，不影响程序运行。
fn install_cjk_font(ctx: &egui::Context) {
    const CANDIDATES: &[&str] = &[
        r"C:\Windows\Fonts\Deng.ttf",   // 等线
        r"C:\Windows\Fonts\simhei.ttf", // 黑体
        r"C:\Windows\Fonts\simsunb.ttf",
        r"C:\Windows\Fonts\msyh.ttc", // 微软雅黑（集合字体，放最后兜底）
    ];

    for path in CANDIDATES {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };

        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "cjk".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        // 追加到末尾 = 作为回退字体，拉丁字符仍用 egui 默认字体
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(family).or_default().push("cjk".to_owned());
        }
        ctx.set_fonts(fonts);
        println!("[font] 已加载中文字体: {path}");
        return;
    }

    eprintln!("[font] 未找到可用的中文字体，界面中文将显示为方块");
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.inner.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title(self.lang.t("app.title"))
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));

        let window = Arc::new(event_loop.create_window(attrs).expect("创建窗口失败"));

        self.inner = Some(Inner::new(window, self.egui_ctx.clone()));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(inner) = &mut self.inner else {
            return;
        };

        // 先让 egui 处理事件；它消费掉的事件不再传给后续逻辑。
        let response = inner.egui_state.on_window_event(&inner.window, &event);
        let consumed = response.consumed;

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                inner.resize(size.width, size.height);
                inner.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                inner.redraw(&self.lang, &mut self.editor);
            }
            WindowEvent::CursorMoved { position, .. } => {
                if !consumed {
                    self.last_mouse = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    self.mouse_down = state == ElementState::Pressed;
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(inner) = &self.inner {
            inner.window.request_redraw();
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("创建事件循环失败");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new();
    event_loop.run_app(&mut app).expect("事件循环异常退出");
}
