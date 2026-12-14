//! GPU 会话：一个窗口 + 一块交换链 + 一个渲染器的全部生命周期。
//!
//! 这是**适配层**：把领域层的 `gen` / `render` 接到 wgpu 与 egui 上。
//! 它不知道输入事件怎么来（那是 `app::App` 的职责），只负责"画一帧"。

use std::sync::{mpsc, Arc};
use std::time::Instant;

use crate::app::editor::{Editor, ExportSummary};
use crate::edit::apply::{apply_dab_recorded, DabStrength, StrokeCtx, NO_DIRTY};
use crate::edit::brush::stroke_dabs;
use crate::edit::undo::StrokeRecorder;
use crate::export::{self, ExportOptions, ExportReport};
use crate::gen::terrain::generate_faces;
use crate::i18n::Lang;
use crate::planet::cube::Face;
use crate::planet::height::{DirtyRect, HeightField, HeightRange};
use crate::planet::pick::{self, Ray, Relief, SurfaceHit};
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
        | crate::edit::Tool::Slope => DabStrength {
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
    /// 正在运行的导出任务；`None` 表示没有导出。
    export_rx: Option<mpsc::Receiver<(Arc<HeightField>, Result<ExportReport, String>)>>,
    /// 左键是否按住（按住 = 正在刷地形）。
    painting: bool,
    /// 当前笔画；`None` 表示没有进行中的拖动。
    stroke: Option<ActiveStroke>,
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
        camera.distance = editor.planet_radius_m * 3.2;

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
            export_rx: None,
            painting: false,
            stroke: None,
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
        self.surface.configure(&self.device, &self.config);
        self.planet.resize(&self.device, width, height);
    }

    /// 消费编辑器的"待重新生成"标记：GPU compute 优先，任何一步不支持就回退 CPU。
    pub fn regenerate(&mut self, editor: &mut Editor) {
        // 导出线程正拿着旧高度场的只读快照：此时替换/编辑会踩到它。
        // 界面已经禁用了生成按钮，这里再兜一层。
        if self.export_rx.is_some() {
            return;
        }
        let res = editor.display_res;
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
            Arc::get_mut(&mut self.heights)
                .expect("导出期间已禁止 regenerate，Arc 应当独占")
                .set_all_meters(&faces);
        } else {
            let faces = generate_faces(res, &params);
            Arc::get_mut(&mut self.heights)
                .expect("导出期间已禁止 regenerate，Arc 应当独占")
                .set_all_meters(&faces);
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

    /// 左键按下：开始（或继续）一笔。实际的 dab 由渲染循环按帧施加。
    pub fn begin_stroke(&mut self) {
        self.painting = true;
    }

    /// 左键抬起：结束这一笔，下一帧把它整体写入撤销栈。
    pub fn end_stroke(&mut self) {
        self.painting = false;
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
        if self.export_rx.is_some() {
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

        if std::mem::take(&mut editor.reset_view) {
            self.reset_camera(editor);
        }

        // 撤销/重做：领域层换好 CPU 数据，这里只负责把脏矩形重新传上 GPU。
        if std::mem::take(&mut editor.undo_requested) {
            if let Some(field) = Arc::get_mut(&mut self.heights) {
                if let Some(rects) = editor.undo.undo(field) {
                    self.upload_rects(rects);
                    self.verify_height_upload();
                }
            }
        }
        if std::mem::take(&mut editor.redo_requested) {
            if let Some(field) = Arc::get_mut(&mut self.heights) {
                if let Some(rects) = editor.undo.redo(field) {
                    self.upload_rects(rects);
                    self.verify_height_upload();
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

        // 拾取：把鼠标映射成射线打到位移表面上。
        // 命中后按当前笔刷重建贴地圆环；没命中就隐藏光标。
        let hover = self.pick_at(editor);
        self.hover = hover;

        // 笔刷：按住左键 → 改 CPU 高度场 → 脏矩形增量上传 GPU。
        // 放在光标更新之前，圆环这一帧就能贴到刚刷出来的地形上。
        self.apply_brush(editor, hover, dt);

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
