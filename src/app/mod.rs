//! 应用层入口：把窗口事件翻译成"编辑器状态的变化"。
//!
//! 依赖方向（洋葱架构，箭头只能往内指）：
//!
//! ```text
//! main -> app -> ui        (egui，表现层)
//!             -> render    (wgpu，渲染适配层)
//!             -> i18n      (资源适配层)
//!             -> planet / gen / edit   (领域层：纯逻辑，无任何 IO)
//! ```
//!
//! 领域层永远不反向依赖外层；`tests/architecture.rs` 会检查这一点。

pub mod editor;
pub mod session;

pub use editor::{Editor, Tool, ViewMode};

use std::sync::Arc;

use crate::i18n::Lang;
use crate::ui;
use session::Session;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// 顶层应用：拥有编辑器状态、语言包和（延迟创建的）GPU 会话。
pub struct App {
    lang: Lang,
    editor: Editor,
    session: Option<Session>,
    egui_ctx: egui::Context,
    last_mouse: Option<(f64, f64)>,
    right_down: bool,
    middle_down: bool,
    /// 键盘修饰键状态（Ctrl+Z / Ctrl+Y 撤销重做要用）。
    modifiers: winit::keyboard::ModifiersState,
    /// 最近一次光标位置（物理像素），即使被 egui 消费也会更新。
    pointer_px: Option<(f32, f32)>,
}

/// 光标是否落在地图模式的经纬图视口内（物理像素）。
///
/// 地图模式的中央区域本身由 egui 的 `CentralPanel` 铺满，`consumed` 在画布上也会
/// 恒为 true，所以这里改用界面回写的视口矩形来判断「在画布上」还是「在面板上」。
fn pos_on_map(editor: &Editor, x: f32, y: f32) -> bool {
    if editor.view_mode != ViewMode::Map {
        return false;
    }
    let vp = editor.map_viewport_px;
    vp[2] > vp[0] && vp[3] > vp[1] && x >= vp[0] && x <= vp[2] && y >= vp[1] && y <= vp[3]
}

fn pointer_on_map(editor: &Editor, pointer: Option<(f32, f32)>) -> bool {
    pointer.is_some_and(|(x, y)| pos_on_map(editor, x, y))
}

impl App {
    pub fn new() -> Self {
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        ui::install_cjk_font(&egui_ctx);
        Self {
            lang: Lang::zh_cn(),
            editor: Editor::default(),
            session: None,
            egui_ctx,
            last_mouse: None,
            right_down: false,
            middle_down: false,
            modifiers: winit::keyboard::ModifiersState::empty(),
            pointer_px: None,
        }
    }

    /// 运行事件循环，直到窗口关闭。
    pub fn run(mut self) -> Result<(), winit::error::EventLoopError> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop.run_app(&mut self)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title(self.lang.t("app.title"))
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));

        let window = Arc::new(event_loop.create_window(attrs).expect("创建窗口失败"));

        self.session = Some(Session::new(
            window,
            self.egui_ctx.clone(),
            &mut self.editor,
        ));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(session) = &mut self.session else {
            return;
        };

        // 先让 egui 处理事件；它消费掉的事件不再传给后续逻辑。
        let consumed = session.on_window_event(&event);

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                session.resize(size.width, size.height);
                session.window().request_redraw();
            }
            WindowEvent::RedrawRequested => {
                session.redraw(&self.lang, &mut self.editor);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.pointer_px = Some((position.x as f32, position.y as f32));
                let on_map = pos_on_map(&self.editor, position.x as f32, position.y as f32);
                // 地图画布上的位移要跟随光标（即使 egui 把画布算作已消费）。
                if on_map || !consumed {
                    session.set_cursor(position.x as f32, position.y as f32);
                    session.update_region_drag(position.x as f32, position.y as f32);
                } else {
                    // 鼠标在界面上：不显示笔刷光标
                    session.clear_cursor();
                }
                // 中键永远不会被界面用到（egui 里没有中键拖动的手势），所以
                // 中键拖动**不看** `consumed`：即使 egui 把事件算作「已消费」，
                // 也要让相机转起来，否则中键会整个失灵。
                if self.editor.view_mode == ViewMode::Map {
                    // 地图模式：右键 / 中键拖动平移经纬图，不动相机。
                    if on_map && (self.middle_down || self.right_down) {
                        if let Some((lx, ly)) = self.last_mouse {
                            session.pan_map(
                                &mut self.editor,
                                (position.x - lx) as f32,
                                (position.y - ly) as f32,
                            );
                        }
                    }
                } else if self.middle_down || (!consumed && self.right_down) {
                    if let Some((lx, ly)) = self.last_mouse {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        // 中键只转「相机本身」：上下 = 俯仰，左右 = 摆头；
                        // 相机坐标一动不动，右键才是绕目标点转球体。
                        if self.middle_down {
                            session.camera.pitch_by(dy);
                            session.camera.yaw_by(dx);
                        } else {
                            use winit::keyboard::ModifiersState as M;
                            if self.modifiers.contains(M::SHIFT) {
                                session.camera.pitch_by(dy);
                            } else if self.modifiers.contains(M::CONTROL) {
                                session.camera.bearing_by(dx);
                            } else {
                                session.camera.orbit(dx, dy);
                            }
                        }
                    }
                }
                self.last_mouse = Some((position.x, position.y));
            }
            WindowEvent::CursorLeft { .. } => {
                // 拖着拖着把鼠标甩出窗口（或切到别的窗口）再回来，
                // 保留旧锚点会让回来后的第一帧吃到几百像素的 dx，视角直接跳走。
                self.last_mouse = None;
                self.pointer_px = None;
                session.clear_cursor();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                // 排查「某个键完全没反应」：`FPE_INPUT=1` 时把每次鼠标键事件连同
                // 「egui 有没有吃掉它」一起打出来，不用再去猜输入层。
                #[cfg(debug_assertions)]
                if std::env::var_os("FPE_INPUT").is_some() {
                    println!("[input] {button:?} pressed={pressed} consumed={consumed}");
                }
                let on_map = pointer_on_map(&self.editor, self.pointer_px);
                if button == MouseButton::Right {
                    // 框选拖拽期间按右键 = 取消这次框选，不转视角。
                    if pressed && session.is_region_dragging() {
                        session.cancel_region_drag();
                        self.right_down = false;
                        self.last_mouse = None;
                    } else {
                        // 在面板上按右键（拖滑块、开菜单）不是转视角：
                        // 否则「在界面上按下、移进视口」会直接开始旋转。
                        // 地图模式下只有落在地图画布上才算平移。
                        self.right_down = if self.editor.view_mode == ViewMode::Map {
                            pressed && on_map
                        } else {
                            pressed && !consumed
                        };
                        // 重新按下时清掉"上一位置"，避免第一帧跳一大段
                        if self.right_down {
                            self.last_mouse = None;
                        }
                    }
                } else if button == MouseButton::Middle {
                    // 中键 = 旋转相机 / 地图平移。界面上没有中键手势，所以不理会
                    // `consumed`，保证无论光标落在视口还是面板上都能操作；
                    // 地图模式下限制在画布内。
                    self.middle_down = if self.editor.view_mode == ViewMode::Map {
                        pressed && on_map
                    } else {
                        pressed
                    };
                    if self.middle_down {
                        self.last_mouse = None;
                    }
                } else if button == MouseButton::Left {
                    // 左键：区域工具下框选球面区域；其它工具刷地形（/画蒙版）。
                    // 点在界面上时交给 egui，不动地形。地图模式下只认画布区域。
                    let allow = if self.editor.view_mode == ViewMode::Map {
                        on_map
                    } else {
                        !consumed
                    };
                    if pressed {
                        if allow {
                            if self.editor.starts_selection() {
                                session.begin_region_drag();
                            } else {
                                session.begin_stroke();
                            }
                        }
                    } else if session.is_region_dragging() {
                        session.end_region_drag(&mut self.editor, &self.lang);
                    } else {
                        session.end_stroke();
                    }
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                use winit::keyboard::{KeyCode, PhysicalKey};
                if !consumed && event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => {
                            // Esc：先取消正在进行的框选，否则清除已定选区。
                            if session.is_region_dragging() {
                                session.cancel_region_drag();
                            } else if self.editor.selection.is_some() {
                                self.editor.selection = None;
                                self.editor.region_notice = None;
                                self.editor.mask_view_dirty = true;
                                self.editor.map_dirty = true;
                            }
                        }
                        PhysicalKey::Code(key)
                            if self.modifiers.contains(winit::keyboard::ModifiersState::CONTROL) =>
                        {
                            match key {
                                KeyCode::KeyZ => self.editor.undo_requested = true,
                                KeyCode::KeyY => self.editor.redo_requested = true,
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                // 以光标下的地表点为焦点缩放（Google Earth 的手感）；地图模式只缩放地图。
                if self.editor.view_mode == ViewMode::Map {
                    if pointer_on_map(&self.editor, self.pointer_px) {
                        session.zoom_map(&mut self.editor, d * 0.8);
                    }
                } else if !consumed {
                    session.zoom_camera(d * 0.8);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(session) = &self.session {
            session.window().request_redraw();
        }
    }
}
