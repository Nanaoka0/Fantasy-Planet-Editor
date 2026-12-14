//! 程序入口：只负责启动事件循环。
//!
//! 具体的分层与依赖规则见 `src/lib.rs`。

use fantasy_planet_editor::app::App;

fn main() -> Result<(), winit::error::EventLoopError> {
    App::new().run()
}
