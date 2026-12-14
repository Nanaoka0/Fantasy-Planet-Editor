//! Fantasy Planet Editor
//!
//! 球面地形生成与编辑工具的库入口。
//!
//! # 分层（洋葱架构，依赖只能向内）
//!
//! | 层 | 模块 | 允许依赖 |
//! |----|------|----------|
//! | 领域层（纯逻辑，无 IO/GPU/UI） | `planet`, `gen`, `edit` | 仅 `glam` / `rayon` |
//! | 应用层（状态与用例） | `app::editor` | 领域层 |
//! | 适配层（wgpu / egui / 文件） | `render`, `ui`, `i18n`, `app::session` | 领域层 + 应用层 |
//! | 组装根 | `main.rs`, `app::App` | 全部 |
//!
//! 把核心逻辑放在 lib 里、只让 `main.rs` 负责启动事件循环，好处是
//! `cargo test` 可以在没有 GPU / 没有窗口的环境下跑算法测试。
//! `tests/architecture.rs` 会强制检查领域层没有反向依赖。

pub mod app;
pub mod edit;
pub mod export;
pub mod gen;
pub mod i18n;
pub mod planet;
pub mod render;
pub mod ui;

/// 默认星球半径（米），地球尺度。
pub const DEFAULT_PLANET_RADIUS_M: f32 = 6_371_000.0;

/// 默认每面高度图分辨率。
pub const DEFAULT_FACE_RES: u32 = 8192;

/// 默认 halo 宽度（像素）。
pub const DEFAULT_HALO: u32 = 4;
