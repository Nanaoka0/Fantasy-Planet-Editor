//! Fantasy Planet Editor
//!
//! 球面地形生成与编辑工具的库入口。
//!
//! 把核心逻辑放在 lib 里、只让 `main.rs` 负责窗口与事件循环，好处是
//! `cargo test` 可以在没有 GPU / 没有窗口的环境下跑算法测试。

pub mod edit;
pub mod i18n;
pub mod planet;

/// 默认星球半径（米），地球尺度。
pub const DEFAULT_PLANET_RADIUS_M: f32 = 6_371_000.0;

/// 默认每面高度图分辨率。
pub const DEFAULT_FACE_RES: u32 = 8192;

/// 默认 halo 宽度（像素）。
pub const DEFAULT_HALO: u32 = 4;
