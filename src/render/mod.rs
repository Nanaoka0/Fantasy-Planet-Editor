//! GPU 渲染层。
//!
//! 与 `planet` 的区别：`planet` 是纯数据/算法（能单测），
//! `render` 依赖 wgpu，只在真正跑起来时工作。

pub mod camera;
pub mod cursor;
pub mod planet_renderer;
pub mod terrain_gen;

