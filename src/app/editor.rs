//! 应用层：编辑器状态与用例。
//!
//! 这一层只依赖领域层（`planet` / `gen` / `edit`），不知道 GPU、窗口、egui 的存在。
//! 界面与渲染都从这里的状态读数据，再把"用户意图"写回成标记位。

use crate::edit::brush::Brush;
use crate::gen::terrain::TerrainParams;
use crate::{DEFAULT_FACE_RES, DEFAULT_PLANET_RADIUS_M};

/// 当前选中的地形工具。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Slope,
    Canyon,
    River,
}

impl Tool {
    pub const ALL: [Tool; 7] = [
        Tool::Raise,
        Tool::Lower,
        Tool::Smooth,
        Tool::Flatten,
        Tool::Slope,
        Tool::Canyon,
        Tool::River,
    ];

    /// 语言包键。
    pub fn label_key(self) -> &'static str {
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
///
/// 界面对它的修改是"直接写字段"，需要触发重活的地方用标记位表达，
/// 由渲染循环在帧首消费——这样界面代码永远不需要持有 `&mut Device`。
#[derive(Debug)]
pub struct Editor {
    pub tool: Tool,
    pub brush: Brush,
    pub planet_radius_m: f32,
    pub sea_level_m: f32,
    /// 当前显示用的每面高度图分辨率。8192 是最终目标，M1 先用低分辨率。
    pub display_res: u32,
    /// 最终导出分辨率（M5 才真正用到）。
    pub export_res: u32,
    pub seed: u32,
    /// 是否优先用 GPU compute 生成地形；设备/分辨率不支持时自动回退 CPU。
    pub use_gpu: bool,
    /// 最近一次生成耗时（毫秒），由会话写入，供状态栏显示。
    pub gen_ms: Option<f32>,
    /// 最近一次生成是否真的走了 GPU。
    pub gen_on_gpu: bool,
    /// 最近一帧的耗时（毫秒，指数滑动平均），由会话写入。
    pub frame_ms: f32,
    /// 光标命中处的地表海拔（米）；`None` 表示鼠标不在星球上。
    pub hover_elev_m: Option<f32>,
    /// 请求重新生成地形（每帧开头消费）。
    pub regenerate: bool,
    /// 请求重置视角。
    pub reset_view: bool,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            tool: Tool::Raise,
            brush: Brush::default(),
            planet_radius_m: DEFAULT_PLANET_RADIUS_M,
            sea_level_m: 0.0,
            display_res: 2048,
            export_res: DEFAULT_FACE_RES,
            seed: 2026,
            use_gpu: true,
            gen_ms: None,
            gen_on_gpu: false,
            frame_ms: 0.0,
            hover_elev_m: None,
            regenerate: false,
            reset_view: false,
        }
    }
}

impl Editor {
    /// 由当前界面状态派生出地形生成参数。
    pub fn terrain_params(&self) -> TerrainParams {
        TerrainParams {
            seed: self.seed,
            sea_level: self.sea_level_m,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_editor_is_consistent() {
        let e = Editor::default();
        assert_eq!(e.display_res, 2048);
        assert_eq!(e.export_res, DEFAULT_FACE_RES);
        assert_eq!(e.planet_radius_m, DEFAULT_PLANET_RADIUS_M);
    }

    #[test]
    fn terrain_params_follow_editor() {
        let mut e = Editor::default();
        e.seed = 42;
        e.sea_level_m = -120.0;
        let p = e.terrain_params();
        assert_eq!(p.seed, 42);
        assert_eq!(p.sea_level, -120.0);
    }

    #[test]
    fn every_tool_has_a_label_key() {
        for tool in Tool::ALL {
            assert!(tool.label_key().starts_with("tool."));
        }
    }
}
