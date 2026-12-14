//! 地形工具枚举。
//!
//! 放在领域层（而不是 `app::editor`）是因为 `apply_dab` 要用它做分支，
//! 而领域层不能反过来依赖应用层。界面通过 `app::editor::Tool` 间接使用。

/// 当前选中的地形工具。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

    /// 该工具是否已经在 `apply_dab` 里实现。
    ///
    /// `River` 走矢量折线（M5），不直接改高度场。
    pub fn sculpts_height(self) -> bool {
        !matches!(self, Tool::River)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_has_a_label_key() {
        for tool in Tool::ALL {
            assert!(tool.label_key().starts_with("tool."));
        }
    }

    #[test]
    fn only_river_skips_height_sculpting() {
        for tool in Tool::ALL {
            assert_eq!(tool.sculpts_height(), tool != Tool::River);
        }
    }
}
