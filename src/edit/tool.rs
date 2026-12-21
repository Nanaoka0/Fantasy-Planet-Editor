//! 地形工具枚举。
//!
//! 放在领域层（而不是 `app::editor`）是因为 `apply_dab` 要用它做分支，
//! 而领域层不能反过来依赖应用层。界面通过 `app::editor::Tool` 间接使用。

/// 当前选中的地形工具。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tool {
    /// 抬升
    Raise,
    /// 降低
    Lower,
    /// 平滑（3×3 邻域）
    Smooth,
    /// 压平到起笔高度
    Flatten,
    /// 沿起笔切向拉出坡度
    Slope,
    /// 峡谷下切（边缘陡、底部平）
    Canyon,
    /// 噪波起伏（对称加减，做粗糙度）
    Noise,
    /// 山脊（只加不减，做尖锐山脊）
    Ridge,
    /// 环形山（中心凹陷 + 环状隆起）
    Crater,
    /// 阶地（把高度吸附到阶梯上）
    Terrace,
    /// 河流（矢量折线，尚未改高度场）
    River,
    /// 区域生成：框选一块球面区域，随机生成地形并与周边平滑融合
    Region,
}

impl Tool {
    pub const ALL: [Tool; 12] = [
        Tool::Raise,
        Tool::Lower,
        Tool::Smooth,
        Tool::Flatten,
        Tool::Slope,
        Tool::Canyon,
        Tool::Noise,
        Tool::Ridge,
        Tool::Crater,
        Tool::Terrace,
        Tool::River,
        Tool::Region,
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
            Tool::Noise => "tool.noise",
            Tool::Ridge => "tool.ridge",
            Tool::Crater => "tool.crater",
            Tool::Terrace => "tool.terrace",
            Tool::River => "tool.river",
            Tool::Region => "tool.region",
        }
    }

    /// 该工具是否已经在 `apply_dab` 里实现。
    ///
    /// `River` 走矢量折线、`Region` 走框选整块生成，都不走逐笔 `apply_dab`。
    pub fn sculpts_height(self) -> bool {
        !matches!(self, Tool::River | Tool::Region)
    }

    /// 是否是区域生成工具（左键拖出矩形选区，而不是刷地形）。
    pub fn is_region(self) -> bool {
        matches!(self, Tool::Region)
    }

    /// 稳定的英文短名（小写），给自动化开关 `FPE_TOOL` 用。
    ///
    /// 不能用 `label_key()` 的后缀：那是界面文案的键，改文案时可能一起变。
    pub fn debug_name(self) -> &'static str {
        match self {
            Tool::Raise => "raise",
            Tool::Lower => "lower",
            Tool::Smooth => "smooth",
            Tool::Flatten => "flatten",
            Tool::Slope => "slope",
            Tool::Canyon => "canyon",
            Tool::Noise => "noise",
            Tool::Ridge => "ridge",
            Tool::Crater => "crater",
            Tool::Terrace => "terrace",
            Tool::River => "river",
            Tool::Region => "region",
        }
    }

    /// 界面分组，用来在长列表里插分隔线。
    pub fn group(self) -> ToolGroup {
        match self {
            Tool::Raise | Tool::Lower | Tool::Smooth | Tool::Flatten | Tool::Slope => {
                ToolGroup::Height
            }
            Tool::Canyon | Tool::Noise | Tool::Ridge | Tool::Crater | Tool::Terrace => {
                ToolGroup::Detail
            }
            Tool::River => ToolGroup::Vector,
            Tool::Region => ToolGroup::Region,
        }
    }
}

/// 工具在界面上的分组。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolGroup {
    /// 基础高度：抬升、降低、平滑、压平、坡度
    Height,
    /// 细节塑造：峡谷、噪波、山脊、环形山、阶地
    Detail,
    /// 矢量要素：河流
    Vector,
    /// 区域生成：框选后随机生成并融合
    Region,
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
    fn only_non_sculpting_tools_skip_height_sculpting() {
        for tool in Tool::ALL {
            assert_eq!(
                tool.sculpts_height(),
                !matches!(tool, Tool::River | Tool::Region)
            );
        }
        assert!(Tool::Region.is_region());
        assert!(!Tool::River.is_region() && !Tool::Raise.is_region());
    }

    #[test]
    fn groups_are_contiguous_in_the_list() {
        // 界面靠「分组变化」插分隔线，分组必须连续出现，否则会插出多条线。
        let mut seen = Vec::new();
        for tool in Tool::ALL {
            let g = tool.group();
            if seen.last() != Some(&g) {
                assert!(!seen.contains(&g), "{:?} 分组被拆成了两段", g);
                seen.push(g);
            }
        }
    }

    #[test]
    fn tool_count_is_stable() {
        assert_eq!(Tool::ALL.len(), 12);
        assert_eq!(Tool::ALL.iter().filter(|t| t.sculpts_height()).count(), 10);
    }

    #[test]
    fn debug_names_are_unique_and_lowercase() {
        let mut seen = Vec::new();
        for tool in Tool::ALL {
            let name = tool.debug_name();
            assert!(
                name.chars().all(|c| c.is_ascii_lowercase()),
                "{name} 不是小写 ASCII"
            );
            assert!(!seen.contains(&name), "调试名重复: {name}");
            seen.push(name);
        }
    }
}
