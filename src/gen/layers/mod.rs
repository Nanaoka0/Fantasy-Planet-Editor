//! 图层系统：程序化修改高度场的可开关、可排序、带蒙版的「修改器」。
//!
//! - 图层只保存类型、参数与蒙版，**不直接改高度场**；
//! - 执行入口在 `edit::layers::apply_layers`（按栈顺序在 core 分辨率上跑算法，
//!   把增量按蒙版权重叠加回显示分辨率，并作为一步撤销写回）；
//! - 本模块只依赖 `glam` / `rayon` 与领域层内部模块，保持纯逻辑。
//!
//! 基础内置三种图层：
//! - [`LayerKind::River`]：河流侵蚀与淤积（复用 `gen::hydrology::simulate_rivers`）；
//! - [`LayerKind::Wind`]：风蚀（迎风坡削低、背风坡堆积，见 [`wind`]）；
//! - [`LayerKind::Glacial`]：冰川侵蚀（雪线以上削平山脊、展宽谷底，见 [`glacial`]）。

pub mod glacial;
pub mod mask;
pub mod wind;

pub use mask::{sample_weight_grid, weight_at, weight_grid, MaskSampleCtx};

use crate::gen::hydrology::RiverSimParams;
use crate::planet::mask::RasterMask;

/// 内置图层类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// 河流侵蚀与淤积
    River,
    /// 风蚀（风成搬运）
    Wind,
    /// 冰川侵蚀
    Glacial,
}

impl LayerKind {
    pub const ALL: [LayerKind; 3] = [LayerKind::River, LayerKind::Wind, LayerKind::Glacial];

    pub fn label_key(self) -> &'static str {
        match self {
            LayerKind::River => "layer.kind.river",
            LayerKind::Wind => "layer.kind.wind",
            LayerKind::Glacial => "layer.kind.glacial",
        }
    }

    /// 稳定的英文短名（小写），给自动化开关 `FPE_LAYER` 用。
    pub fn debug_name(self) -> &'static str {
        match self {
            LayerKind::River => "river",
            LayerKind::Wind => "wind",
            LayerKind::Glacial => "glacial",
        }
    }

    pub fn parse_debug(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "river" => Some(LayerKind::River),
            "wind" => Some(LayerKind::Wind),
            "glacial" | "glacier" => Some(LayerKind::Glacial),
            _ => None,
        }
    }

    /// 新建图层时的默认参数。
    pub fn default_params(self) -> LayerParams {
        match self {
            LayerKind::River => LayerParams::River(RiverSimParams::default()),
            LayerKind::Wind => LayerParams::Wind(wind::WindParams::default()),
            LayerKind::Glacial => LayerParams::Glacial(glacial::GlacialParams::default()),
        }
    }

    /// 新建图层时的默认全局强度。
    pub fn default_strength(self) -> f32 {
        match self {
            LayerKind::River => 0.7,
            LayerKind::Wind => 0.6,
            LayerKind::Glacial => 0.6,
        }
    }
}

/// 蒙版来源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskSource {
    /// 全局（无蒙版，权重恒为 1）
    None,
    /// 当前通用选区（`RegionMask`，按边缘羽化）
    Selection,
    /// 手绘栅格蒙版（`RasterMask`）
    Painted,
    /// 海拔区间规则
    Elevation,
    /// 坡度区间规则
    Slope,
    /// 仅陆地 / 仅海洋
    LandSea,
}

impl MaskSource {
    pub const ALL: [MaskSource; 6] = [
        MaskSource::None,
        MaskSource::Selection,
        MaskSource::Painted,
        MaskSource::Elevation,
        MaskSource::Slope,
        MaskSource::LandSea,
    ];

    pub fn label_key(self) -> &'static str {
        match self {
            MaskSource::None => "mask.source.none",
            MaskSource::Selection => "mask.source.selection",
            MaskSource::Painted => "mask.source.painted",
            MaskSource::Elevation => "mask.source.elevation",
            MaskSource::Slope => "mask.source.slope",
            MaskSource::LandSea => "mask.source.landsea",
        }
    }
}

/// 每层独立的蒙版设置。
#[derive(Clone, Debug)]
pub struct LayerMask {
    pub source: MaskSource,
    /// 反选（`1 - 权重`）
    pub invert: bool,
    /// 边缘羽化（0..1）：选区按短边比例、海拔/坡度按区间宽度、陆地/海洋按过渡带。
    pub softness: f32,
    pub elevation_min_m: f32,
    pub elevation_max_m: f32,
    pub slope_min_deg: f32,
    pub slope_max_deg: f32,
    /// `MaskSource::LandSea` 时：true = 仅陆地，false = 仅海洋。
    pub land_only: bool,
    /// 手绘栅格蒙版（按需创建；`MaskSource::Painted` 时使用）。
    pub painted: Option<RasterMask>,
}

impl Default for LayerMask {
    fn default() -> Self {
        Self {
            source: MaskSource::None,
            invert: false,
            softness: 0.25,
            elevation_min_m: 0.0,
            elevation_max_m: 3_500.0,
            slope_min_deg: 0.0,
            slope_max_deg: 45.0,
            land_only: true,
            painted: None,
        }
    }
}

/// 按图层类型分组的参数。
#[derive(Clone, Copy, Debug)]
pub enum LayerParams {
    River(RiverSimParams),
    Wind(wind::WindParams),
    Glacial(glacial::GlacialParams),
}

impl LayerParams {
    pub fn kind(&self) -> LayerKind {
        match self {
            LayerParams::River(_) => LayerKind::River,
            LayerParams::Wind(_) => LayerKind::Wind,
            LayerParams::Glacial(_) => LayerKind::Glacial,
        }
    }
}

/// 一个图层：类型 + 开关 + 全局强度 + 参数 + 蒙版。
#[derive(Clone, Debug)]
pub struct Layer {
    pub id: u64,
    /// 自定义名称；为空时界面显示类型名。
    pub name: String,
    pub kind: LayerKind,
    pub enabled: bool,
    /// 全局权重（0..1）：`最终权重 = strength × 蒙版权重`。
    pub strength: f32,
    pub params: LayerParams,
    pub mask: LayerMask,
}

impl Layer {
    pub fn new(id: u64, kind: LayerKind) -> Self {
        Self {
            id,
            name: String::new(),
            kind,
            enabled: true,
            strength: kind.default_strength(),
            params: kind.default_params(),
            mask: LayerMask::default(),
        }
    }
}

/// 非破坏性图层栈：只保存图层定义；「开启模拟」时才按顺序执行并烘焙。
#[derive(Clone, Debug)]
pub struct LayerStack {
    pub layers: Vec<Layer>,
    pub selected: Option<usize>,
    next_id: u64,
    /// 自上次成功模拟后是否有未应用的修改（参数/蒙版/顺序/开关/增删）。
    pub dirty: bool,
}

impl Default for LayerStack {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            selected: None,
            next_id: 1,
            dirty: false,
        }
    }
}

impl LayerStack {
    /// 默认图层栈：河流、风蚀、冰川各一层（均启用），便于打开就能试「开启模拟」。
    pub fn with_defaults() -> Self {
        let mut s = Self::default();
        s.add(LayerKind::River);
        s.add(LayerKind::Wind);
        s.add(LayerKind::Glacial);
        s.selected = Some(0);
        s.dirty = false;
        s
    }

    /// 追加一个默认参数的新图层并选中它，返回其下标。
    pub fn add(&mut self, kind: LayerKind) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        let idx = self.layers.len();
        self.layers.push(Layer::new(id, kind));
        self.selected = Some(idx);
        self.dirty = true;
        idx
    }

    /// 删除当前选中的图层；返回是否删除了东西。
    pub fn remove_selected(&mut self) -> bool {
        let Some(i) = self.selected else {
            return false;
        };
        if i >= self.layers.len() {
            self.selected = None;
            return false;
        }
        self.layers.remove(i);
        self.selected = if self.layers.is_empty() {
            None
        } else {
            Some(i.min(self.layers.len() - 1))
        };
        self.dirty = true;
        true
    }

    /// 把选中图层上移（`delta = -1`）或下移（`delta = 1`）；返回是否移动了。
    pub fn move_selected(&mut self, delta: i32) -> bool {
        let Some(i) = self.selected else {
            return false;
        };
        let n = self.layers.len();
        if i >= n {
            return false;
        }
        let j = i as i32 + delta;
        if j < 0 || j >= n as i32 {
            return false;
        }
        self.layers.swap(i, j as usize);
        self.selected = Some(j as usize);
        self.dirty = true;
        true
    }

    /// 当前选中的有效下标（越界时夹回，空栈返回 `None`）。
    pub fn selected_index(&self) -> Option<usize> {
        if self.layers.is_empty() {
            None
        } else {
            Some(self.selected.unwrap_or(0).min(self.layers.len() - 1))
        }
    }

    pub fn selected(&self) -> Option<&Layer> {
        self.selected_index().map(|i| &self.layers[i])
    }

    pub fn selected_mut(&mut self) -> Option<&mut Layer> {
        let i = self.selected_index()?;
        Some(&mut self.layers[i])
    }

    /// 已启用的图层数。
    pub fn enabled_count(&self) -> usize {
        self.layers.iter().filter(|l| l.enabled).count()
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_add_remove_reorder_and_selection() {
        let mut s = LayerStack::default();
        assert!(s.selected().is_none());
        assert_eq!(s.add(LayerKind::River), 0);
        assert_eq!(s.add(LayerKind::Wind), 1);
        assert_eq!(s.add(LayerKind::Glacial), 2);
        assert_eq!(s.selected_index(), Some(2));
        assert!(s.dirty);

        // 上移：冰川层移到风蚀前面
        assert!(s.move_selected(-1));
        assert_eq!(s.layers[1].kind, LayerKind::Glacial);
        assert_eq!(s.selected_index(), Some(1));
        assert!(!s.move_selected(-2));
        assert!(!s.move_selected(2));

        assert!(s.remove_selected());
        assert_eq!(s.layers.len(), 2);
        assert_eq!(s.layers[0].kind, LayerKind::River);
        assert_eq!(s.layers[1].kind, LayerKind::Wind);
        assert_eq!(s.selected_index(), Some(1));
        assert_eq!(s.enabled_count(), 2);
    }

    #[test]
    fn default_stack_has_all_three_kinds_enabled() {
        let s = LayerStack::with_defaults();
        assert_eq!(s.layers.len(), 3);
        assert_eq!(s.enabled_count(), 3);
        assert!(!s.dirty);
        for kind in LayerKind::ALL {
            assert!(s.layers.iter().any(|l| l.kind == kind));
        }
    }

    #[test]
    fn layer_kind_debug_names_round_trip() {
        for kind in LayerKind::ALL {
            let name = kind.debug_name();
            assert_eq!(name, name.to_ascii_lowercase());
            assert_eq!(LayerKind::parse_debug(name), Some(kind));
            assert!(kind.label_key().starts_with("layer.kind."));
            assert_eq!(kind.default_params().kind(), kind);
        }
    }

    #[test]
    fn every_mask_source_has_label_key() {
        for src in MaskSource::ALL {
            assert!(src.label_key().starts_with("mask.source."));
        }
    }
}
