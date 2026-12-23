//! 应用层：编辑器状态与用例。
//!
//! 这一层只依赖领域层（`planet` / `gen` / `edit`），不知道 GPU、窗口、egui 的存在。
//! 界面与渲染都从这里的状态读数据，再把"用户意图"写回成标记位。

use crate::edit::brush::Brush;
use crate::edit::undo::UndoStack;
pub use crate::edit::Tool;
use crate::gen::hydrology::{RiverPreset, RiverSimParams};
use crate::gen::layers::LayerStack;
use crate::gen::region::RegionParams;
use crate::gen::terrain::{
    PlanetKind, TerrainParams, DEFAULT_CONTINENT_COUNT, DEFAULT_LAND_FRACTION,
    DEFAULT_MOUNTAIN_AMOUNT,
};
use crate::planet::bake::ExportPreset;
use crate::planet::equirect::MapView;
use crate::planet::palette::HypsometricScheme;
use crate::planet::region::RegionMask;
use crate::{DEFAULT_FACE_RES, DEFAULT_PLANET_RADIUS_M};

/// 视图模式：星球（3D 球体）、地图（2:1 经纬平面图）与蒙版（热力显示当前图层蒙版权重）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewMode {
    #[default]
    Planet,
    Map,
    Mask,
}

impl ViewMode {
    pub const ALL: [ViewMode; 3] = [ViewMode::Planet, ViewMode::Map, ViewMode::Mask];

    pub fn label_key(self) -> &'static str {
        match self {
            ViewMode::Planet => "view.mode.planet",
            ViewMode::Map => "view.mode.map",
            ViewMode::Mask => "view.mode.mask",
        }
    }

    pub fn debug_name(self) -> &'static str {
        match self {
            ViewMode::Planet => "planet",
            ViewMode::Map => "map",
            ViewMode::Mask => "mask",
        }
    }

    pub fn parse_debug(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "planet" => Some(ViewMode::Planet),
            "map" => Some(ViewMode::Map),
            "mask" => Some(ViewMode::Mask),
            _ => None,
        }
    }
}

/// 一次导出的结果摘要，供状态栏显示。纯数据，与 `export` 适配层解耦。
#[derive(Clone, Debug, PartialEq)]
pub struct ExportSummary {
    pub dir: String,
    pub files: usize,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub total_ms: f32,
    pub bake_ms: f32,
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
    /// 目标陆地比例（0..1）：越大洲越大、海越小（生成时按分位数标定海岸线阈值）。
    pub land_fraction: f32,
    /// 山脉强度（0..1）：缩放板块汇聚边界上的造山带高度。
    pub mountain_amount: f32,
    /// 星球形态：大陆形 / 群岛形 / 盘古大陆。
    pub planet_kind: PlanetKind,
    /// 大陆形星球的大陆块数（1–8）。
    pub continent_count: u32,
    /// 当前显示用的每面高度图分辨率。8192 是最终目标，M1 先用低分辨率。
    pub display_res: u32,
    /// 最终导出分辨率（M5 才真正用到）。
    pub export_res: u32,
    pub seed: u32,
    /// 是否优先用 GPU compute 生成地形；设备/分辨率不支持时自动回退 CPU。
    pub use_gpu: bool,
    /// 最近一次生成耗时（毫秒），由会话写入，供状态栏显示。
    pub gen_ms: Option<f32>,
    /// 最近一次生成是否真的走了 GPU（基础合成在 GPU 上跑）。
    pub gen_on_gpu: bool,
    /// 最近一次生成的河网段数（有向边数），状态栏显示用。
    pub river_edges: usize,
    /// 最近一帧的耗时（毫秒，指数滑动平均），由会话写入。
    pub frame_ms: f32,
    /// 光标命中处的地表海拔（米）；`None` 表示鼠标不在星球上。
    pub hover_elev_m: Option<f32>,
    // --- 视角（与 `render::OrbitCamera` 双向同步，单位：度 / 公里）---
    /// 视点经度。
    pub view_lon_deg: f32,
    /// 视点纬度。
    pub view_lat_deg: f32,
    /// 镜头自身的俯仰：0 = 垂直向下看目标点，正数抬头。
    pub view_pitch_deg: f32,
    /// 镜头自身的摆头：0 = 正前方，正数向右看。
    pub view_yaw_deg: f32,
    /// 滚转：绕视线轴的方位，0 = 正北朝上。
    pub view_bearing_deg: f32,
    /// **相机**到球面目标点的直线距离（公里），可直接填；也是相机离球面的高度。
    pub view_distance_km: f32,
    /// 等效全画幅焦距（毫米）：越大视场越窄（长焦），只改投影、不动相机。
    pub view_focal_mm: f32,
    /// 界面上的视角滑块被改过，需要写回相机（每帧开头 / 结尾各消费一次）。
    pub view_dirty: bool,
    /// 请求重新生成地形（每帧开头消费）。
    pub regenerate: bool,
    /// 是否打开「区域生成」窗口（使用通用选区，窗口内按钮才置 `region_requested`）。
    pub show_region_dialog: bool,
    /// 是否打开「生成选项」窗口（只有窗口里的确认按钮会置 `regenerate`）。
    pub show_generation_options: bool,
    // --- 分层设色（类似 PS 渐变条的色带；只影响着色，不触发重新生成）---
    /// 当前分层设色方案（由色标组成，`pos = 0.5` 是海平面）。
    pub palette: HypsometricScheme,
    /// 方案被改过，需要刷新小地图纹理（GPU 颜色每帧从方案重建 uniform）。
    pub palette_dirty: bool,
    /// 是否打开「分层设色」编辑窗口。
    pub show_palette_editor: bool,
    /// 当前选中的色标下标（编辑窗口用）。
    pub selected_palette_stop: usize,
    /// 方案 JSON 的导入 / 导出路径（相对当前工作目录或绝对路径）。
    pub palette_io_path: String,
    /// 最近一次方案导入 / 导出的提示：`Some((成功, 文案))`。
    pub palette_notice: Option<(bool, String)>,
    // --- 区域生成（框选球面上一块区域 → 随机生成并平滑融合进周边地形）---
    /// 当前框选的球面选区（锚定在球面方向与相机快照上，与屏幕像素无关）。
    pub selection: Option<RegionMask>,
    /// 区域生成参数（种子 / 风格 / 起伏 / 融合带宽度）。
    pub region_params: RegionParams,
    /// 请求执行一次区域生成（每帧开头消费）。
    pub region_requested: bool,
    /// 最近一次区域操作的提示：`Some((成功, 文案))`。
    pub region_notice: Option<(bool, String)>,
    // --- 河流生成（第二步：按流量迭代下切/淤积，可独立重复触发）---
    /// 河流演化参数（流量/降水/下切/淤积/迭代/基准面）。
    pub river_params: RiverSimParams,
    /// 当前选中的演化预设（幼年/壮年/老年）。
    pub river_preset: RiverPreset,
    /// 是否打开「河流生成」窗口。
    pub show_river_options: bool,
    /// 请求执行一次河流生成（每帧开头消费）。
    pub river_requested: bool,
    /// 最近一次河流生成的提示：`Some((成功, 文案))`。
    pub river_notice: Option<(bool, String)>,
    // --- 图层系统（非破坏性图层栈；只有「开启模拟」才写回高度场）---
    /// 图层栈（河流 / 风蚀 / 冰川 + 每层参数与蒙版）。
    pub layers: LayerStack,
    /// 请求执行一次图层模拟（每帧开头消费）。
    pub sim_requested: bool,
    /// 最近一次图层模拟的提示：`Some((成功, 文案))`。
    pub sim_notice: Option<(bool, String)>,
    // --- 视图模式（星球 / 地图 / 蒙版）---
    /// 当前视图模式。
    pub view_mode: ViewMode,
    /// 蒙版模式下手绘时是否擦除（否则叠加绘制）。
    pub mask_erase: bool,
    /// 手绘蒙版的目标权重（0.05..=1）：绘制时把蒙版权重向这个值收敛。
    pub mask_weight: f32,
    /// 蒙版视图纹理需要刷新（图层/蒙版/选区/地形变化时置位）。
    pub mask_view_dirty: bool,
    // --- 地图模式（2:1 经纬平面图）---
    /// 地图缩放与平移状态。
    pub map_view: MapView,
    /// 中央视口矩形（物理像素，`[x0, y0, x1, y1]`），由界面每帧写入。
    pub map_viewport_px: [f32; 4],
    /// 地图纹理需要重新烘焙（高度/调色板/蒙版/选区变化时置位）。
    pub map_dirty: bool,
    /// 地图模式是否叠加显示选中图层的蒙版权重。
    pub map_show_mask: bool,
    /// 地图模式下左键是否改为绘制手绘蒙版（否则刷地形 / 框选）。
    pub map_paint_mask: bool,
    /// 地图模式下光标对应的经纬图参数 `(u, v)`；`None` 表示光标不在图面上。
    pub map_hover_uv: Option<[f32; 2]>,
    /// 请求重置视角。
    pub reset_view: bool,
    /// 请求回正：俯仰归零、正北朝上（位置不变）。
    pub reset_north: bool,
    /// 请求撤销/重做上一步笔画（每帧开头消费）。
    pub undo_requested: bool,
    pub redo_requested: bool,
    /// 笔画级撤销栈。快照由 `edit::undo` 按 64×64 tile 存放，
    /// 所以这里只占「笔刷扫过的面积」那么多内存。
    pub undo: UndoStack,
    /// 导出预设与经纬图宽度。
    pub export_preset: ExportPreset,
    /// 请求开始导出（每帧开头消费）。
    pub export_requested: bool,
    /// 导出线程是否在跑；期间禁用地形编辑，避免和只读快照抢数据。
    pub export_running: bool,
    /// 最近一次导出的摘要（成功时）。
    pub export_result: Option<ExportSummary>,
    /// 最近一次导出的错误（失败时）。
    pub export_error: Option<String>,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            tool: Tool::Raise,
            brush: Brush::default(),
            planet_radius_m: DEFAULT_PLANET_RADIUS_M,
            sea_level_m: 0.0,
            land_fraction: DEFAULT_LAND_FRACTION,
            mountain_amount: DEFAULT_MOUNTAIN_AMOUNT,
            planet_kind: PlanetKind::Continents,
            continent_count: DEFAULT_CONTINENT_COUNT,
            display_res: 2048,
            export_res: DEFAULT_FACE_RES,
            seed: 2026,
            use_gpu: true,
            gen_ms: None,
            gen_on_gpu: false,
            river_edges: 0,
            frame_ms: 0.0,
            hover_elev_m: None,
            // 与 `OrbitCamera::default()` 保持一致：lon = 90° - 34.4°，lat = 20°
            view_lon_deg: 55.6,
            view_lat_deg: 20.05,
            view_pitch_deg: 0.0,
            view_yaw_deg: 0.0,
            view_bearing_deg: 0.0,
            // 目标点在球面，相机在 2.2 R 外 ⇒ 相机在 3.2 R 处垂直俯视。
            view_distance_km: DEFAULT_PLANET_RADIUS_M * 2.2 / 1000.0,
            view_focal_mm: crate::render::camera::DEFAULT_FOCAL_MM,
            view_dirty: false,
            regenerate: false,
            show_region_dialog: false,
            show_generation_options: false,
            palette: HypsometricScheme::default(),
            palette_dirty: false,
            show_palette_editor: false,
            selected_palette_stop: 0,
            palette_io_path: "exports/palette.json".to_string(),
            palette_notice: None,
            selection: None,
            region_params: RegionParams::default(),
            region_requested: false,
            region_notice: None,
            river_params: RiverSimParams::default(),
            river_preset: RiverPreset::Mature,
            show_river_options: false,
            river_requested: false,
            river_notice: None,
            layers: LayerStack::with_defaults(),
            sim_requested: false,
            sim_notice: None,
            view_mode: ViewMode::Planet,
            mask_erase: false,
            mask_weight: 1.0,
            mask_view_dirty: true,
            map_view: MapView::default(),
            map_viewport_px: [0.0; 4],
            map_dirty: true,
            map_show_mask: false,
            map_paint_mask: false,
            map_hover_uv: None,
            reset_view: false,
            reset_north: false,
            undo_requested: false,
            redo_requested: false,
            undo: UndoStack::default(),
            export_preset: ExportPreset::AlbedoHeight,
            export_requested: false,
            export_running: false,
            export_result: None,
            export_error: None,
        }
    }
}

impl Editor {
    /// 由当前界面状态派生出地形生成参数。
    pub fn terrain_params(&self) -> TerrainParams {
        TerrainParams {
            seed: self.seed,
            sea_level: self.sea_level_m,
            land_fraction: self.land_fraction,
            mountain_amount: self.mountain_amount,
            planet_kind: self.planet_kind,
            continent_count: self.continent_count,
            // 侵蚀/水文按米计算，必须跟随星球半径，不能写死地球常数。
            radius_m: self.planet_radius_m,
            ..Default::default()
        }
    }

    /// 换上一套分层设色方案（内置预设 / 导入文件）：规范化、选中第一个色标，
    /// 并标记小地图需要刷新。只影响着色，不触发地形重新生成。
    pub fn replace_palette(&mut self, mut scheme: HypsometricScheme) {
        scheme.normalize();
        self.selected_palette_stop = 0;
        self.palette = scheme;
        self.palette_dirty = true;
    }

    /// 当前左键是否用于绘制当前图层的手绘蒙版：
    /// 蒙版模式始终是；地图模式看「绘制蒙版」开关。
    pub fn paints_mask(&self) -> bool {
        self.view_mode == ViewMode::Mask
            || (self.view_mode == ViewMode::Map && self.map_paint_mask)
    }

    /// 当前左键拖动是否在创建选区（框选）：需要选区工具且不处于蒙版绘制。
    pub fn starts_selection(&self) -> bool {
        self.tool.is_select() && !self.paints_mask()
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
    fn default_view_matches_the_camera_default() {
        // 面板上显示的初值必须就是相机初值，否则第一帧滑块会「跳」到另一个视角。
        let e = Editor::default();
        let mut c = crate::render::camera::OrbitCamera::default();
        c.planet_radius = DEFAULT_PLANET_RADIUS_M;
        c.distance = DEFAULT_PLANET_RADIUS_M * 2.2;
        assert!((e.view_lon_deg - c.lon.to_degrees()).abs() < 0.1);
        assert!((e.view_lat_deg - c.lat.to_degrees()).abs() < 0.1);
        assert!((e.view_pitch_deg - c.pitch.to_degrees()).abs() < 0.1);
        assert!((e.view_yaw_deg - c.yaw.to_degrees()).abs() < 0.1);
        assert!((e.view_bearing_deg - c.bearing.to_degrees()).abs() < 0.1);
        assert!((e.view_distance_km - c.distance / 1000.0).abs() < 0.1 + 1e-6);
        assert!((e.view_focal_mm - c.focal_mm).abs() < 1e-4);
    }

    #[test]
    fn terrain_params_follow_editor() {
        let mut e = Editor::default();
        e.seed = 42;
        e.sea_level_m = -120.0;
        e.land_fraction = 0.6;
        e.mountain_amount = 0.3;
        e.planet_kind = PlanetKind::Archipelago;
        e.continent_count = 7;
        e.planet_radius_m = 3_000_000.0;
        let p = e.terrain_params();
        assert_eq!(p.seed, 42);
        assert_eq!(p.sea_level, -120.0);
        assert_eq!(p.land_fraction, 0.6);
        assert_eq!(p.mountain_amount, 0.3);
        assert_eq!(p.planet_kind, PlanetKind::Archipelago);
        assert_eq!(p.continent_count, 7);
        assert_eq!(p.radius_m, 3_000_000.0);
    }

    #[test]
    fn every_tool_has_a_label_key() {
        for tool in Tool::ALL {
            assert!(tool.label_key().starts_with("tool."));
        }
    }
}
