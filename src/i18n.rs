//! 极简国际化。
//!
//! 设计约束（见 `PROJECT_PLAN.md` §8.5）：
//!  - 界面文案一律走 `t("key")`，代码里不出现中文硬编码；
//!  - 语言包是 JSON，键值都是字符串；
//!  - 中文包**编译期嵌入**（`include_str!`），所以发布版不依赖外部文件；
//!  - 也支持运行时从 `assets/i18n/*.json` 加载，方便用户自己改；
//!  - 缺失键时返回键名本身，并在首次访问时记录一次警告。

use std::collections::HashMap;

/// 一个语言包。
pub struct Lang {
    /// 语言标识，例如 `zh-CN`。
    pub id: String,
    map: HashMap<String, String>,
}

impl Lang {
    /// 内置中文包。
    pub fn zh_cn() -> Self {
        Self::from_json("zh-CN", include_str!("../assets/i18n/zh-CN.json"))
            .expect("内置语言包必须合法")
    }

    /// 从 JSON 文本解析。失败时返回错误信息。
    pub fn from_json(id: &str, json: &str) -> Result<Self, String> {
        let map: HashMap<String, String> =
            serde_json::from_str(json).map_err(|e| format!("语言包解析失败: {e}"))?;
        Ok(Self {
            id: id.to_string(),
            map,
        })
    }

    /// 从磁盘加载语言包。
    pub fn from_file(id: &str, path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("读取语言包失败 {}: {e}", path.display()))?;
        Self::from_json(id, &text)
    }

    /// 取文案。缺失时返回键名，保证界面不会显示空白。
    pub fn t<'a>(&'a self, key: &'a str) -> &'a str {
        match self.map.get(key) {
            Some(s) => s.as_str(),
            None => {
                // 只在缺失时记录，避免每帧刷屏
                static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
                    std::sync::OnceLock::new();
                let set = WARNED.get_or_init(|| std::sync::Mutex::new(Default::default()));
                if let Ok(mut set) = set.lock() {
                    if set.insert(key.to_string()) {
                        eprintln!("[i18n] 缺少文案键: {key}");
                    }
                }
                key
            }
        }
    }

    /// 是否包含某个键（用于测试与校验）。
    pub fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    /// 键数量。
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_pack_parses() {
        let lang = Lang::zh_cn();
        assert_eq!(lang.id, "zh-CN");
        assert!(lang.len() > 20, "语言包太小: {}", lang.len());
    }

    #[test]
    fn required_keys_exist() {
        let lang = Lang::zh_cn();
        // 界面上一定会用到的键，缺一个就会显示成英文键名
        for key in [
            "app.title",
            "brush.radius",
            "brush.strength",
            "brush.hardness",
            "action.export",
            "action.reset_north",
            "action.reset_view",
            "view.title",
            "view.longitude",
            "view.latitude",
            "view.pitch",
            "view.pitch_hint",
            "view.yaw",
            "view.yaw_hint",
            "view.roll",
            "view.distance",
            "view.distance_hint",
            "view.focal",
            "view.focal_hint",
            "status.ready",
            "planet.radius",
            "planet.sea_level",
            "planet.land_fraction",
            "planet.mountain_amount",
            "planet.kind",
            "planet.kind.continents",
            "planet.kind.archipelago",
            "planet.kind.pangaea",
            "planet.continent_count",
            "planet.display_res",
            "planet.use_gpu",
            "planet.regenerate",
            "planet.seed",
            "menu.generate",
            "menu.generate_options",
            "menu.river_options",
            "river.window.title",
            "river.hint",
            "river.preset",
            "river.preset.youthful",
            "river.preset.mature",
            "river.preset.old",
            "river.precip",
            "river.runoff",
            "river.discharge_exp",
            "river.climate",
            "river.incision",
            "river.deposition",
            "river.iterations",
            "river.max_incision",
            "river.bank",
            "river.base_level",
            "river.generate",
            "river.ok",
            "river.no_change",
            "river.busy",
            "river.fail",
            "gen.window.title",
            "gen.confirm",
            "gen.cancel",
            "palette.title",
            "palette.window.title",
            "palette.current",
            "palette.builtin",
            "palette.name",
            "palette.edit",
            "palette.stop",
            "palette.color",
            "palette.position",
            "palette.add_stop",
            "palette.remove_stop",
            "palette.max_stops",
            "palette.hint",
            "palette.path",
            "palette.export",
            "palette.import",
            "palette.export_ok",
            "palette.export_failed",
            "palette.import_ok",
            "palette.import_failed",
            "tool.select",
            "tool.region",
            "menu.file",
            "menu.edit",
            "menu.terrain",
            "menu.view",
            "menu.export",
            "menu.undo",
            "menu.redo",
            "menu.clear_selection",
            "menu.region_dialog",
            "menu.palette",
            "selection.title",
            "selection.none",
            "selection.clear",
            "selection.hint",
            "region.open",
            "region.window.title",
            "region.close",
            "region.need_selection",
            "region.title",
            "region.hint",
            "region.seed",
            "region.random",
            "region.preset",
            "region.preset.hills",
            "region.preset.mountains",
            "region.preset.archipelago",
            "region.preset.plateau",
            "region.preset.basin",
            "region.relief",
            "region.ridge",
            "region.offset",
            "region.blend",
            "region.generate",
            "region.clear",
            "region.none",
            "region.selected",
            "region.busy",
            "region.ok",
            "region.fail",
            "region.too_small",
            "region.no_surface",
            "region.no_selection",
            "region.no_change",
            "menu.layers",
            "menu.add_layer",
            "menu.remove_layer",
            "menu.run_sim",
            "layer.kind.river",
            "layer.kind.wind",
            "layer.kind.glacial",
            "layer.empty",
            "layer.add",
            "layer.remove",
            "layer.up",
            "layer.down",
            "layer.name",
            "layer.strength",
            "layer.wind.direction",
            "layer.wind.intensity",
            "layer.wind.iterations",
            "layer.wind.max_change",
            "layer.wind.seed",
            "layer.glacial.snowline",
            "layer.glacial.intensity",
            "layer.glacial.valley",
            "layer.glacial.max_incision",
            "layer.glacial.lat_falloff",
            "layer.glacial.iterations",
            "layer.glacial.seed",
            "layer.mask.title",
            "layer.mask.source",
            "layer.mask.invert",
            "layer.mask.softness",
            "layer.mask.painted_create",
            "layer.mask.painted_clear",
            "layer.mask.painted_hint",
            "layer.mask.selection_none",
            "layer.mask.elev_min",
            "layer.mask.elev_max",
            "layer.mask.slope_min",
            "layer.mask.slope_max",
            "layer.mask.land_only",
            "mask.source.none",
            "mask.source.selection",
            "mask.source.painted",
            "mask.source.elevation",
            "mask.source.slope",
            "mask.source.landsea",
            "sim.run",
            "sim.hint",
            "sim.dirty",
            "sim.ok",
            "sim.no_change",
            "sim.no_layers",
            "sim.busy",
            "view.mode",
            "view.mode.planet",
            "view.mode.map",
            "view.mode.mask",
            "map.title",
            "map.show_mask",
            "map.paint_mask",
            "map.hint",
            "map.reset",
            "map.zoom",
            "region.too_wide",
            "mask.paint.title",
            "mask.erase",
            "mask.weight",
            "mask.paint.hint",
            "status.mode",
        ] {
            assert!(lang.has(key), "缺少必需键: {key}");
        }

        // 每个工具都必须有文案，否则界面上会出现 `tool.xxx` 这种键名。
        for tool in crate::edit::tool::Tool::ALL {
            assert!(lang.has(tool.label_key()), "缺少工具文案: {}", tool.label_key());
        }
    }

    #[test]
    fn missing_key_falls_back_to_key() {
        let lang = Lang::zh_cn();
        assert_eq!(lang.t("no.such.key"), "no.such.key");
    }

    #[test]
    fn translation_is_not_key() {
        let lang = Lang::zh_cn();
        assert_ne!(lang.t("app.title"), "app.title");
        assert_eq!(lang.t("app.title"), "幻想星球编辑器");
    }

    #[test]
    fn invalid_json_is_error() {
        assert!(Lang::from_json("x", "{ not json }").is_err());
    }
}
