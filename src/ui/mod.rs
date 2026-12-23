//! 表现层：egui 界面。
//!
//! 这一层只读 `app::Editor` 的状态、只写它的字段，不做任何计算。
//! 所有文案走语言包（`i18n`），代码里不出现中文字面量。

use crate::app::editor::{Editor, Tool, ViewMode};
use crate::gen::layers::{LayerKind, LayerParams, MaskSource};
use crate::i18n::Lang;
use crate::planet::bake::ExportPreset;
use crate::planet::equirect::{equirect_uv_from_dir, MapView, TAU};
use crate::planet::mask::{RasterMask, DEFAULT_PAINTED_RES};
use crate::planet::palette::{ColorStop, HypsometricScheme, MAX_STOPS, MIN_STOPS};

/// 在给定矩形里画一条 256 级渐变（来自当前分层设色方案）。
fn paint_gradient(painter: &egui::Painter, rect: egui::Rect, palette: &HypsometricScheme) {
    let n = 160usize;
    let w = rect.width() / n as f32;
    painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(10, 12, 16));
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let rgb = crate::planet::material::to_rgb8(palette.sample(t));
        let x0 = rect.left() + i as f32 * w;
        let r = egui::Rect::from_min_max(
            egui::pos2(x0, rect.top()),
            egui::pos2((x0 + w + 0.6).min(rect.right()), rect.bottom()),
        );
        painter.rect_filled(r, 0.0, egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
    }
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 78, 90)),
        egui::StrokeKind::Inside,
    );
}

/// 只读渐变预览条（右侧面板 / 方案窗口用）。

/// 在渐变条上找离光标最近的色标（命中半径 14 px）。
fn nearest_palette_stop(stops: &[ColorStop], rect: egui::Rect, px: f32) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, s) in stops.iter().enumerate() {
        let x = rect.left() + s.pos * rect.width();
        let d = (px - x).abs();
        if d <= 14.0 && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((i, d));
        }
    }
    best.map(|(i, _)| i)
}

/// 简单的非零随机种子（时间纳秒做整数哈希，不引入额外依赖）。
fn random_seed() -> u32 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_9ABC_DEF0);
    let mut x = (nanos as u32) ^ ((nanos >> 32) as u32).wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    if x == 0 {
        1
    } else {
        x
    }
}

/// 右侧图层面板：图层栈（增/删/开关/排序/选中）、选中图层参数与蒙版、「开启模拟」按钮。
fn draw_layers_panel(ui: &mut egui::Ui, lang: &Lang, editor: &mut Editor) {
    ui.heading(lang.t("panel.layers"));
    ui.horizontal(|ui| {
        let can_sim = editor.layers.enabled_count() > 0
            && !editor.export_running
            && !editor.export_requested
            && !editor.sim_requested;
        if ui
            .add_enabled(can_sim, egui::Button::new(lang.t("sim.run")))
            .on_hover_text(lang.t("sim.hint"))
            .clicked()
        {
            editor.sim_requested = true;
        }
        if editor.layers.dirty {
            ui.colored_label(egui::Color32::from_rgb(230, 180, 110), lang.t("sim.dirty"));
        }
    });
    if let Some((ok, msg)) = &editor.sim_notice {
        let color = if *ok {
            egui::Color32::from_rgb(120, 200, 140)
        } else {
            egui::Color32::from_rgb(230, 120, 110)
        };
        ui.colored_label(color, msg);
    }
    ui.add_space(4.0);

    // --- 图层列表 ---
    if editor.layers.layers.is_empty() {
        ui.label(lang.t("layer.empty"));
    } else {
        let n = editor.layers.layers.len();
        let mut any_changed = false;
        let mut new_selected = editor.layers.selected;
        for i in 0..n {
            let layer = &mut editor.layers.layers[i];
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut layer.enabled, "")
                    .on_hover_text(lang.t("layer.kind.river"))
                    .changed()
                {
                    any_changed = true;
                }
                let title = if layer.name.trim().is_empty() {
                    lang.t(layer.kind.label_key()).to_string()
                } else {
                    layer.name.clone()
                };
                let label = format!("{}. {}", i + 1, title);
                if ui.selectable_label(new_selected == Some(i), label).clicked() {
                    new_selected = Some(i);
                }
            });
        }
        if new_selected != editor.layers.selected {
            editor.layers.selected = new_selected;
            editor.mask_view_dirty = true;
        }
        if any_changed {
            editor.layers.dirty = true;
            editor.mask_view_dirty = true;
        }
    }

    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("layer_add_kind")
            .selected_text(lang.t("layer.add"))
            .width(92.0)
            .show_ui(ui, |ui| {
                for kind in LayerKind::ALL {
                    if ui.button(lang.t(kind.label_key())).clicked() {
                        editor.layers.add(kind);
                        editor.mask_view_dirty = true;
                        ui.close();
                    }
                }
            });
        if ui
            .add_enabled(
                editor.layers.selected_index().is_some(),
                egui::Button::new(lang.t("layer.remove")),
            )
            .clicked()
        {
            editor.layers.remove_selected();
            editor.mask_view_dirty = true;
        }
    });
    let sel = editor.layers.selected_index();
    let can_up = sel.is_some_and(|i| i > 0);
    let can_down = sel.is_some_and(|i| i + 1 < editor.layers.layers.len());
    ui.horizontal(|ui| {
        if ui
            .add_enabled(can_up, egui::Button::new(lang.t("layer.up")))
            .clicked()
        {
            editor.layers.move_selected(-1);
            editor.mask_view_dirty = true;
        }
        if ui
            .add_enabled(can_down, egui::Button::new(lang.t("layer.down")))
            .clicked()
        {
            editor.layers.move_selected(1);
            editor.mask_view_dirty = true;
        }
    });

    // --- 选中图层参数与蒙版 ---
    if let Some(idx) = editor.layers.selected_index() {
        ui.separator();
        let mut changed = false;
        {
            let layer = &mut editor.layers.layers[idx];
            ui.horizontal(|ui| {
                ui.label(lang.t("layer.name"));
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut layer.name).desired_width(130.0))
                    .changed();
            });
            ui.label(lang.t("layer.strength"));
            changed |= ui
                .add(egui::Slider::new(&mut layer.strength, 0.0..=1.0))
                .changed();

            // --- 每层独立蒙版（放在参数列表之前，避免被长参数区挤到面板外）---
            ui.separator();
            ui.label(lang.t("layer.mask.title"));
            ui.horizontal(|ui| {
                ui.label(lang.t("layer.mask.source"));
                egui::ComboBox::from_id_salt("layer_mask_source")
                    .selected_text(lang.t(layer.mask.source.label_key()))
                    .show_ui(ui, |ui| {
                        for src in MaskSource::ALL {
                            changed |= ui
                                .selectable_value(
                                    &mut layer.mask.source,
                                    src,
                                    lang.t(src.label_key()),
                                )
                                .changed();
                        }
                    });
            });
            changed |= ui
                .checkbox(&mut layer.mask.invert, lang.t("layer.mask.invert"))
                .changed();
            ui.label(lang.t("layer.mask.softness"));
            changed |= ui
                .add(egui::Slider::new(&mut layer.mask.softness, 0.0..=1.0))
                .changed();
            match layer.mask.source {
                MaskSource::None => {}
                MaskSource::Selection => {
                    if editor.selection.is_none() {
                        ui.colored_label(
                            egui::Color32::from_rgb(230, 180, 110),
                            lang.t("layer.mask.selection_none"),
                        );
                    }
                }
                MaskSource::Painted => {
                    if layer.mask.painted.is_none() {
                        if ui.button(lang.t("layer.mask.painted_create")).clicked() {
                            layer.mask.painted = Some(RasterMask::new(DEFAULT_PAINTED_RES));
                            changed = true;
                        }
                    } else if ui.button(lang.t("layer.mask.painted_clear")).clicked() {
                        if let Some(m) = &mut layer.mask.painted {
                            m.clear();
                        }
                        changed = true;
                    }
                    ui.small(lang.t("layer.mask.painted_hint"));
                }
                MaskSource::Elevation => {
                    ui.label(lang.t("layer.mask.elev_min"));
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut layer.mask.elevation_min_m, -4_000.0..=8_000.0)
                                .suffix(" m"),
                        )
                        .changed();
                    ui.label(lang.t("layer.mask.elev_max"));
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut layer.mask.elevation_max_m, -4_000.0..=8_000.0)
                                .suffix(" m"),
                        )
                        .changed();
                }
                MaskSource::Slope => {
                    ui.label(lang.t("layer.mask.slope_min"));
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut layer.mask.slope_min_deg, 0.0..=90.0)
                                .suffix("°"),
                        )
                        .changed();
                    ui.label(lang.t("layer.mask.slope_max"));
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut layer.mask.slope_max_deg, 0.0..=90.0)
                                .suffix("°"),
                        )
                        .changed();
                }
                MaskSource::LandSea => {
                    changed |= ui
                        .checkbox(&mut layer.mask.land_only, lang.t("layer.mask.land_only"))
                        .changed();
                }
            }

            match &mut layer.params {
                LayerParams::River(p) => {
                    ui.separator();
                    ui.label(lang.t("river.precip"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.flow.precipitation_scale, 0.1..=5.0).logarithmic(true))
                        .changed();
                    ui.label(lang.t("river.runoff"));
                    changed |= ui.add(egui::Slider::new(&mut p.flow.runoff, 0.05..=1.0)).changed();
                    ui.label(lang.t("river.discharge_exp"));
                    changed |= ui.add(egui::Slider::new(&mut p.flow.discharge_exp, 0.5..=1.5)).changed();
                    changed |= ui
                        .checkbox(&mut p.flow.use_climate, lang.t("river.climate"))
                        .changed();
                    ui.label(lang.t("river.incision"));
                    changed |= ui.add(egui::Slider::new(&mut p.incision_rate, 0.0..=1.0)).changed();
                    ui.label(lang.t("river.deposition"));
                    changed |= ui.add(egui::Slider::new(&mut p.deposition_rate, 0.0..=1.0)).changed();
                    ui.label(lang.t("river.iterations"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.iterations, 1..=20).integer())
                        .changed();
                    ui.label(lang.t("river.max_incision"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.max_incision_m, 5.0..=600.0).suffix(" m"))
                        .changed();
                    ui.label(lang.t("river.bank"));
                    changed |= ui.add(egui::Slider::new(&mut p.bank_ratio, 0.8..=4.0)).changed();
                    changed |= ui
                        .checkbox(&mut p.respect_base_level, lang.t("river.base_level"))
                        .changed();
                }
                LayerParams::Wind(p) => {
                    ui.separator();
                    ui.label(lang.t("layer.wind.direction"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.direction_deg, 0.0..=360.0).suffix("°"))
                        .changed();
                    ui.label(lang.t("layer.wind.intensity"));
                    changed |= ui.add(egui::Slider::new(&mut p.intensity, 0.0..=1.0)).changed();
                    ui.label(lang.t("layer.wind.iterations"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.iterations, 1..=8).integer())
                        .changed();
                    ui.label(lang.t("layer.wind.max_change"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.max_change_m, 20.0..=2_000.0).suffix(" m"))
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label(lang.t("layer.wind.seed"));
                        changed |= ui.add(egui::DragValue::new(&mut p.seed).speed(1.0)).changed();
                    });
                }
                LayerParams::Glacial(p) => {
                    ui.separator();
                    ui.label(lang.t("layer.glacial.snowline"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.snowline_m, 300.0..=5_500.0).suffix(" m"))
                        .changed();
                    ui.label(lang.t("layer.glacial.intensity"));
                    changed |= ui.add(egui::Slider::new(&mut p.intensity, 0.0..=1.0)).changed();
                    ui.label(lang.t("layer.glacial.valley"));
                    changed |= ui.add(egui::Slider::new(&mut p.valley_widen, 0.0..=1.0)).changed();
                    ui.label(lang.t("layer.glacial.max_incision"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.max_incision_m, 20.0..=1_500.0).suffix(" m"))
                        .changed();
                    ui.label(lang.t("layer.glacial.lat_falloff"));
                    changed |= ui.add(egui::Slider::new(&mut p.lat_falloff, 0.0..=1.0)).changed();
                    ui.label(lang.t("layer.glacial.iterations"));
                    changed |= ui
                        .add(egui::Slider::new(&mut p.iterations, 1..=8).integer())
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label(lang.t("layer.glacial.seed"));
                        changed |= ui.add(egui::DragValue::new(&mut p.seed).speed(1.0)).changed();
                    });
                }
            }
        }
        if changed {
            editor.layers.dirty = true;
            editor.mask_view_dirty = true;
        }
    }
}

/// 中央地图视图：在 2:1 经纬图上绘制烘焙纹理、经纬网、选区轮廓与笔刷圆环。
///
/// 同时把中央视口矩形（物理像素）写回 `editor.map_viewport_px`，供输入层把光标
/// 映射成球面方向（刷地形 / 框选 / 蒙版绘制）以及右键平移、滚轮缩放。
fn draw_map_view(
    ui: &mut egui::Ui,
    lang: &Lang,
    editor: &mut Editor,
    map_tex: Option<&egui::TextureHandle>,
) {
    let rect = ui.max_rect();
    let ppp = ui.ctx().pixels_per_point().max(0.01);
    let vp = [
        rect.min.x * ppp,
        rect.min.y * ppp,
        rect.max.x * ppp,
        rect.max.y * ppp,
    ];
    editor.map_viewport_px = vp;
    editor.map_view.clamp(vp);
    let img_px = editor.map_view.image_rect(vp);
    let img = egui::Rect::from_min_max(
        egui::pos2(img_px[0] / ppp, img_px[1] / ppp),
        egui::pos2(img_px[2] / ppp, img_px[3] / ppp),
    );
    let painter = ui.painter();
    painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(8, 12, 18));
    if let Some(tex) = map_tex {
        painter.image(
            tex.id(),
            img,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
    } else {
        painter.rect_filled(img, 0.0, egui::Color32::from_rgb(18, 36, 54));
    }

    let uv_to_pt = |u: f32, v: f32| -> egui::Pos2 {
        egui::pos2(
            (img_px[0] + u * (img_px[2] - img_px[0])) / ppp,
            (img_px[1] + v * (img_px[3] - img_px[1])) / ppp,
        )
    };

    // 经纬网：每 30° 一条（经线 12 等分、纬线 6 等分）。
    let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 26));
    for k in 1..12 {
        let u = k as f32 / 12.0;
        painter.line_segment([uv_to_pt(u, 0.0), uv_to_pt(u, 1.0)], grid_stroke);
    }
    for k in 1..6 {
        let v = k as f32 / 6.0;
        painter.line_segment([uv_to_pt(0.0, v), uv_to_pt(1.0, v)], grid_stroke);
    }
    painter.rect_stroke(
        img,
        0.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(86, 102, 114)),
        egui::StrokeKind::Inside,
    );

    // 选区轮廓：球面边界采样点 → 经纬坐标 → 屏幕折线（跨日期变更线处断开）。
    if let Some(sel) = &editor.selection {
        let accent = egui::Color32::from_rgb(255, 196, 64);
        let stroke = egui::Stroke::new(1.8, accent);
        let pts: Vec<(f32, f32)> = sel
            .sample_boundary(180)
            .into_iter()
            .map(|d| equirect_uv_from_dir(d))
            .collect();
        let n = pts.len();
        for i in 0..n {
            let (u0, v0) = pts[i];
            let (u1, v1) = pts[(i + 1) % n];
            if (u1 - u0).abs() > 0.5 {
                continue; // 跨日期变更线
            }
            painter.line_segment([uv_to_pt(u0, v0), uv_to_pt(u1, v1)], stroke);
        }
    }

    // 笔刷圆环：角半径换算成图上像素半径（2:1 图横向 TAU、纵向 PI，半径一致）。
    if let Some([u, v]) = editor.map_hover_uv {
        let c = uv_to_pt(u, v);
        let radius_rad = editor.brush.angular_radius(editor.planet_radius_m);
        let r_px = radius_rad * img.width() / TAU;
        let color = if editor.paints_mask() {
            egui::Color32::from_rgb(255, 170, 90)
        } else {
            egui::Color32::from_rgb(255, 236, 190)
        };
        painter.circle_stroke(c, r_px.max(2.0), egui::Stroke::new(1.4, color));
        painter.circle_filled(c, 1.6, color);
    }

    // 底部提示：平移 / 缩放操作。
    painter.text(
        egui::pos2(rect.left() + 10.0, rect.bottom() - 8.0),
        egui::Align2::LEFT_BOTTOM,
        lang.t("map.hint"),
        egui::FontId::proportional(12.0),
        egui::Color32::from_rgba_unmultiplied(200, 214, 224, 180),
    );
}

/// 右侧上下文面板：通用选区（任意工具下都显示选区状态与入口）。
fn draw_selection_panel(ui: &mut egui::Ui, lang: &Lang, editor: &mut Editor) {
    ui.heading(lang.t("selection.title"));
    match &editor.selection {
        Some(mask) => {
            let (w, h) = mask.size_deg();
            ui.label(format!(
                "{}: {:.1}° × {:.1}°",
                lang.t("region.selected"),
                w,
                h
            ));
        }
        None => {
            ui.label(lang.t("selection.none"));
        }
    }
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                editor.selection.is_some(),
                egui::Button::new(lang.t("selection.clear")),
            )
            .clicked()
        {
            editor.selection = None;
            editor.region_notice = None;
            editor.mask_view_dirty = true;
            editor.map_dirty = true;
        }
        if ui.button(lang.t("region.open")).clicked() {
            editor.show_region_dialog = true;
        }
    });
    ui.label(lang.t("selection.hint"));
    if let Some((ok, msg)) = &editor.region_notice {
        let color = if *ok {
            egui::Color32::from_rgb(120, 200, 140)
        } else {
            egui::Color32::from_rgb(230, 120, 110)
        };
        ui.colored_label(color, msg);
    }
}

/// 绘制整个界面（顶栏 / 左侧工具栏 / 右侧视角与导出 / 底部状态栏 / 小地图）。
pub fn draw_ui(
    root: &mut egui::Ui,
    lang: &Lang,
    editor: &mut Editor,
    minimap: Option<&egui::TextureHandle>,
    map_tex: Option<&egui::TextureHandle>,
) {
    // 导出过程中禁用一切会写高度场的按钮（后台线程正持有只读快照）。
    let export_busy = editor.export_running || editor.export_requested;
    let ctx = root.ctx().clone();
    egui::Panel::top("topbar").show(root, |ui| {
        ui.horizontal(|ui| {
            ui.heading(lang.t("app.title"));
            ui.label(lang.t("app.subtitle"));
            ui.separator();
            // 生成选项放进顶栏的「生成」菜单；窗口里点确认才会生成。
            // MenuBar 会占满可用宽度，必须放进固定宽度的子区域，否则后面的
            // 顶栏按钮会被挤到窗口外。
            ui.allocate_ui_with_layout(
                egui::vec2(260.0, ui.available_height()),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    egui::MenuBar::new().ui(ui, |ui| {
                        ui.menu_button(lang.t("menu.file"), |ui| {
                            if ui
                                .add_enabled(
                                    !export_busy,
                                    egui::Button::new(lang.t("menu.export")),
                                )
                                .clicked()
                            {
                                editor.export_requested = true;
                                ui.close();
                            }
                        });
                        ui.menu_button(lang.t("menu.edit"), |ui| {
                            if ui
                                .add_enabled(
                                    editor.undo.can_undo() && !export_busy,
                                    egui::Button::new(lang.t("menu.undo")),
                                )
                                .clicked()
                            {
                                editor.undo_requested = true;
                                ui.close();
                            }
                            if ui
                                .add_enabled(
                                    editor.undo.can_redo() && !export_busy,
                                    egui::Button::new(lang.t("menu.redo")),
                                )
                                .clicked()
                            {
                                editor.redo_requested = true;
                                ui.close();
                            }
                            ui.separator();
                            if ui
                                .add_enabled(
                                    editor.selection.is_some(),
                                    egui::Button::new(lang.t("menu.clear_selection")),
                                )
                                .clicked()
                            {
                                editor.selection = None;
                                editor.region_notice = None;
                                editor.mask_view_dirty = true;
                                editor.map_dirty = true;
                                ui.close();
                            }
                        });
                        ui.menu_button(lang.t("menu.terrain"), |ui| {
                            if ui.button(lang.t("menu.generate_options")).clicked() {
                                editor.show_generation_options = true;
                                ui.close();
                            }
                            if ui.button(lang.t("menu.river_options")).clicked() {
                                editor.show_river_options = true;
                                ui.close();
                            }
                            ui.separator();
                            if ui.button(lang.t("menu.region_dialog")).clicked() {
                                editor.show_region_dialog = true;
                                ui.close();
                            }
                        });
                        ui.menu_button(lang.t("menu.layers"), |ui| {
                            if ui
                                .add_enabled(
                                    editor.layers.enabled_count() > 0
                                        && !export_busy
                                        && !editor.sim_requested,
                                    egui::Button::new(lang.t("menu.run_sim")),
                                )
                                .on_hover_text(lang.t("sim.hint"))
                                .clicked()
                            {
                                editor.sim_requested = true;
                                ui.close();
                            }
                            ui.separator();
                            for kind in LayerKind::ALL {
                                if ui.button(lang.t(kind.label_key())).clicked() {
                                    editor.layers.add(kind);
                                    editor.mask_view_dirty = true;
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui
                                .add_enabled(
                                    editor.layers.selected_index().is_some(),
                                    egui::Button::new(lang.t("menu.remove_layer")),
                                )
                                .clicked()
                            {
                                editor.layers.remove_selected();
                                editor.mask_view_dirty = true;
                                ui.close();
                            }
                        });
                        ui.menu_button(lang.t("menu.view"), |ui| {
                            for mode in ViewMode::ALL {
                                if ui
                                    .add(egui::Button::new(lang.t(mode.label_key())).selected(editor.view_mode == mode))
                                    .clicked()
                                {
                                    editor.view_mode = mode;
                                    editor.mask_view_dirty = true;
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui.button(lang.t("menu.palette")).clicked() {
                                editor.show_palette_editor = true;
                                ui.close();
                            }
                            ui.separator();
                            if ui.button(lang.t("action.reset_north")).clicked() {
                                editor.reset_north = true;
                                ui.close();
                            }
                            if ui.button(lang.t("action.reset_view")).clicked() {
                                editor.reset_view = true;
                                ui.close();
                            }
                        });
                    });
                },
            );
            ui.separator();
            if ui
                .add_enabled(!export_busy, egui::Button::new(lang.t("action.export")))
                .on_hover_text(lang.t("export.hint"))
                .clicked()
            {
                editor.export_requested = true;
            }
            if editor.export_running {
                ui.spinner();
                ui.label(lang.t("status.exporting"));
            }
            if ui
                .add_enabled(
                    editor.undo.can_undo() && !export_busy,
                    egui::Button::new(lang.t("action.undo")),
                )
                .on_hover_text("Ctrl+Z")
                .clicked()
            {
                editor.undo_requested = true;
            }
            if ui
                .add_enabled(
                    editor.undo.can_redo() && !export_busy,
                    egui::Button::new(lang.t("action.redo")),
                )
                .on_hover_text("Ctrl+Y")
                .clicked()
            {
                editor.redo_requested = true;
            }
            ui.separator();
            if ui
                .button(lang.t("action.reset_north"))
                .on_hover_text(lang.t("view.hint"))
                .clicked()
            {
                editor.reset_north = true;
            }
            if ui.button(lang.t("action.reset_view")).clicked() {
                editor.reset_view = true;
            }
        });
    });

    // 注意：面板的顺序 = 从父 Ui 里切空间的顺序。底部状态栏先声明，
    // 才能拿到整行满宽；若放在左/右面板之后，宽度只剩中间那一块。
    egui::Panel::bottom("status")
        .exact_size(28.0)
        .show(root, |ui| {
            ui.horizontal(|ui| {
                ui.separator();
                ui.label(format!(
                    "{}: {}",
                    lang.t("status.mode"),
                    lang.t(editor.view_mode.label_key())
                ));
                ui.separator();
                ui.label(format!(
                    "{} · {}",
                    lang.t("status.ready"),
                    lang.t("status.stage")
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {:.0} km",
                    lang.t("planet.radius"),
                    editor.planet_radius_m / 1000.0
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {}² × 6（目标 {}²）",
                    lang.t("planet.resolution"),
                    editor.display_res,
                    editor.export_res
                ));
                ui.separator();
                let gen_text = match editor.gen_ms {
                    Some(ms) => format!(
                        "{}: {:.0} ms ({})",
                        lang.t("status.gen"),
                        ms,
                        if editor.gen_on_gpu {
                            lang.t("status.gpu")
                        } else {
                            lang.t("status.cpu")
                        }
                    ),
                    None => format!("{}: -", lang.t("status.gen")),
                };
                ui.label(gen_text);
                ui.separator();
                if editor.export_running {
                    ui.label(format!(
                        "{}: {}×{}",
                        lang.t("status.exporting"),
                        editor.export_res.max(2),
                        editor.export_res.max(2) / 2
                    ));
                } else if let Some(err) = &editor.export_error {
                    ui.colored_label(
                        egui::Color32::from_rgb(230, 120, 110),
                        format!("{}: {err}", lang.t("export.failed")),
                    );
                } else if let Some(r) = &editor.export_result {
                    ui.label(format!(
                        "{}: {} {} · {:.1} MB · {:.0} ms",
                        lang.t("export.done"),
                        r.files,
                        lang.t("export.files"),
                        r.bytes as f64 / (1024.0 * 1024.0),
                        r.total_ms
                    ));
                } else {
                    ui.label(format!("{}: -", lang.t("status.export")));
                }
                ui.separator();
                match editor.hover_elev_m {
                    Some(m) => {
                        ui.label(format!("{}: {:+.0} m", lang.t("status.elevation"), m))
                    }
                    None => ui.label(format!("{}: —", lang.t("status.elevation"))),
                };
                ui.separator();
                let fps = if editor.frame_ms > 0.0 {
                    1000.0 / editor.frame_ms
                } else {
                    0.0
                };
                ui.label(format!(
                    "{}: {:.0} ({:.1} ms)",
                    lang.t("status.fps"),
                    fps,
                    editor.frame_ms
                ));
                ui.separator();
                ui.label(lang.t("hint.right_drag"));
                ui.separator();
                ui.label(lang.t("hint.scroll_zoom"));
            });
        });

    egui::Panel::left("tools").show(root, |ui| {
        ui.heading(lang.t("panel.tools"));
        ui.add_space(4.0);

        let mut last_group = None;
        for tool in Tool::ALL {
            if last_group.is_some_and(|g| g != tool.group()) {
                ui.separator();
            }
            last_group = Some(tool.group());
            ui.selectable_value(&mut editor.tool, tool, lang.t(tool.label_key()));
        }

        ui.separator();
        ui.add_space(4.0);

        ui.label(lang.t("brush.radius"));
        ui.add(
            egui::Slider::new(&mut editor.brush.radius_m, 1_000.0..=1_000_000.0)
                .logarithmic(true)
                .suffix(" m"),
        );

        ui.label(lang.t("brush.strength"));
        ui.add(egui::Slider::new(&mut editor.brush.strength, 1.0..=5_000.0).logarithmic(true));

        ui.label(lang.t("brush.hardness"));
        ui.add(egui::Slider::new(&mut editor.brush.hardness, 0.0..=0.99));

        if editor.view_mode == ViewMode::Mask {
            ui.separator();
            ui.heading(lang.t("mask.paint.title"));
            ui.checkbox(&mut editor.mask_erase, lang.t("mask.erase"));
            ui.label(lang.t("mask.weight"));
            ui.add(egui::Slider::new(&mut editor.mask_weight, 0.05..=1.0));
            ui.small(lang.t("mask.paint.hint"));
        }
        if editor.view_mode == ViewMode::Map && editor.map_paint_mask {
            ui.label(lang.t("mask.weight"));
            ui.add(egui::Slider::new(&mut editor.mask_weight, 0.05..=1.0));
        }

        if editor.view_mode == ViewMode::Map {
            ui.separator();
            ui.heading(lang.t("map.title"));
            if ui
                .checkbox(&mut editor.map_show_mask, lang.t("map.show_mask"))
                .changed()
            {
                editor.map_dirty = true;
            }
            if ui
                .checkbox(&mut editor.map_paint_mask, lang.t("map.paint_mask"))
                .changed()
                && editor.map_paint_mask
            {
                // 开始画蒙版时自动打开叠加显示，否则画了看不见。
                editor.map_show_mask = true;
                editor.map_dirty = true;
            }
            if editor.map_paint_mask {
                ui.checkbox(&mut editor.mask_erase, lang.t("mask.erase"));
            }
            ui.label(format!("{}: {:.1}×", lang.t("map.zoom"), editor.map_view.zoom));
            if ui.button(lang.t("map.reset")).clicked() {
                editor.map_view = MapView::default();
                editor.map_view.clamp(editor.map_viewport_px);
            }
        }
    });

    egui::Panel::right("planet").show(root, |ui| {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
        ui.add_space(4.0);
        draw_selection_panel(ui, lang, editor);
        ui.separator();
        draw_layers_panel(ui, lang, editor);
        ui.separator();
        ui.heading(lang.t("view.title"));
        ui.add_space(4.0);

        let mut view_changed = false;
        ui.label(lang.t("view.longitude"));
        view_changed |= ui
            .add(egui::Slider::new(&mut editor.view_lon_deg, -180.0..=180.0).suffix("°"))
            .changed();
        ui.label(lang.t("view.latitude"));
        view_changed |= ui
            .add(egui::Slider::new(&mut editor.view_lat_deg, -90.0..=90.0).suffix("°"))
            .changed();
        ui.label(lang.t("view.pitch"));
        view_changed |= ui
            .add(egui::Slider::new(&mut editor.view_pitch_deg, -90.0..=90.0).suffix("°"))
            .on_hover_text(lang.t("view.pitch_hint"))
            .changed();
        ui.label(lang.t("view.yaw"));
        view_changed |= ui
            .add(egui::Slider::new(&mut editor.view_yaw_deg, -180.0..=180.0).suffix("°"))
            .on_hover_text(lang.t("view.yaw_hint"))
            .changed();
        ui.label(lang.t("view.roll"));
        view_changed |= ui
            .add(egui::Slider::new(&mut editor.view_bearing_deg, -180.0..=180.0).suffix("°"))
            .changed();
        // 相机到球面目标点的直线距离（公里）；目标点永远在球面上，所以这也是相机海拔。
        ui.label(lang.t("view.distance"));
        let max_dist_km = editor.planet_radius_m * 30.0 / 1000.0;
        let dkm = editor.view_distance_km;
        let dspeed = (dkm * 0.01).clamp(0.05, 500.0);
        view_changed |= ui
            .add_sized(
                [ui.available_width(), 20.0],
                egui::DragValue::new(&mut editor.view_distance_km)
                    .speed(dspeed)
                    .range(0.0..=max_dist_km)
                    .max_decimals(1)
                    .suffix(" km"),
            )
            .on_hover_text(lang.t("view.distance_hint"))
            .changed();
        // 焦距只改视场（投影），不动相机位置，也不改变上面的相机距离。
        ui.label(lang.t("view.focal"));
        view_changed |= ui
            .add(
                egui::Slider::new(&mut editor.view_focal_mm, 10.0..=400.0)
                    .logarithmic(true)
                    .suffix(" mm"),
            )
            .on_hover_text(lang.t("view.focal_hint"))
            .changed();
        if view_changed {
            editor.view_dirty = true;
        }

        ui.horizontal(|ui| {
            if ui.button(lang.t("action.reset_north")).clicked() {
                editor.reset_north = true;
            }
            if ui.button(lang.t("action.reset_view")).clicked() {
                editor.reset_view = true;
            }
        });

        ui.separator();
        ui.heading(lang.t("export.title"));
        ui.add_space(4.0);

        ui.add_enabled_ui(!export_busy, |ui| {
            ui.label(lang.t("export.width"));
            egui::ComboBox::from_id_salt("export_res")
                .selected_text(format!(
                    "{}×{}",
                    editor.export_res.max(2),
                    editor.export_res.max(2) / 2
                ))
                .show_ui(ui, |ui| {
                    for w in [2048u32, 4096, 8192, 16384] {
                        ui.selectable_value(
                            &mut editor.export_res,
                            w,
                            format!("{w}×{}", w / 2),
                        );
                    }
                });

            ui.label(lang.t("export.preset"));
            egui::ComboBox::from_id_salt("export_preset")
                .selected_text(lang.t(editor.export_preset.label_key()))
                .show_ui(ui, |ui| {
                    for preset in ExportPreset::ALL {
                        ui.selectable_value(
                            &mut editor.export_preset,
                            preset,
                            lang.t(preset.label_key()),
                        );
                    }
                });
        });

        ui.add_space(4.0);
        if editor.export_running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(lang.t("status.exporting"));
            });
        } else if let Some(err) = &editor.export_error {
            ui.colored_label(
                egui::Color32::from_rgb(230, 120, 110),
                format!("{}: {err}", lang.t("export.failed")),
            );
        } else if let Some(r) = &editor.export_result {
            ui.label(format!(
                "{} · {}×{} · {} {} · {:.1} MB · {:.0} ms",
                lang.t("export.done"),
                r.width,
                r.height,
                r.files,
                lang.t("export.files"),
                r.bytes as f64 / (1024.0 * 1024.0),
                r.total_ms
            ));
            ui.small(format!("{}: {}", lang.t("export.output"), r.dir));
        }
            });
    });

    // 地图模式：中央区域换成 2:1 经纬平面图（由 egui 绘制，支持平移/缩放与直接编辑）。
    if editor.view_mode == ViewMode::Map {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(8, 12, 18)))
            .show(root, |ui| {
                draw_map_view(ui, lang, editor, map_tex);
            });
    }

    // 生成选项窗口：调整参数不触发任何重新生成，只有「确认生成」才置位。
    let mut show_options = editor.show_generation_options;
    let mut close_options = false;
    egui::Window::new(lang.t("gen.window.title"))
        .open(&mut show_options)
        .collapsible(false)
        .resizable(false)
        .default_width(340.0)
        .show(&ctx, |ui| {
            ui.label(lang.t("planet.radius"));
            ui.add(
                egui::Slider::new(&mut editor.planet_radius_m, 100_000.0..=20_000_000.0)
                    .logarithmic(true)
                    .suffix(" m"),
            );
            ui.label(lang.t("planet.sea_level"));
            ui.add(egui::Slider::new(&mut editor.sea_level_m, -4_000.0..=4_000.0).suffix(" m"));
            ui.label(lang.t("planet.land_fraction"));
            ui.add(
                egui::Slider::new(&mut editor.land_fraction, 0.05..=0.95)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
            );
            ui.label(lang.t("planet.mountain_amount"));
            ui.add(egui::Slider::new(&mut editor.mountain_amount, 0.0..=1.5));

            ui.label(lang.t("planet.kind"));
            egui::ComboBox::from_id_salt("planet_kind")
                .selected_text(lang.t(editor.planet_kind.label_key()))
                .show_ui(ui, |ui| {
                    for kind in crate::gen::terrain::PlanetKind::ALL {
                        ui.selectable_value(
                            &mut editor.planet_kind,
                            kind,
                            lang.t(kind.label_key()),
                        );
                    }
                });
            if editor.planet_kind == crate::gen::terrain::PlanetKind::Continents {
                ui.label(lang.t("planet.continent_count"));
                ui.add(
                    egui::Slider::new(
                        &mut editor.continent_count,
                        crate::gen::terrain::MIN_CONTINENT_COUNT
                            ..=crate::gen::terrain::MAX_CONTINENT_COUNT,
                    )
                    .integer(),
                );
            }

            ui.separator();
            ui.label(lang.t("planet.display_res"));
            egui::ComboBox::from_id_salt("display_res")
                .selected_text(format!("{}²", editor.display_res))
                .show_ui(ui, |ui| {
                    for res in [256u32, 384, 512, 768, 1024, 2048] {
                        ui.selectable_value(&mut editor.display_res, res, format!("{res}²"));
                    }
                });
            ui.checkbox(&mut editor.use_gpu, lang.t("planet.use_gpu"));
            ui.label(lang.t("planet.seed"));
            ui.add(egui::DragValue::new(&mut editor.seed).speed(1.0));

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(lang.t("gen.cancel")).clicked() {
                    close_options = true;
                }
                if ui
                    .add_enabled(!export_busy, egui::Button::new(lang.t("gen.confirm")))
                    .clicked()
                {
                    editor.regenerate = true;
                    close_options = true;
                }
            });
        });
    editor.show_generation_options = show_options && !close_options;

    // 区域生成窗口：使用通用选区，参数调整不触发写入，只有「生成区域」才置位。
    let mut show_region = editor.show_region_dialog;
    let mut close_region = false;
    egui::Window::new(lang.t("region.window.title"))
        .open(&mut show_region)
        .collapsible(false)
        .resizable(false)
        .default_width(360.0)
        .show(&ctx, |ui| {
            use crate::gen::region::RegionPreset;
            ui.label(lang.t("region.hint"));
            ui.separator();
            match &editor.selection {
                Some(mask) => {
                    let (w, h) = mask.size_deg();
                    ui.label(format!(
                        "{}: {:.1}° × {:.1}°",
                        lang.t("region.selected"),
                        w,
                        h
                    ));
                }
                None => {
                    ui.colored_label(
                        egui::Color32::from_rgb(230, 180, 110),
                        lang.t("region.need_selection"),
                    );
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(lang.t("region.seed"));
                ui.add(egui::DragValue::new(&mut editor.region_params.seed).speed(1.0));
                if ui.button(lang.t("region.random")).clicked() {
                    editor.region_params.seed = random_seed();
                }
            });
            ui.label(lang.t("region.preset"));
            let current = editor.region_params.preset;
            egui::ComboBox::from_id_salt("region_preset_dialog")
                .selected_text(lang.t(current.label_key()))
                .show_ui(ui, |ui| {
                    for preset in RegionPreset::ALL {
                        let selected = editor.region_params.preset == preset;
                        if ui
                            .selectable_label(selected, lang.t(preset.label_key()))
                            .clicked()
                            && !selected
                        {
                            preset.apply_to(&mut editor.region_params);
                        }
                    }
                });
            ui.label(lang.t("region.relief"));
            ui.add(
                egui::Slider::new(&mut editor.region_params.relief_m, 100.0..=8_000.0)
                    .suffix(" m"),
            );
            ui.label(lang.t("region.ridge"));
            ui.add(egui::Slider::new(&mut editor.region_params.ridge, 0.0..=1.0));
            ui.label(lang.t("region.offset"));
            ui.add(
                egui::Slider::new(&mut editor.region_params.offset_m, -4_000.0..=4_000.0)
                    .suffix(" m"),
            );
            ui.label(lang.t("region.blend"));
            ui.add(
                egui::Slider::new(&mut editor.region_params.blend_frac, 0.05..=0.45)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
            );
            if let Some((ok, msg)) = &editor.region_notice {
                let color = if *ok {
                    egui::Color32::from_rgb(120, 200, 140)
                } else {
                    egui::Color32::from_rgb(230, 120, 110)
                };
                ui.colored_label(color, msg);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(lang.t("region.close")).clicked() {
                    close_region = true;
                }
                let can_generate =
                    editor.selection.is_some() && !export_busy && !editor.region_requested;
                let resp = ui
                    .add_enabled(can_generate, egui::Button::new(lang.t("region.generate")))
                    .on_disabled_hover_text(lang.t("region.busy"));
                if resp.clicked() {
                    editor.region_requested = true;
                }
            });
        });
    editor.show_region_dialog = show_region && !close_region;

    // 河流生成窗口（第二步）：调整参数不触发模拟，只有「生成河流」才置位。
    let mut show_river = editor.show_river_options;
    let mut close_river = false;
    egui::Window::new(lang.t("river.window.title"))
        .open(&mut show_river)
        .collapsible(false)
        .resizable(false)
        .default_width(360.0)
        .show(&ctx, |ui| {
            use crate::gen::hydrology::RiverPreset;
            ui.label(lang.t("river.hint"));
            ui.separator();
            ui.label(lang.t("river.preset"));
            egui::ComboBox::from_id_salt("river_preset")
                .selected_text(lang.t(editor.river_preset.label_key()))
                .show_ui(ui, |ui| {
                    for preset in RiverPreset::ALL {
                        if ui
                            .selectable_value(
                                &mut editor.river_preset,
                                preset,
                                lang.t(preset.label_key()),
                            )
                            .changed()
                        {
                            preset.apply_to(&mut editor.river_params);
                        }
                    }
                });
            ui.separator();
            ui.label(lang.t("river.precip"));
            ui.add(
                egui::Slider::new(&mut editor.river_params.flow.precipitation_scale, 0.1..=5.0)
                    .logarithmic(true),
            );
            ui.label(lang.t("river.runoff"));
            ui.add(egui::Slider::new(&mut editor.river_params.flow.runoff, 0.05..=1.0));
            ui.label(lang.t("river.discharge_exp"));
            ui.add(egui::Slider::new(&mut editor.river_params.flow.discharge_exp, 0.5..=1.5));
            ui.checkbox(
                &mut editor.river_params.flow.use_climate,
                lang.t("river.climate"),
            );
            ui.separator();
            ui.label(lang.t("river.incision"));
            ui.add(egui::Slider::new(&mut editor.river_params.incision_rate, 0.0..=1.0));
            ui.label(lang.t("river.deposition"));
            ui.add(egui::Slider::new(&mut editor.river_params.deposition_rate, 0.0..=1.0));
            ui.label(lang.t("river.iterations"));
            ui.add(
                egui::Slider::new(&mut editor.river_params.iterations, 1..=20).integer(),
            );
            ui.label(lang.t("river.max_incision"));
            ui.add(
                egui::Slider::new(&mut editor.river_params.max_incision_m, 5.0..=300.0)
                    .suffix(" m"),
            );
            ui.label(lang.t("river.bank"));
            ui.add(egui::Slider::new(&mut editor.river_params.bank_ratio, 0.8..=4.0));
            ui.checkbox(
                &mut editor.river_params.respect_base_level,
                lang.t("river.base_level"),
            );
            if let Some((ok, msg)) = &editor.river_notice {
                let color = if *ok {
                    egui::Color32::from_rgb(140, 210, 140)
                } else {
                    egui::Color32::from_rgb(230, 120, 110)
                };
                ui.colored_label(color, msg);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(lang.t("gen.cancel")).clicked() {
                    close_river = true;
                }
                if ui
                    .add_enabled(!export_busy, egui::Button::new(lang.t("river.generate")))
                    .clicked()
                {
                    editor.river_requested = true;
                    close_river = true;
                }
            });
        });
    editor.show_river_options = show_river && !close_river;

    // 分层设色编辑窗口：PS 风格渐变条。只改着色方案，绝不触发重新生成地形。
    let mut show_palette = editor.show_palette_editor;
    egui::Window::new(lang.t("palette.window.title"))
        .open(&mut show_palette)
        .collapsible(true)
        .resizable(true)
        .default_width(620.0)
        .show(&ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(lang.t("palette.builtin"));
                let current_name = editor.palette.name.clone();
                egui::ComboBox::from_id_salt("palette_builtin")
                    .selected_text(current_name)
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for s in crate::planet::palette::builtin_schemes() {
                            let is_current =
                                editor.palette.name == s.name && editor.palette.stops == s.stops;
                            if ui.selectable_label(is_current, &s.name).clicked() {
                                editor.replace_palette(s);
                            }
                        }
                    });
                ui.separator();
                ui.label(lang.t("palette.name"));
                ui.add(
                    egui::TextEdit::singleline(&mut editor.palette.name).desired_width(180.0),
                );
            });

            ui.add_space(4.0);
            ui.label(lang.t("palette.hint"));

            // --- 渐变条 + 可拖动色标 ---
            let drag_id = ui.make_persistent_id("palette_gradient_drag");
            let bar_h = 26.0f32;
            let handle_h = 18.0f32;
            let (rect, resp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width().max(260.0), bar_h + handle_h + 4.0),
                egui::Sense::click_and_drag(),
            );
            let bar_rect = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), bar_h));
            paint_gradient(&ui.painter_at(bar_rect), bar_rect, &editor.palette);
            let painter = ui.painter_at(rect);
            // 海平面固定在中点 0.5。
            let mid_x = rect.left() + 0.5 * rect.width();
            painter.line_segment(
                [
                    egui::pos2(mid_x, bar_rect.top()),
                    egui::pos2(mid_x, bar_rect.bottom()),
                ],
                egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 150)),
            );
            let base_y = bar_rect.bottom() + handle_h;
            let sel = editor
                .selected_palette_stop
                .min(editor.palette.stops.len().saturating_sub(1));
            for (i, s) in editor.palette.stops.iter().enumerate() {
                let x = rect.left() + s.pos * rect.width();
                let half = if i == sel { 7.0 } else { 5.0 };
                let pts = vec![
                    egui::pos2(x, bar_rect.bottom()),
                    egui::pos2(x - half, base_y),
                    egui::pos2(x + half, base_y),
                ];
                let fill = egui::Color32::from_rgb(s.color[0], s.color[1], s.color[2]);
                let stroke = if i == sel {
                    egui::Stroke::new(2.0, egui::Color32::WHITE)
                } else {
                    egui::Stroke::new(1.0, egui::Color32::from_rgb(16, 18, 22))
                };
                painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
            }

            let mut drag_active = ui
                .memory(|m| m.data.get_temp::<bool>(drag_id).unwrap_or(false));
            if resp.drag_started() {
                if let Some(p) = resp.interact_pointer_pos() {
                    if let Some(i) = nearest_palette_stop(&editor.palette.stops, rect, p.x) {
                        editor.selected_palette_stop = i;
                        drag_active = true;
                    } else {
                        drag_active = false;
                    }
                }
                ui.memory_mut(|m| m.data.insert_temp(drag_id, drag_active));
            }
            if resp.dragged() && drag_active {
                if let Some(p) = resp.interact_pointer_pos() {
                    let t = ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let cur = editor
                        .selected_palette_stop
                        .min(editor.palette.stops.len().saturating_sub(1));
                    if let Some(stop) = editor.palette.stops.get(cur) {
                        if (stop.pos - t).abs() > 1e-4 {
                            let new_idx = editor.palette.set_stop_pos(cur, t);
                            editor.selected_palette_stop = new_idx;
                            editor.palette_dirty = true;
                        }
                    }
                }
            }
            if resp.drag_stopped() {
                ui.memory_mut(|m| m.data.insert_temp(drag_id, false));
            }
            if resp.double_clicked() {
                if let Some(p) = resp.interact_pointer_pos() {
                    let t = ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    if let Some(at) = editor.palette.add_stop(t) {
                        editor.selected_palette_stop = at;
                        editor.palette_dirty = true;
                    } else {
                        editor.palette_notice =
                            Some((false, lang.t("palette.max_stops").to_string()));
                    }
                }
            } else if resp.clicked() && !resp.dragged() {
                if let Some(p) = resp.interact_pointer_pos() {
                    if let Some(i) = nearest_palette_stop(&editor.palette.stops, rect, p.x) {
                        editor.selected_palette_stop = i;
                    }
                }
            }

            // --- 当前选中色标的颜色 / 位置 / 删除 / 添加 ---
            ui.separator();
            let n = editor.palette.stops.len();
            let sel = editor.selected_palette_stop.min(n.saturating_sub(1));
            editor.selected_palette_stop = sel;
            if let Some(stop) = editor.palette.stops.get(sel).copied() {
                ui.horizontal(|ui| {
                    ui.label(format!("{} {}/{}", lang.t("palette.stop"), sel + 1, n));
                    ui.separator();
                    ui.label(lang.t("palette.color"));
                    let mut rgb = stop.color;
                    if ui.color_edit_button_srgb(&mut rgb).changed() {
                        if let Some(s) = editor.palette.stops.get_mut(sel) {
                            s.color = rgb;
                        }
                        editor.palette_dirty = true;
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            n > MIN_STOPS,
                            egui::Button::new(lang.t("palette.remove_stop")),
                        )
                        .clicked()
                        && editor.palette.remove_stop(sel)
                    {
                        editor.selected_palette_stop =
                            sel.min(editor.palette.stops.len().saturating_sub(1));
                        editor.palette_dirty = true;
                    }
                    if ui
                        .add_enabled(n < MAX_STOPS, egui::Button::new(lang.t("palette.add_stop")))
                        .clicked()
                    {
                        let pos = if sel + 1 < n {
                            (stop.pos + editor.palette.stops[sel + 1].pos) * 0.5
                        } else if sel > 0 {
                            (stop.pos + editor.palette.stops[sel - 1].pos) * 0.5
                        } else {
                            0.5
                        };
                        let at = editor.palette.add_stop(pos);
                        if let Some(at) = at {
                            editor.selected_palette_stop = at;
                            editor.palette_dirty = true;
                        } else {
                            editor.palette_notice =
                                Some((false, lang.t("palette.max_stops").to_string()));
                        }
                    }
                });

                let mut pos = stop.pos;
                ui.horizontal(|ui| {
                    ui.label(lang.t("palette.position"));
                    let pos_resp = ui.add(
                        egui::Slider::new(&mut pos, 0.0..=1.0).custom_formatter(|v, _| {
                            format!(
                                "{:.1}% · {:+.0} m",
                                v * 100.0,
                                HypsometricScheme::altitude_m(v as f32)
                            )
                        }),
                    );
                    if pos_resp.changed() && (pos - stop.pos).abs() > 1e-5 {
                        let new_idx = editor.palette.set_stop_pos(sel, pos);
                        editor.selected_palette_stop = new_idx;
                        editor.palette_dirty = true;
                    }
                });
            }

            // --- 方案导出 / 导入（JSON 文件）---
            ui.separator();
            ui.label(lang.t("palette.path"));
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut editor.palette_io_path).desired_width(320.0),
                );
                if ui.button(lang.t("palette.export")).clicked() {
                    let path_text = editor.palette_io_path.trim().to_string();
                    if path_text.is_empty() {
                        editor.palette_notice = Some((
                            false,
                            format!(
                                "{}: {}",
                                lang.t("palette.export_failed"),
                                lang.t("palette.path")
                            ),
                        ));
                    } else {
                        let path = std::path::PathBuf::from(&path_text);
                        let json = editor.palette.to_json_pretty();
                        let res = (|| -> std::io::Result<()> {
                            if let Some(parent) = path.parent() {
                                if !parent.as_os_str().is_empty() {
                                    std::fs::create_dir_all(parent)?;
                                }
                            }
                            std::fs::write(&path, json)
                        })();
                        match res {
                            Ok(()) => {
                                editor.palette_notice = Some((
                                    true,
                                    format!("{} {}", lang.t("palette.export_ok"), path_text),
                                ));
                            }
                            Err(e) => {
                                editor.palette_notice = Some((
                                    false,
                                    format!("{}: {e}", lang.t("palette.export_failed")),
                                ));
                            }
                        }
                    }
                }
                if ui.button(lang.t("palette.import")).clicked() {
                    let path_text = editor.palette_io_path.trim().to_string();
                    let res = if path_text.is_empty() {
                        Err(lang.t("palette.path").to_string())
                    } else {
                        std::fs::read_to_string(&path_text)
                            .map_err(|e| e.to_string())
                            .and_then(|text| {
                                HypsometricScheme::from_json(&text).map_err(|e| e.to_string())
                            })
                    };
                    match res {
                        Ok(scheme) => {
                            let name = scheme.name.clone();
                            editor.replace_palette(scheme);
                            editor.palette_notice = Some((
                                true,
                                format!("{}: {}", lang.t("palette.import_ok"), name),
                            ));
                        }
                        Err(e) => {
                            editor.palette_notice = Some((
                                false,
                                format!("{}: {e}", lang.t("palette.import_failed")),
                            ));
                        }
                    }
                }
            });
            if let Some((ok, msg)) = editor.palette_notice.clone() {
                let color = if ok {
                    egui::Color32::from_rgb(120, 200, 140)
                } else {
                    egui::Color32::from_rgb(230, 120, 110)
                };
                ui.colored_label(color, msg);
            }
        });
    editor.show_palette_editor = show_palette;

    // 视口右上角的小地图（2:1 彩色经纬缩略图）；地图模式下中央已经是全图，不再重复显示。
    if let Some(tex) = minimap {
        if editor.view_mode == ViewMode::Map {
            // skip
        } else {
        let viewport = root.available_rect_before_wrap();
        let map_w = 280.0f32;
        let map_h = map_w * 0.5;
        let margin = 10.0;
        egui::Area::new(egui::Id::unique("minimap_overlay"))
            .order(egui::Order::Foreground)
            .interactable(false)
            .fixed_pos(viewport.right_top() + egui::vec2(-map_w - margin - 8.0, margin))
            .show(&ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(8, 12, 16, 190))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(86, 102, 114)))
                    .inner_margin(4.0)
                    .corner_radius(4.0)
                    .show(ui, |ui| {
                        ui.add(egui::Image::new(egui::load::SizedTexture::new(
                            tex.id(),
                            egui::vec2(map_w, map_h),
                        )));
                    });
            });
        }
    }
}

/// 给 egui 挂一个中文字体作为回退。
///
/// egui 自带的字体不含 CJK，不装字体界面会全是方块。
/// 优先选纯 TTF（TTC 字体集合在老版本字形后端上支持不稳），
/// 全部找不到时只警告，不影响程序运行。
pub fn install_cjk_font(ctx: &egui::Context) {
    const CANDIDATES: &[&str] = &[
        r"C:\Windows\Fonts\Deng.ttf",   // 等线
        r"C:\Windows\Fonts\simhei.ttf", // 黑体
        r"C:\Windows\Fonts\simsunb.ttf",
        r"C:\Windows\Fonts\msyh.ttc", // 微软雅黑（集合字体，放最后兜底）
    ];

    for path in CANDIDATES {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };

        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "cjk".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        // 追加到末尾 = 作为回退字体，拉丁字符仍用 egui 默认字体
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(family).or_default().push("cjk".to_owned());
        }
        ctx.set_fonts(fonts);
        println!("[font] 已加载中文字体: {path}");
        return;
    }

    eprintln!("[font] 未找到可用的中文字体，界面中文将显示为方块");
}
