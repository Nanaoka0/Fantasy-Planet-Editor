//! 表现层：egui 界面。
//!
//! 这一层只读 `app::Editor` 的状态、只写它的字段，不做任何计算。
//! 所有文案走语言包（`i18n`），代码里不出现中文字面量。

use crate::app::editor::{Editor, Tool};
use crate::i18n::Lang;
use crate::planet::bake::ExportPreset;

/// 绘制整个界面（顶栏 / 左侧工具栏 / 右侧视角与导出 / 底部状态栏 / 小地图）。
pub fn draw_ui(
    root: &mut egui::Ui,
    lang: &Lang,
    editor: &mut Editor,
    minimap: Option<&egui::TextureHandle>,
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
                egui::vec2(88.0, ui.available_height()),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    egui::MenuBar::new().ui(ui, |ui| {
                        ui.menu_button(lang.t("menu.generate"), |ui| {
                            if ui.button(lang.t("menu.generate_options")).clicked() {
                                editor.show_generation_options = true;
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
    });

    egui::Panel::right("planet").show(root, |ui| {
        ui.add_space(4.0);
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

    // 视口右上角的小地图（2:1 彩色经纬缩略图）。
    if let Some(tex) = minimap {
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
