//! 架构与"跨语言一致性"检查。
//!
//! 这些测试不跑算法，只检查**代码结构**和**着色器与 Rust 的约定是否同步**。
//! 它们存在的理由：M1 阶段踩过的坑全都属于"两边不一致"——
//! 面基向量在 GPU 与 CPU 不同步、绕序与剔除方向不同步。
//! 人眼很难发现，但机器一秒就能查出来。

use std::path::{Path, PathBuf};

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn files_in(module: &str) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    collect_rs(&src_dir().join(module), &mut files);
    files
        .into_iter()
        .map(|p| {
            let text = std::fs::read_to_string(&p).expect("读取源码失败");
            (p, text)
        })
        .collect()
}

/// 去掉行注释与块注释，只保留真正的代码。
///
/// 注释里可以自由提到 `wgpu` / `egui` 这些词（讲分层时必然要提），
/// 只有代码里的引用才算违规。
fn code_only(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_block = false;
    let mut in_str = false;

    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();

        if in_block {
            if c == '*' && next == Some('/') {
                in_block = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_str {
            out.push(c);
            if c == '\\' {
                if let Some(n) = next {
                    out.push(n);
                    i += 2;
                    continue;
                }
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }

        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            in_block = true;
            i += 2;
            continue;
        }
        if c == '"' {
            in_str = true;
        }
        out.push(c);
        i += 1;
    }

    out
}

/// 领域层只能依赖纯逻辑库，绝不能出现 GPU / 窗口 / 界面框架的名字。
#[test]
fn domain_layer_has_no_outward_dependencies() {
    const FORBIDDEN: &[&str] = &[
        "wgpu",
        "winit",
        "egui",
        "crate::render",
        "crate::ui",
        "crate::app",
        "crate::i18n",
    ];

    for module in ["planet", "gen", "edit"] {
        let files = files_in(module);
        assert!(!files.is_empty(), "{module} 下没有源文件？");
        for (path, text) in files {
            let code = code_only(&text);
            for needle in FORBIDDEN {
                assert!(
                    !code.contains(needle),
                    "{} 引用了 {needle}，违反分层（领域层必须保持纯净）",
                    path.display()
                );
            }
        }
    }
}

/// 应用层里"纯状态"那部分不该知道 GPU 与界面。
#[test]
fn editor_state_is_platform_free() {
    let path = src_dir().join("app").join("editor.rs");
    let text = std::fs::read_to_string(&path).expect("读取 app/editor.rs 失败");
    let code = code_only(&text);
    for needle in ["wgpu", "winit", "egui"] {
        assert!(!code.contains(needle), "app/editor.rs 引用了 {needle}");
    }
}

/// 渲染层不该知道界面，界面层不该知道 GPU。
#[test]
fn adapters_do_not_cross_depend() {
    for (path, text) in files_in("render") {
        let code = code_only(&text);
        for needle in ["egui", "crate::ui", "crate::app"] {
            assert!(
                !code.contains(needle),
                "{} 引用了 {needle}（渲染层不应依赖界面/应用层）",
                path.display()
            );
        }
    }

    for (path, text) in files_in("ui") {
        let code = code_only(&text);
        for needle in ["wgpu", "winit", "crate::render"] {
            assert!(
                !code.contains(needle),
                "{} 引用了 {needle}（界面层不应依赖 GPU/窗口）",
                path.display()
            );
        }
    }

    // 导出层只负责「领域数据 → 文件」，不应该反过来依赖 GPU / 窗口 / 界面。
    for (path, text) in files_in("export") {
        let code = code_only(&text);
        for needle in ["wgpu", "winit", "egui", "crate::ui", "crate::app", "crate::render"] {
            assert!(
                !code.contains(needle),
                "{} 引用了 {needle}（导出层不应依赖 GPU / 界面 / 应用层）",
                path.display()
            );
        }
    }
}

/// 入口文件必须保持"只负责启动"。
#[test]
fn main_stays_thin() {
    let text = std::fs::read_to_string(src_dir().join("main.rs")).expect("读取 main.rs 失败");
    let code_lines = text
        .lines()
        .filter(|l| {
            let l = l.trim();
            !l.is_empty() && !l.starts_with("//")
        })
        .count();
    assert!(code_lines < 20, "main.rs 重新变胖了（{code_lines} 行），逻辑应下沉到 app");
}

/// WGSL 里的六个面基向量必须与 Rust 侧 `Face::basis()` 完全一致。
///
/// 面 0 曾经因为 `switch` 漏写 `case 0u` 而落到 `default`，用上了 -Z 面的基，
/// 表现是球体右侧缺一块且发暗。这条测试就是那个 bug 的守门员。
/// 目前两套着色器（渲染 + 生成）各自带一份基向量表，两份都必须对齐。
#[test]
fn shader_face_bases_match_rust() {
    use fantasy_planet_editor::planet::cube::Face;

    for file in ["planet.wgsl", "terrain_gen.wgsl"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/shaders").join(file);
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("读取 {file} 失败: {e}"));

        let start = src.find("fn face_basis").expect("找不到 face_basis");
        let body = &src[start..];
        let array = body.find("array<vec3<f32>, 18>").expect("找不到基向量数组");
        let tail = &body[array..];
        let end = tail.find(");").expect("基向量数组没有结尾");

        // 抓出数组里所有 `vec3<f32>(a, b, c)`
        let mut numbers = Vec::new();
        let mut rest = &tail[..end];
        while let Some(at) = rest.find("vec3<f32>(") {
            rest = &rest[at + "vec3<f32>(".len()..];
            let close = rest.find(')').expect("vec3 没有闭合括号");
            let tuple = &rest[..close];
            let comps: Vec<f32> = tuple
                .split(',')
                .map(|s| {
                    s.trim()
                        .trim_end_matches('f')
                        .parse::<f32>()
                        .expect("解析浮点失败")
                })
                .collect();
            assert_eq!(comps.len(), 3, "{file}: vec3 分量数不对: {tuple}");
            numbers.push(glam::Vec3::new(comps[0], comps[1], comps[2]));
            rest = &rest[close..];
        }

        assert_eq!(numbers.len(), 18, "{file}: 基向量数量应为 18 个 vec3");

        for (i, face) in Face::ALL.iter().enumerate() {
            let (main, u, v) = face.basis();
            let want = [main, u, v];
            for (k, w) in want.iter().enumerate() {
                let got = numbers[i * 3 + k];
                assert!(
                    (got - *w).length() < 1e-6,
                    "{file}: {face:?} 第 {k} 个基向量在 WGSL 中为 {got:?}，Rust 中为 {w:?}"
                );
            }
        }
    }
}
