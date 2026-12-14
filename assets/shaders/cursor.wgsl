// 笔刷光标：贴地圆环。
//
// 顶点全部由 CPU 按高度场逐点贴地生成（见 `render/cursor.rs`），
// 这里只负责投影 + 上色，因此光标能严格跟着地形起伏走，
// 不会像「屏幕空间圆」那样在山坡上飘起来。

struct Uniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
