// 星球表面着色器
//
// 顶点：由 vertex_index 还原网格坐标 -> 面 UV -> 球面方向 -> 采样高度 -> 位移
// 片元：重建逐像素法线（比顶点法线锐利，且与高度图分辨率解耦）+ 地球配色 + 光照

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    // x: 星球半径(米), y: 海平面(米), z: 最高海拔(米), w: 高度图分辨率
    planet: vec4<f32>,
    // x: 网格分辨率(四边形数)
    grid: vec4<f32>,
    // x: 视图模式（0 = 星球，1 = 蒙版），其余备用
    flags: vec4<f32>,
    // 分层设色查找表：256 级线性 RGB（与 CPU palette::lut().linear_rgba() 一致）
    palette: array<vec4<f32>, 256>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var height_tex: texture_2d_array<f32>;
@group(0) @binding(2) var height_sampler: sampler;
@group(0) @binding(3) var mask_tex: texture_2d_array<f32>;

const PI: f32 = 3.14159265359;

/// 单个面的正交基：`u × v = main`（右手系）。
struct FaceBasis {
    main: vec3<f32>,
    u: vec3<f32>,
    v: vec3<f32>,
}

/// 六个面的基向量，顺序与 Rust 侧 `planet::cube::Face::basis()` 严格一致：
/// `+X, -X, +Y, -Y, +Z, -Z`，每面依次为 `(main, u_axis, v_axis)`，且 `u × v = main`。
///
/// 这里用数组而不是 `switch`：`switch` 的 `default` 会兜住所有未列出的 case，
/// 曾经因为漏写 `case 0u` 让 +X 面用上了 -Z 面的基向量（M1 踩过）。
fn face_basis(face: u32) -> FaceBasis {
    let b = array<vec3<f32>, 18>(
        // +X
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 1.0, 0.0),
        // -X
        vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0),
        // +Y
        vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -1.0),
        // -Y
        vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0),
        // +Z
        vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
        // -Z
        vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    );
    let i = min(face, 5u) * 3u;
    return FaceBasis(b[i], b[i + 1u], b[i + 2u]);
}

/// 面 + 面内坐标 [-1,1]² -> 球面单位方向（与 Rust 侧 cube.rs 完全一致）
fn dir_from_face(face: u32, s: f32, t: f32) -> vec3<f32> {
    let basis = face_basis(face);
    let main = basis.main;
    let ua = basis.u;
    let va = basis.v;

    // tan 扭曲：让面内角度线性分布，边缘不压缩
    let a = tan(s * PI * 0.25);
    let b = tan(t * PI * 0.25);
    return normalize(main + ua * a + va * b);
}

fn sample_height(face: u32, uv: vec2<f32>) -> f32 {
    return textureSampleLevel(height_tex, height_sampler, uv, i32(face), 0.0).r;
}

fn sample_mask(face: u32, uv: vec2<f32>) -> f32 {
    return textureSampleLevel(mask_tex, height_sampler, uv, i32(face), 0.0).r;
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) face: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let n = u32(u.grid.x);
    let w = n + 1u;
    let gx = vi % w;
    let gy = vi / w;

    let uv = vec2<f32>(f32(gx) / f32(n), f32(gy) / f32(n));
    let st = uv * 2.0 - 1.0;

    let dir = dir_from_face(inst, st.x, st.y);
    let h = sample_height(inst, uv);
    let pos = dir * (u.planet.x + h);

    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.uv = uv;
    out.world = pos;
    out.face = inst;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn smoothstep01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// 海拔 -> 色带位置：-8000 m .. +8000 m 对应 0..1，海平面正好在 0.5。
// 与 Rust 侧 `palette::ELEVATION_SPAN_M` / `palette::WATER_TOP_T` 严格一致。
const ELEVATION_SPAN_M: f32 = 16000.0;
const WATER_TOP_T: f32 = 0.487;

/// 查分层设色色带（线性 RGB，表项之间线性插值）。
fn palette_at(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 255.0;
    let i0 = u32(floor(x));
    let i1 = min(i0 + 1u, 255u);
    let f = x - f32(i0);
    return mix(u.palette[i0].rgb, u.palette[i1].rgb, f);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let radius = u.planet.x;
    let sea = u.planet.y;
    let tex_res = u.planet.w;

    let st = in.uv * 2.0 - 1.0;
    let dir = dir_from_face(in.face, st.x, st.y);
    let h = sample_height(in.face, in.uv);

    // --- 逐像素法线：用相邻 texel 重建两个切向，叉乘得到曲面法线 ---
    let eps = 1.0 / max(tex_res, 1.0);
    let ds = eps * 2.0;
    let uv_u = clamp(in.uv + vec2<f32>(eps, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_v = clamp(in.uv + vec2<f32>(0.0, eps), vec2<f32>(0.0), vec2<f32>(1.0));

    let h_u = sample_height(in.face, uv_u);
    let h_v = sample_height(in.face, uv_v);

    let dir_u = dir_from_face(in.face, min(st.x + ds, 0.999), st.y);
    let dir_v = dir_from_face(in.face, st.x, min(st.y + ds, 0.999));

    let p0 = dir * (radius + h);
    let pu = dir_u * (radius + h_u);
    let pv = dir_v * (radius + h_v);

    let du = pu - p0;
    let dv = pv - p0;

    var n = dir;
    if (length(du) > 1e-3 && length(dv) > 1e-3) {
        n = normalize(cross(du, dv));
        if (dot(n, dir) < 0.0) {
            n = -n;
        }
    }

    let slope = 1.0 - clamp(dot(n, dir), 0.0, 1.0);
    let alt = h - sea;
    let lat = abs(dir.y); // 0 赤道，1 两极
    // 雪 / 冰的颜色取色带最高端（默认方案里是雪白）。
    let peak = palette_at(1.0);

    // --- 蒙版模式：以热力色显示当前图层的「强度 × 蒙版权重」 ---
    if (u.flags.x > 0.5) {
        let w = clamp(sample_mask(in.face, in.uv), 0.0, 1.0);
        let low = vec3<f32>(0.02, 0.03, 0.07);
        let mid = vec3<f32>(0.62, 0.20, 0.05);
        let high = vec3<f32>(1.0, 0.88, 0.48);
        var col = mix(low, mid, smoothstep01(0.0, 0.5, w));
        col = mix(col, high, smoothstep01(0.5, 1.0, w));
        let sun = normalize(u.sun_dir.xyz);
        let ndl = max(dot(n, sun), 0.0);
        col = col * (0.32 + 0.68 * (ndl * 0.85 + 0.15));
        return vec4<f32>(col / (col + vec3<f32>(1.0)), 1.0);
    }

    // --- 分层设色：按海拔查自定义色带，与 CPU `material::albedo` 同一套规则 ---
    var color = palette_at(clamp(0.5 + alt / ELEVATION_SPAN_M, 0.0, 1.0));

    if (alt < 0.0) {
        // 水下：按色带左半边查色；贴近海岸的浅水不采到 0.5 的滩涂色。
        color = palette_at(min(clamp(0.5 + alt / ELEVATION_SPAN_M, 0.0, 1.0), WATER_TOP_T));
    } else {
        // 坡度阴影：陡坡略暗，保留地貌可读性，不改色相。
        let shade = 1.0 - 0.38 * smoothstep01(0.08, 0.55, slope);
        color = color * shade;

        // 高纬陆地的雪盖（高纬 + 一定海拔才积雪）。
        let snow_lat = smoothstep01(0.68, 0.90, lat) * smoothstep01(300.0, 1200.0, alt);
        color = mix(color, peak, clamp(snow_lat, 0.0, 1.0));
    }

    // 极地海冰：边缘用高度扰动，避免出现一圈生硬的圆边
    let lat_ice = lat + h * 0.00004;
    let ice = smoothstep01(0.93, 0.985, lat_ice);
    color = mix(color, peak, ice * 0.95);

    // --- 光照 ---
    let sun = normalize(u.sun_dir.xyz);
    let to_cam = normalize(u.camera_pos.xyz - in.world);

    let ndl = max(dot(n, sun), 0.0);
    // 半兰伯特让背光面不至于全黑
    let wrapped = ndl * 0.85 + 0.15;
    let ambient = 0.06;

    // 镜面反射由独立的水面层负责；海底若再算一次，会透过水面糊成一团白斑。
    // 这里只保留大气边缘光。

    // 大气边缘光
    let fresnel = pow(1.0 - clamp(dot(n, to_cam), 0.0, 1.0), 3.5);
    let atmosphere = srgb_to_linear(vec3<f32>(0.35, 0.55, 0.95)) * fresnel * 0.35;

    var out = color * (ambient + wrapped);
    out = out + atmosphere * max(ndl + 0.35, 0.0);

    // 简易色调映射，避免过曝
    out = out / (out + vec3<f32>(1.0));

    return vec4<f32>(out, 1.0);
}

// ---------------------------------------------------------------------------
// 水面：一个半径为 planet.x 的球壳（不做位移），半透明画在海底之上。
// 陆地因为高于海平面，会把水壳挡在深度测试后面，所以只在海洋里可见。
// ---------------------------------------------------------------------------

/// 水面顶点：与地形共用网格，但不采样高度。
@vertex
fn vs_water(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let n = u32(u.grid.x);
    let w = n + 1u;
    let gx = vi % w;
    let gy = vi / w;

    let uv = vec2<f32>(f32(gx) / f32(n), f32(gy) / f32(n));
    let st = uv * 2.0 - 1.0;

    let dir = dir_from_face(inst, st.x, st.y);
    let pos = dir * (u.planet.x + u.planet.y);

    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.uv = uv;
    out.world = pos;
    out.face = inst;
    return out;
}

@fragment
fn fs_water(in: VsOut) -> @location(0) vec4<f32> {
    let st = in.uv * 2.0 - 1.0;
    let dir = dir_from_face(in.face, st.x, st.y);
    let sun = normalize(u.sun_dir.xyz);
    let to_cam = normalize(u.camera_pos.xyz - in.world);

    // 水色由真实水深决定：高度图已相对海平面，负值即水下深度。
    // 颜色直接查分层设色色带左半边，与导出彩色图的海洋配色一致。
    let sea = u.planet.y;
    let h = sample_height(in.face, in.uv);
    let alt = h - sea;
    let depth = clamp(-alt / 4200.0, 0.0, 1.0);
    let peak = palette_at(1.0);

    let n = dir;
    let ndl = max(dot(n, sun), 0.0);
    let fresnel = pow(1.0 - clamp(dot(n, to_cam), 0.0, 1.0), 4.0);

    let col_t = min(clamp(0.5 + alt / ELEVATION_SPAN_M, 0.0, 1.0), WATER_TOP_T);
    var col = palette_at(col_t);

    // 天空反射：掠射角偏亮，形成行星边缘的蓝色环
    let sky = srgb_to_linear(vec3<f32>(0.34, 0.55, 0.78));
    col = mix(col, sky, fresnel * 0.55);
    col = col * (0.22 + 0.85 * ndl);

    // 太阳镜面反射：高次方，只有一个亮点而不是一团白斑
    let half_vec = normalize(sun + to_cam);
    let spec = pow(max(dot(n, half_vec), 0.0), 4000.0) * 0.55;
    col = col + vec3<f32>(spec);

    col = col / (col + vec3<f32>(1.0));

    // 浅水透出海底，深水接近不透明；掠射角更不透明
    var alpha = mix(0.70, 0.97, smoothstep01(0.0, 0.25, depth));
    alpha = mix(alpha, 0.995, fresnel);

    // 极地海冰（边缘用高度扰动，避免生硬的圆边）
    let lat_ice = abs(dir.y) + h * 0.00004;
    let ice = smoothstep01(0.93, 0.985, lat_ice);
    col = mix(col, peak * (0.35 + 0.70 * ndl), ice);
    alpha = mix(alpha, 1.0, ice);

    return vec4<f32>(col, alpha);
}
