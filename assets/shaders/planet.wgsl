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
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var height_tex: texture_2d_array<f32>;
@group(0) @binding(2) var height_sampler: sampler;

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

    // --- 调色板（sRGB）---
    let deep = srgb_to_linear(vec3<f32>(0.015, 0.075, 0.18));
    let mid_ocean = srgb_to_linear(vec3<f32>(0.04, 0.19, 0.38));
    let shallow = srgb_to_linear(vec3<f32>(0.12, 0.46, 0.60));
    let beach = srgb_to_linear(vec3<f32>(0.78, 0.72, 0.52));
    let grass = srgb_to_linear(vec3<f32>(0.23, 0.40, 0.17));
    let dry_grass = srgb_to_linear(vec3<f32>(0.42, 0.44, 0.24));
    let rock = srgb_to_linear(vec3<f32>(0.38, 0.35, 0.31));
    let dark_rock = srgb_to_linear(vec3<f32>(0.24, 0.22, 0.20));
    let snow = srgb_to_linear(vec3<f32>(0.93, 0.95, 0.98));

    let lat = abs(dir.y); // 0 赤道，1 两极

    var color = grass;

    if (alt < 0.0) {
        // 海洋：按深度过渡
        let depth = clamp(-alt / 4200.0, 0.0, 1.0);
        color = mix(shallow, mid_ocean, smoothstep01(0.0, 0.35, depth));
        color = mix(color, deep, smoothstep01(0.35, 1.0, depth));
    } else {
        // 陆地：沙滩 -> 草地 -> 岩石 -> 雪
        let beach_t = 1.0 - smoothstep01(6.0, 55.0, alt);
        color = mix(grass, beach, beach_t * 0.70);

        // 干燥带：低纬度内陆偏黄
        let arid = smoothstep01(0.55, 0.95, abs(dir.y)) * (1.0 - smoothstep01(400.0, 2000.0, alt));
        color = mix(color, dry_grass, arid * 0.45);

        // 高海拔岩石
        let rock_t = smoothstep01(1600.0, 3400.0, alt);
        color = mix(color, rock, rock_t);

        // 陡坡裸岩
        let slope_rock = smoothstep01(0.10, 0.42, slope);
        color = mix(color, dark_rock, slope_rock * 0.85);

        // 雪线：高海拔 + 高纬度
        let snow_alt = smoothstep01(3400.0, 4600.0, alt);
        let snow_lat = smoothstep01(0.68, 0.90, lat);
        let snow_t = max(snow_alt, snow_lat * smoothstep01(300.0, 1200.0, alt));
        color = mix(color, snow, clamp(snow_t, 0.0, 1.0));

        // 坡面不积雪
        color = mix(color, rock, smoothstep01(0.30, 0.55, slope) * snow_t);
    }

    // 极地海冰：边缘用高度值扰动，避免出现一圈生硬的圆边
    let lat_ice = abs(dir.y) + h * 0.00004;
    let ice = smoothstep01(0.93, 0.985, lat_ice);
    color = mix(color, snow, ice * 0.95);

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
    // 这样远洋是深蓝、大陆架是青绿，海底的噪声纹理不会透上来。
    let h = sample_height(in.face, in.uv);
    let depth = clamp(-h / 4200.0, 0.0, 1.0);
    let shallow = srgb_to_linear(vec3<f32>(0.13, 0.47, 0.60));
    let mid_ocean = srgb_to_linear(vec3<f32>(0.04, 0.20, 0.39));
    let deep = srgb_to_linear(vec3<f32>(0.012, 0.06, 0.16));

    let n = dir;
    let ndl = max(dot(n, sun), 0.0);
    let fresnel = pow(1.0 - clamp(dot(n, to_cam), 0.0, 1.0), 4.0);

    var col = mix(shallow, mid_ocean, smoothstep01(0.0, 0.35, depth));
    col = mix(col, deep, smoothstep01(0.35, 1.0, depth));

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
    col = mix(col, srgb_to_linear(vec3<f32>(0.93, 0.95, 0.98)) * (0.35 + 0.70 * ndl), ice);
    alpha = mix(alpha, 1.0, ice);

    return vec4<f32>(col, alpha);
}
