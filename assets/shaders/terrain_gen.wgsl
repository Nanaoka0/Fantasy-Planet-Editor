// 地形生成 compute 着色器。
//
// 与 CPU 版（`src/gen/terrain.rs` + `src/planet/noise.rs`）逐函数对应：
// 同样的整数哈希 Perlin、同样的 fBm / ridged / 域扭曲、同样的高度合成公式。
// 因此 GPU 与 CPU 回退路径生成的地形在视觉上一致（浮点末位可能有差异）。
//
// 每个面一次 dispatch，输出写进一个带行填充的 storage buffer，
// 再由 `copy_buffer_to_texture` 拷进 R32Float 高度图数组（避免 R32Float
// 作为 storage texture 的格式支持问题）。

struct GenParams {
    seed: u32,
    face: u32,
    res: u32,
    /// 每行 float 数（含行尾填充，使字节数满足 256 对齐）。
    row_stride: u32,
    sea_level: f32,
    continent_scale: f32,
    mountain_amount: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: GenParams;
@group(0) @binding(1) var<storage, read_write> out_h: array<f32>;

const PI: f32 = 3.14159265359;

// ---------------------------------------------------------------------------
// 面基向量：必须与 `src/planet/cube.rs::Face::basis()` 及 `planet.wgsl` 一致。
// `tests/architecture.rs` 会逐个解析比对。
// ---------------------------------------------------------------------------

struct FaceBasis {
    main: vec3<f32>,
    u: vec3<f32>,
    v: vec3<f32>,
}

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

/// 像素坐标 -> 球面方向，取像素中心（对应 Rust `dir_from_texel`）。
fn dir_from_texel(face: u32, x: u32, y: u32, res: u32) -> vec3<f32> {
    let inv = 1.0 / f32(res);
    let s = (f32(x) + 0.5) * inv * 2.0 - 1.0;
    let t = (f32(y) + 0.5) * inv * 2.0 - 1.0;

    let basis = face_basis(face);
    let a = tan(s * PI * 0.25);
    let b = tan(t * PI * 0.25);
    return normalize(basis.main + basis.u * a + basis.v * b);
}

// ---------------------------------------------------------------------------
// 噪声：与 `src/planet/noise.rs` 逐行对应
// ---------------------------------------------------------------------------

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed;
    h = (h + bitcast<u32>(x)) * 0x27d4eb2du;
    h = (h + bitcast<u32>(y)) * 0x165667b1u;
    h = (h + bitcast<u32>(z)) * 0x9e3779b9u;
    h = h ^ (h >> 15u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return h;
}

fn grad(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let hh = h & 15u;
    let u = select(y, x, hh < 8u);
    var v: f32;
    if (hh < 4u) {
        v = y;
    } else if (hh == 12u || hh == 14u) {
        v = x;
    } else {
        v = z;
    }
    let a = select(-u, u, (hh & 1u) == 0u);
    let b = select(-v, v, (hh & 2u) == 0u);
    return a + b;
}

/// 3D 梯度噪声，约在 `[-1, 1]`。
fn perlin(p: vec3<f32>) -> f32 {
    let xf = floor(p.x);
    let yf = floor(p.y);
    let zf = floor(p.z);

    let xi = i32(xf);
    let yi = i32(yf);
    let zi = i32(zf);

    let x = p.x - xf;
    let y = p.y - yf;
    let z = p.z - zf;

    let s = u.seed;

    let n000 = grad(hash3(xi, yi, zi, s), x, y, z);
    let n100 = grad(hash3(xi + 1, yi, zi, s), x - 1.0, y, z);
    let n010 = grad(hash3(xi, yi + 1, zi, s), x, y - 1.0, z);
    let n110 = grad(hash3(xi + 1, yi + 1, zi, s), x - 1.0, y - 1.0, z);
    let n001 = grad(hash3(xi, yi, zi + 1, s), x, y, z - 1.0);
    let n101 = grad(hash3(xi + 1, yi, zi + 1, s), x - 1.0, y, z - 1.0);
    let n011 = grad(hash3(xi, yi + 1, zi + 1, s), x, y - 1.0, z - 1.0);
    let n111 = grad(hash3(xi + 1, yi + 1, zi + 1, s), x - 1.0, y - 1.0, z - 1.0);

    let uu = fade(x);
    let vv = fade(y);
    let ww = fade(z);

    let nx00 = lerp(n000, n100, uu);
    let nx10 = lerp(n010, n110, uu);
    let nx01 = lerp(n001, n101, uu);
    let nx11 = lerp(n011, n111, uu);

    let nxy0 = lerp(nx00, nx10, vv);
    let nxy1 = lerp(nx01, nx11, vv);

    return clamp(lerp(nxy0, nxy1, ww) * 0.9, -1.0, 1.0);
}

fn fbm(p_in: vec3<f32>, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var p = p_in;

    for (var i = 0u; i < octaves; i = i + 1u) {
        sum = sum + perlin(p * freq) * amp;
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * lacunarity;
    }

    if (norm > 0.0) {
        return clamp(sum / norm, -1.0, 1.0);
    }
    return 0.0;
}

fn ridged(p_in: vec3<f32>, octaves: u32, lacunarity: f32, gain: f32, sharpness: f32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var p = p_in;
    let sh = max(sharpness, 0.1);

    for (var i = 0u; i < octaves; i = i + 1u) {
        let n = 1.0 - abs(perlin(p * freq));
        let n2 = pow(n, sh) * n;
        sum = sum + n2 * amp;
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * lacunarity;
    }

    if (norm > 0.0) {
        return clamp(sum / norm, 0.0, 1.0);
    }
    return 0.0;
}

fn domain_warp(p: vec3<f32>, frequency: f32, strength: f32) -> vec3<f32> {
    let a = perlin(p * frequency + vec3<f32>(17.3, 0.0, 0.0));
    let b = perlin(p * frequency + vec3<f32>(0.0, 31.7, 0.0));
    let c = perlin(p * frequency + vec3<f32>(0.0, 0.0, 53.1));
    return p + vec3<f32>(a, b, c) * strength;
}

fn smoothstep01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/// 单点高度（米，相对海平面）。对应 Rust `terrain::height_at`。
fn height_at(dir: vec3<f32>) -> f32 {
    let s = u.continent_scale;

    // 大陆形状：域扭曲 + 低频 fBm
    let warped = domain_warp(dir, 1.7 * s, 0.45);
    let continent = fbm(warped * s, 6u, 2.0, 0.5);

    // 山脉：脊状噪声，只在大陆上生效
    let ridge = ridged(warped * (2.6 * s) + vec3<f32>(11.3), 5u, 2.1, 0.5, 2.2);

    // 细节起伏
    let detail = fbm(dir * 22.0, 4u, 2.0, 0.55);

    let land = smoothstep01(-0.02, 0.30, continent);
    // 让海洋略多于陆地
    let cc = continent - 0.10;

    var h: f32;
    if (cc < 0.0) {
        // 海底：越负越深，加入缓坡
        h = cc * 6200.0 + detail * 250.0;
    } else {
        let base = cc * 1800.0;
        let mountains = cc * (400.0 + 8200.0 * ridge * u.mountain_amount) * land;
        h = base + mountains + detail * 180.0 * land;
    }

    // 海岸线附近压平一点，避免"悬崖入海"
    if (abs(h) < 400.0) {
        h = h * 0.85;
    }

    return clamp(h, -11000.0, 9000.0) - u.sea_level;
}

// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8, 1)
fn cs_generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = u.res;
    if (gid.x >= res || gid.y >= res) {
        return;
    }

    let dir = dir_from_texel(u.face, gid.x, gid.y, res);
    let h = height_at(dir);

    out_h[gid.y * u.row_stride + gid.x] = h;
}
