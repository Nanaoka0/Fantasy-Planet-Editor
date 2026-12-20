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
    /// 陆地比例分位数阈值，由 CPU `terrain::calibrate_land_threshold` 算好传入。
    threshold: f32,
    /// 星球形态：0 = 大陆形，1 = 群岛形，2 = 盘古大陆。
    planet_kind: u32,
    /// 大陆形的大陆块数（1–8）。
    continent_count: u32,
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

// ---------------------------------------------------------------------------
// 球面板块构造：与 `src/gen/tectonics.rs` 逐项对应。
// 板块中心/速度用抖动 Fibonacci 球现场算出，不占额外 uniform。
// ---------------------------------------------------------------------------

const PLATE_COUNT: i32 = 14;
const OROGENY_WIDTH: f32 = 0.10;
const GOLDEN_ANGLE: f32 = 2.3999632;
const TAU: f32 = 6.28318530718;

fn hash01(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

struct Plate {
    center: vec3<f32>,
    velocity: vec3<f32>,
};

fn plate_at(i: i32) -> Plate {
    let n = 14.0;
    let fi = f32(i);
    let z = 1.0 - 2.0 * (fi + 0.5) / n;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let jitter = (hash01(hash3(i, 0, 0, u.seed)) - 0.5) * 0.9;
    let phi = GOLDEN_ANGLE * fi + jitter;
    let center = vec3<f32>(r * cos(phi), z, r * sin(phi));

    let ang = hash01(hash3(i, 1, 0, u.seed)) * TAU;
    let raw = vec3<f32>(cos(ang), 0.35 * sin(ang + 1.3), sin(ang));
    var velocity = raw - center * dot(raw, center);
    velocity = normalize(velocity);
    let speed = 0.45 + 0.55 * hash01(hash3(i, 2, 0, u.seed));
    return Plate(center, velocity * speed);
}

struct TectonicSample {
    boundary: f32,
    convergence: f32,
    orogeny: f32,
    rift: f32,
};

/// 最近 4 块板 softmax 加权，三叉点连续（对应 Rust `TectonicField::sample`）。
fn tectonic_sample(dir_in: vec3<f32>) -> TectonicSample {
    let d = normalize(dir_in);

    var top_i = array<i32, 4>(0, 0, 0, 0);
    var top_d = array<f32, 4>(-1e30, -1e30, -1e30, -1e30);
    var top_c = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var top_v = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));

    for (var i = 0; i < PLATE_COUNT; i = i + 1) {
        let p = plate_at(i);
        let dot_d = dot(p.center, d);
        if (dot_d > top_d[3]) {
            var j = 3;
            loop {
                if (j <= 0) { break; }
                if (dot_d > top_d[j - 1]) {
                    top_i[j] = top_i[j - 1];
                    top_d[j] = top_d[j - 1];
                    top_c[j] = top_c[j - 1];
                    top_v[j] = top_v[j - 1];
                    j = j - 1;
                } else {
                    break;
                }
            }
            top_i[j] = i;
            top_d[j] = dot_d;
            top_c[j] = p.center;
            top_v[j] = p.velocity;
        }
    }

    let best_dot = top_d[0];
    let gap = max(best_dot - top_d[1], 0.0);
    let boundary = 1.0 - smoothstep01(0.0, OROGENY_WIDTH, gap);

    let tau = 0.03;
    var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0; k < 4; k = k + 1) {
        w[k] = exp((top_d[k] - best_dot) / tau);
    }

    var pair_w = 0.0;
    var pair_sum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        for (var j = i + 1; j < 4; j = j + 1) {
            let wij = w[i] * w[j];
            if (wij >= 1e-9) {
                var toward = top_c[j] - top_c[i];
                toward = toward - d * dot(toward, d);
                let len = length(toward);
                pair_w = pair_w + wij;
                if (len > 1e-6) {
                    let vrel = top_v[i] - top_v[j];
                    pair_sum = pair_sum + wij * dot(vrel, toward / len);
                }
            }
        }
    }
    let convergence = select(0.0, clamp(pair_sum / (pair_w * 0.9), -1.0, 1.0), pair_w > 0.0);

    var orogeny = 0.0;
    var rift = 0.0;
    if (convergence > 0.0) {
        orogeny = boundary * convergence;
    } else {
        rift = boundary * -convergence;
    }
    return TectonicSample(boundary, convergence, orogeny, rift);
}

/// 第 i 块大陆的球心方向：抖动 Fibonacci 球 + 按种子整体旋转。
/// 与 Rust `terrain::continent_center` 逐项对应。
fn continent_center(i_in: u32, n_in: u32, seed: u32) -> vec3<f32> {
    let nf = f32(max(n_in, 1u));
    let fi = f32(i_in);
    let z = 1.0 - 2.0 * (fi + 0.5) / nf;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let jitter = (hash01(hash3(i32(i_in), 22, 0, seed)) - 0.5) * 0.8;
    let phi = GOLDEN_ANGLE * fi + jitter;
    let p = vec3<f32>(r * cos(phi), z, r * sin(phi));

    let yaw = hash01(hash3(77, 1, 0, seed)) * TAU;
    let tilt = (hash01(hash3(77, 2, 0, seed)) - 0.5) * PI;
    let sy = sin(yaw);
    let cy = cos(yaw);
    let p1 = vec3<f32>(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    let st_ = sin(tilt);
    let ct = cos(tilt);
    return vec3<f32>(p1.x, p1.y * ct - p1.z * st_, p1.y * st_ + p1.z * ct);
}

/// 单块大陆的形状掩膜：切平面椭圆 + 沿长轴偏移的次级叶，轮廓不规则。
/// 对应 Rust `terrain::continent_mask`。
fn continent_mask(shape_dir: vec3<f32>, i: u32, n: u32, seed: u32) -> f32 {
    let c = continent_center(i, n, seed);
    let w = dot(shape_dir, c);
    if (w <= 0.0) {
        return 0.0;
    }
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(c.x) < 0.9);
    let t1 = normalize(cross(c, helper));
    let t2 = cross(c, t1);
    let theta = hash01(hash3(i32(i), 24, 0, seed)) * TAU;
    let st_ = sin(theta);
    let ct = cos(theta);
    let e1 = t1 * ct + t2 * st_;
    let e2 = t2 * ct - t1 * st_;
    let uu = dot(shape_dir, e1);
    let vv = dot(shape_dir, e2);

    let nf = f32(max(n, 1u));
    let r_base = 0.42 * sqrt(4.0 * PI / nf);
    let vary = 0.80 + 0.40 * hash01(hash3(i32(i), 23, 0, seed));
    let elong = 1.25 + 0.55 * hash01(hash3(i32(i), 25, 0, seed));
    let rx = min(r_base * vary * elong, 1.20);
    let ry = min(r_base * vary * (0.90 - 0.18 * hash01(hash3(i32(i), 26, 0, seed))), 1.05);

    let m = exp(-((uu / rx) * (uu / rx) + (vv / ry) * (vv / ry)));

    let sign_ = select(-1.0, 1.0, hash01(hash3(i32(i), 27, 0, seed)) >= 0.5);
    let off = sign_ * rx * (0.55 + 0.20 * hash01(hash3(i32(i), 28, 0, seed)));
    let u2 = uu - off;
    let rx2 = rx * (0.50 + 0.15 * hash01(hash3(i32(i), 29, 0, seed)));
    let ry2 = ry * (0.85 + 0.20 * hash01(hash3(i32(i), 30, 0, seed)));
    let m2 = exp(-((u2 / rx2) * (u2 / rx2) + (vv / ry2) * (vv / ry2)));
    // 靠近背面（w→0）平滑淡出，避免在切平面边界被硬切成直线海岸。
    return max(m, m2) * smoothstep01(0.0, 0.35, w);
}

/// 大陆场（未减阈值）。对应 Rust `terrain::continent_field_warped`。
fn continent_field(warped: vec3<f32>, dir: vec3<f32>) -> f32 {
    let s = u.continent_scale;
    if (u.planet_kind == 1u) {
        // 群岛形：高频 fBm + 岛弧脊线
        let base = fbm(warped * (2.6 * s), 5u, 2.0, 0.52);
        let ridge = ridged(warped * (1.7 * s) + vec3<f32>(4.3, 8.1, 2.7), 4u, 2.0, 0.5, 2.0);
        return base * 0.68 + (ridge - 0.45) * 0.62;
    }
    let pangaea = u.planet_kind == 2u;
    var n: u32 = 1u;
    if (!pangaea) {
        n = clamp(u.continent_count, 1u, 8u);
    }
    let freq = select(s, 0.85 * s, pangaea);
    let amp = select(0.26, 0.42, pangaea);
    let base = fbm(warped * freq, 6u, 2.0, 0.5);
    let shape_dir = normalize(dir + (warped - dir) * 0.35);
    var mask = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let m = continent_mask(shape_dir, i, n, u.seed);
        if (m > mask) {
            mask = m;
        }
    }
    return mask + amp * base;
}

/// 单点高度（米，相对海平面）。对应 Rust `terrain::height_at`。
fn height_at(dir: vec3<f32>) -> f32 {
    let s = u.continent_scale;

    // 大陆形状：域扭曲 + 形态场（大陆块 / 群岛 / 盘古大陆）
    let warped = domain_warp(dir, 1.7 * s, 0.45);
    let continent = continent_field(warped, dir);
    let cc = continent - u.threshold;

    let plate = tectonic_sample(dir);

    // 造山带宽度调制：让边界带断续、弯曲成弧
    let belt_noise = fbm(warped * (4.2 * s) + vec3<f32>(3.1, 7.7, 1.9), 3u, 2.0, 0.5);
    let belt_var = clamp(0.70 + 0.50 * belt_noise, 0.20, 1.30);
    let orogeny = clamp(plate.orogeny * belt_var, 0.0, 1.0);
    let rift = plate.rift;

    // 山脉细节：大尺度脊线 + 中尺度破碎山脊
    let ridge = ridged(warped * (3.3 * s) + vec3<f32>(11.3, 5.0, 2.0), 5u, 2.1, 0.5, 2.2);
    let ridge2 = ridged(warped * (7.6 * s) + vec3<f32>(5.1, 2.3, 9.4), 4u, 2.1, 0.55, 2.0);

    // 细节起伏
    let detail = fbm(dir * 22.0, 4u, 2.0, 0.55);

    // 大陆内部盆地（克拉通凹陷）
    let basin_noise = fbm(warped * (1.15 * s) + vec3<f32>(41.0, 13.0, 7.0), 4u, 2.0, 0.55);
    let basin = smoothstep01(0.05, 0.55, basin_noise);

    let a = abs(cc);
    let detail_amp = 50.0 + 170.0 * smoothstep01(0.0, 0.08, a);
    var h = detail * detail_amp;

    if (cc < 0.0) {
        // 海洋：越远离海岸越深；张裂边界抬成洋中脊，汇聚边界压出海沟。
        let offshore = smoothstep01(0.0, 0.18, -cc);
        h = h - (-cc) * 7200.0;
        h = h + rift * 1200.0 * offshore;
        h = h - plate.orogeny * 900.0 * offshore;
        h = min(h, 0.0);
    } else {
        // 陆地：海岸平原 + 板块汇聚带山脉 + 板块内盆地 / 张裂谷地。
        let inland = smoothstep01(0.0, 0.08, cc);
        h = h + cc * 1500.0;
        h = h + orogeny * u.mountain_amount * 10500.0
            * (0.28 + 0.72 * ridge) * (0.42 + 0.58 * ridge2) * (0.35 + 0.65 * inland);
        h = h + orogeny * 800.0 * inland;
        h = h - basin * 780.0 * smoothstep01(0.0, 0.22, cc) * (1.0 - 0.8 * orogeny);
        h = h - rift * 650.0 * smoothstep01(0.0, 0.18, cc);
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
