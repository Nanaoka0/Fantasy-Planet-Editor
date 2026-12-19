//! 3D 噪声：Perlin 梯度噪声 + fBm + ridged + 域扭曲。
//!
//! 为什么全部用 **3D** 噪声而不是 2D：
//! 立方球上每个像素都能算出一个单位方向 `dir`，直接把 `dir * 频率` 丢进 3D 噪声，
//! 结果在球面上**天然无缝**——没有任何 UV、没有极区、不需要接缝处理。
//! 这是"生成层零接缝"的根本原因。
//!
//! 噪声用整数哈希生成梯度，不建置换表，因此：
//!  - 可任意多线程并行（无共享状态）；
//!  - 种子改变时整体图案改变，便于"换一颗星球"；
//!  - 不占内存。

use glam::Vec3;

/// 3D 梯度噪声（Ken Perlin 的 improved noise，用哈希替代置换表）。
#[derive(Clone, Copy, Debug)]
pub struct Perlin3 {
    seed: u32,
}

#[inline]
fn fade(t: f32) -> f32 {
    // 6t^5 - 15t^4 + 10t^3，两端一二阶导数为 0
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 整数哈希：把 (x, y, z, seed) 混成一个 32 位数。
///
/// 公开给 `gen` 领域层做确定性随机（板块种子、液滴起点等），
/// 与 `assets/shaders/terrain_gen.wgsl` 的 `hash3` 逐位对应。
#[inline]
pub fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = seed;
    h = h.wrapping_add(x as u32).wrapping_mul(0x27d4_eb2d);
    h = h.wrapping_add(y as u32).wrapping_mul(0x1656_67b1);
    h = h.wrapping_add(z as u32).wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// 哈希 → `[0, 1)` 浮点数（取高 24 位，f32 精确可表示）。
#[inline]
pub fn hash01(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// 12 个立方体棱方向的梯度函数（标准 improved noise）。
#[inline]
fn grad(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    let a = if h & 1 == 0 { u } else { -u };
    let b = if h & 2 == 0 { v } else { -v };
    a + b
}

impl Perlin3 {
    /// 用种子创建。
    #[inline]
    pub const fn new(seed: u32) -> Self {
        Self { seed }
    }

    /// 单层噪声，返回值约在 `[-1, 1]`。
    pub fn noise(&self, p: Vec3) -> f32 {
        let xf = p.x.floor();
        let yf = p.y.floor();
        let zf = p.z.floor();

        let xi = xf as i32;
        let yi = yf as i32;
        let zi = zf as i32;

        let x = p.x - xf;
        let y = p.y - yf;
        let z = p.z - zf;

        let u = fade(x);
        let v = fade(y);
        let w = fade(z);

        let s = self.seed;

        let n000 = grad(hash3(xi, yi, zi, s), x, y, z);
        let n100 = grad(hash3(xi + 1, yi, zi, s), x - 1.0, y, z);
        let n010 = grad(hash3(xi, yi + 1, zi, s), x, y - 1.0, z);
        let n110 = grad(hash3(xi + 1, yi + 1, zi, s), x - 1.0, y - 1.0, z);
        let n001 = grad(hash3(xi, yi, zi + 1, s), x, y, z - 1.0);
        let n101 = grad(hash3(xi + 1, yi, zi + 1, s), x - 1.0, y, z - 1.0);
        let n011 = grad(hash3(xi, yi + 1, zi + 1, s), x, y - 1.0, z - 1.0);
        let n111 = grad(
            hash3(xi + 1, yi + 1, zi + 1, s),
            x - 1.0,
            y - 1.0,
            z - 1.0,
        );

        let nx00 = lerp(n000, n100, u);
        let nx10 = lerp(n010, n110, u);
        let nx01 = lerp(n001, n101, u);
        let nx11 = lerp(n011, n111, u);

        let nxy0 = lerp(nx00, nx10, v);
        let nxy1 = lerp(nx01, nx11, v);

        // 标准 improved noise 的理论上界略小于 1.2，这里归一化并夹紧。
        (lerp(nxy0, nxy1, w) * 0.9).clamp(-1.0, 1.0)
    }
}

/// fBm 参数。
#[derive(Clone, Copy, Debug)]
pub struct Fbm {
    /// 倍频数量。地形基础层常用 5~6。
    pub octaves: u32,
    /// 每层频率倍数，通常 2.0。
    pub lacunarity: f32,
    /// 每层振幅衰减，通常 0.5。
    pub gain: f32,
}

impl Default for Fbm {
    fn default() -> Self {
        Self {
            octaves: 5,
            lacunarity: 2.0,
            gain: 0.5,
        }
    }
}

/// 叠加多个八度的 Perlin 噪声，返回约 `[-1, 1]`。
pub fn fbm(noise: &Perlin3, p: Vec3, params: Fbm) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;

    for _ in 0..params.octaves {
        sum += noise.noise(p * freq) * amp;
        norm += amp;
        amp *= params.gain;
        freq *= params.lacunarity;
    }

    if norm > 0.0 {
        (sum / norm).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// 山脊噪声：`1 - |noise|` 取幂，产生尖锐山脊，返回 `[0, 1]`。
///
/// 这是让"山脉成带"而不是"随机鼓包"的关键；真正的造山带还需要
/// 板块边界做掩膜（见 `gen::tectonics`），此函数只负责形状。
pub fn ridged(noise: &Perlin3, p: Vec3, params: Fbm, sharpness: f32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let sh = sharpness.max(0.1);

    for _ in 0..params.octaves {
        let n = 1.0 - noise.noise(p * freq).abs();
        // 权重随高度提升，脊线更锐利
        let n = n.powf(sh) * n;
        sum += n * amp;
        norm += amp;
        amp *= params.gain;
        freq *= params.lacunarity;
    }

    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 域扭曲：用噪声扰动采样坐标，让大陆边缘不再是"噪声的形状"。
///
/// 返回扰动后的坐标，直接喂给后续噪声即可。
pub fn domain_warp(noise: &Perlin3, p: Vec3, frequency: f32, strength: f32) -> Vec3 {
    // 三个互不相关的偏移，保证三轴扰动独立
    let a = noise.noise(p * frequency + Vec3::new(17.3, 0.0, 0.0));
    let b = noise.noise(p * frequency + Vec3::new(0.0, 31.7, 0.0));
    let c = noise.noise(p * frequency + Vec3::new(0.0, 0.0, 53.1));
    p + Vec3::new(a, b, c) * strength
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(lon: f32, lat: f32) -> Vec3 {
        let (lon, lat) = (lon.to_radians(), lat.to_radians());
        Vec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
    }

    #[test]
    fn noise_stays_in_range() {
        let n = Perlin3::new(1337);
        for i in 0..2000 {
            let t = i as f32 * 0.137;
            let p = Vec3::new(t.sin() * 40.0, t.cos() * 33.0, t * 0.71);
            let v = n.noise(p);
            assert!((-1.0..=1.0).contains(&v), "noise out of range: {v}");
        }
    }

    #[test]
    fn noise_is_deterministic() {
        let a = Perlin3::new(42);
        let b = Perlin3::new(42);
        for i in 0..500 {
            let p = Vec3::splat(i as f32 * 0.31);
            assert_eq!(a.noise(p), b.noise(p));
        }
    }

    #[test]
    fn different_seeds_differ() {
        let a = Perlin3::new(1);
        let b = Perlin3::new(2);
        let mut differences = 0;
        for i in 0..200 {
            let p = Vec3::splat(i as f32 * 0.37);
            if (a.noise(p) - b.noise(p)).abs() > 1e-4 {
                differences += 1;
            }
        }
        assert!(differences > 150, "seeds produced too similar noise");
    }

    #[test]
    fn noise_is_continuous() {
        // 小步移动不能产生跳变，否则生成的地形会有接缝或噪点
        let n = Perlin3::new(7);
        let mut prev = n.noise(Vec3::new(0.0, 0.3, 0.7));
        for i in 1..=2000 {
            let p = Vec3::new(i as f32 * 0.001, 0.3, 0.7);
            let cur = n.noise(p);
            assert!((cur - prev).abs() < 0.02, "discontinuity at i={i}");
            prev = cur;
        }
    }

    #[test]
    fn noise_is_zero_at_lattice_points() {
        // 梯度噪声在整数格点上恒为 0，这是实现的正确性标志
        let n = Perlin3::new(99);
        for x in -3..3 {
            for y in -3..3 {
                for z in -3..3 {
                    let v = n.noise(Vec3::new(x as f32, y as f32, z as f32));
                    assert!(v.abs() < 1e-5, "nonzero at lattice: {v}");
                }
            }
        }
    }

    #[test]
    fn seam_free_on_sphere() {
        // 沿一条完整经线走一圈，噪声值不能有任何跳变（证明球面无缝）
        let n = Perlin3::new(2024);
        let mut prev = n.noise(dir(0.0, 20.0) * 3.0);
        let first = prev;
        for i in 1..=3600 {
            let lon = i as f32 * 0.1;
            let cur = n.noise(dir(lon, 20.0) * 3.0);
            assert!((cur - prev).abs() < 0.02, "jump at lon={lon}");
            prev = cur;
        }
        // 回到起点附近
        assert!((prev - first).abs() < 0.02);
    }

    #[test]
    fn fbm_stays_in_range() {
        let n = Perlin3::new(5);
        let params = Fbm::default();
        for d in [Vec3::X, Vec3::Y, Vec3::Z, dir(30.0, 40.0)] {
            for k in 1..50 {
                let v = fbm(&n, d * k as f32, params);
                assert!((-1.0..=1.0).contains(&v), "fbm out of range: {v}");
            }
        }
    }

    #[test]
    fn ridged_is_non_negative_and_has_peaks() {
        let n = Perlin3::new(11);
        let params = Fbm {
            octaves: 4,
            ..Default::default()
        };
        let mut max = 0.0_f32;
        for i in 0..3000 {
            let d = dir(i as f32 % 360.0, (i as f32 * 0.29).sin() * 80.0);
            let v = ridged(&n, d * 2.0, params, 2.0);
            assert!((0.0..=1.0).contains(&v));
            max = max.max(v);
        }
        assert!(max > 0.3, "ridged noise never rises: max={max}");
    }

    #[test]
    fn domain_warp_preserves_scale() {
        let n = Perlin3::new(3);
        let p = Vec3::new(1.0, 2.0, 3.0);
        let w = domain_warp(&n, p, 0.5, 0.1);
        // 扰动幅度不应超过 strength * sqrt(3)
        assert!((w - p).length() <= 0.1 * 1.733 + 1e-4);
    }

    #[test]
    fn warp_strength_zero_is_identity() {
        let n = Perlin3::new(3);
        let p = Vec3::new(1.0, 2.0, 3.0);
        let w = domain_warp(&n, p, 0.5, 0.0);
        assert!((w - p).length() < 1e-6);
    }
}
