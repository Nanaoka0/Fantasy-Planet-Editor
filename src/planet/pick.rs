//! 拾取：屏幕射线与「位移球面」求交。
//!
//! 这里全是纯几何，不碰 GPU / 窗口，因此可以完整单测。
//!
//! 难点在于地表不是解析球面，而是 `半径 + 高度图` 的位移曲面。做法分两步：
//!
//!  1. **解析定界**：射线与「半径 + 最高地形」的外包围球求交，得到进入点；
//!     再与「半径 + 最低地形」的内球求交，得到穿出壳体处。搜索区间因此只有
//!     `最高 - 最低` 这一层壳的厚度（约 20 km），而不是整条穿过星球的弦。
//!  2. **步进 + 二分**：在区间内等距采样 `f(t) = |p(t)| - (R + h(dir))`，
//!     找到首次由正变负的位置，再二分细化到亚米级。
//!
//! 这套算法对「山脊背面」也会命中最外层的表面，正是笔刷需要的结果。

use glam::Vec3;

use crate::planet::height::HeightField;

/// 世界空间射线，`dir` 保证是单位向量。
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    /// 由「起点 + 方向」构造；方向长度无效时返回 `None`。
    pub fn new(origin: Vec3, dir: Vec3) -> Option<Self> {
        let len = dir.length();
        if !len.is_finite() || len < 1e-9 {
            return None;
        }
        Some(Self {
            origin,
            dir: dir / len,
        })
    }

    /// 射线上参数 `t` 处的点。
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }

    /// 与以原点为球心、半径 `radius` 的球求交，返回两个参数（近、远）。
    pub fn sphere_interval(&self, radius: f32) -> Option<(f32, f32)> {
        let b = self.origin.dot(self.dir);
        let c = self.origin.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        Some((-b - sq, -b + sq))
    }

    /// 与球的最近**前方**交点参数。
    pub fn sphere(&self, radius: f32) -> Option<f32> {
        let (t0, t1) = self.sphere_interval(radius)?;
        if t1 <= 0.0 {
            None
        } else if t0 > 0.0 {
            Some(t0)
        } else {
            Some(t1)
        }
    }
}

/// 高度查询：把「球面方向 -> 海拔（米）」抽出来，方便测试用解析高度。
pub trait HeightQuery {
    fn height_m(&self, dir: Vec3) -> f32;
}

impl HeightQuery for HeightField {
    #[inline]
    fn height_m(&self, dir: Vec3) -> f32 {
        HeightField::height_m(self, dir)
    }
}

/// 一次拾取的结果。
#[derive(Clone, Copy, Debug)]
pub struct SurfaceHit {
    /// 命中处的球面单位方向（就是笔刷中心方向）。
    pub dir: Vec3,
    /// 地表世界坐标（米）。
    pub point: Vec3,
    /// 海拔（米，相对海平面）。
    pub height_m: f32,
    /// 沿射线的距离（米）。
    pub t: f32,
}

/// 拾取时的高度量程，用于卡出搜索壳体。
#[derive(Clone, Copy, Debug)]
pub struct Relief {
    /// 最低海拔（米），通常是海沟。
    pub min_m: f32,
    /// 最高海拔（米）。
    pub max_m: f32,
}

impl Default for Relief {
    fn default() -> Self {
        Self {
            min_m: -11_000.0,
            max_m: 9_000.0,
        }
    }
}

/// 沿射线步进的段数。每段之间只用二分细化精度，不做穿透修正，
/// 因此段数决定「最窄能命中的地形宽度」，128 段在 20 km 壳厚下约 150 m。
const MARCH_STEPS: u32 = 128;
/// 二分细化次数：2^-24 × 20 km ≈ 1 mm，远超需求。
const REFINE_STEPS: u32 = 24;

/// 射线与位移球面求交，返回**最先**命中的表面点。
///
/// `max_relief` 只需要覆盖「比海平面高出的部分」；比 `min_m` 更深的坑
/// 对拾取没有影响（射线不会从一个坑底穿出来），但为了壳体几何简单仍然保留。
pub fn ray_surface(
    ray: &Ray,
    planet_radius_m: f32,
    field: &impl HeightQuery,
    relief: Relief,
) -> Option<SurfaceHit> {
    let outer = planet_radius_m + relief.max_m;
    let inner = planet_radius_m + relief.min_m;

    let (t0_out, t1_out) = ray.sphere_interval(outer)?;
    // 射线从包围球内部出发（相机贴得很近）时，从 0 开始搜。
    let t_start = t0_out.max(0.0);
    if t1_out <= t_start {
        return None;
    }

    // 壳体出口：如果射线穿过内球，就在那里结束；否则一直搜到包围球背面。
    let t_end = match ray.sphere_interval(inner) {
        Some((i0, _i1)) => {
            let enter = i0.max(0.0);
            if enter <= 0.0 {
                // 相机低于「最低地形」球面，直接搜到包围球出口
                t1_out
            } else if enter < t1_out {
                enter
            } else {
                t1_out
            }
        }
        None => t1_out,
    };
    if t_end <= t_start {
        return None;
    }

    // f(t) > 0 表示点在表面之外
    let sample = |t: f32| -> f32 {
        let p = ray.at(t);
        let len = p.length();
        if len < 1e-6 {
            return -1.0;
        }
        len - (planet_radius_m + field.height_m(p / len))
    };

    let mut prev_t = t_start;
    let mut prev_f = sample(t_start);
    for i in 1..=MARCH_STEPS {
        let t = t_start + (t_end - t_start) * (i as f32 / MARCH_STEPS as f32);
        let f = sample(t);
        if f <= 0.0 {
            let (lo, hi) = if prev_f > 0.0 {
                (prev_t, t)
            } else {
                // 起点就已经在表面里（相机埋进地形）：直接取当前位置
                return finish(ray, field, t);
            };
            let mut lo = lo;
            let mut hi = hi;
            for _ in 0..REFINE_STEPS {
                let mid = 0.5 * (lo + hi);
                if sample(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return finish(ray, field, hi);
        }
        prev_t = t;
        prev_f = f;
    }
    None
}

fn finish(ray: &Ray, field: &impl HeightQuery, t: f32) -> Option<SurfaceHit> {
    let point = ray.at(t);
    let dir = point.normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }
    Some(SurfaceHit {
        dir,
        point,
        height_m: field.height_m(dir),
        t,
    })
}
/// 以 `center` 为圆心、角半径 `radius_rad`，在球面上均匀取 `segments` 个方向。
///
/// 这些方向**还没有**乘上高度，调用方按需 `field.surface_point(dir, r)` 贴地。
pub fn ring_dirs(center: Vec3, radius_rad: f32, segments: u32) -> Vec<Vec3> {
    let segments = segments.max(3);
    let c = center.normalize_or_zero();
    if c == Vec3::ZERO {
        return Vec::new();
    }
    // 稳定的切向基：避免中心在极点附近时退化
    let hint = if c.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = c.cross(hint).normalize_or_zero();
    let v = c.cross(u);

    let (sin_r, cos_r) = radius_rad.sin_cos();
    (0..segments)
        .map(|i| {
            let ang = std::f32::consts::TAU * (i as f32 / segments as f32);
            let (sa, ca) = ang.sin_cos();
            (c * cos_r + (u * ca + v * sa) * sin_r).normalize_or_zero()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 解析高度场：始终返回固定海拔，便于验证几何。
    struct Flat(f32);
    impl HeightQuery for Flat {
        fn height_m(&self, _dir: Vec3) -> f32 {
            self.0
        }
    }

    /// 半球高度场：`dir.x > 0` 一侧更高。
    struct Step(f32);
    impl HeightQuery for Step {
        fn height_m(&self, dir: Vec3) -> f32 {
            if dir.x > 0.0 {
                self.0
            } else {
                0.0
            }
        }
    }

    fn ray_towards(dir: Vec3, distance: f32) -> Ray {
        Ray::new(dir * distance, -dir).expect("射线构造失败")
    }

    /// 球体求交的标准结果：从外部正对球心，距离 = |eye| - R。
    #[test]
    fn sphere_hit_distance_is_exact() {
        let r = Ray::new(Vec3::new(0.0, 0.0, 10.0), -Vec3::Z).unwrap();
        let t = r.sphere(4.0).unwrap();
        assert!((t - 6.0).abs() < 1e-5, "t = {t}");
    }

    #[test]
    fn sphere_miss_returns_none() {
        // 与半径 1 的球相切之外（横向偏移 2）
        let r = Ray::new(Vec3::new(2.0, 0.0, 10.0), -Vec3::Z).unwrap();
        assert!(r.sphere(1.0).is_none());
    }

    #[test]
    fn ray_new_rejects_zero_direction() {
        assert!(Ray::new(Vec3::ZERO, Vec3::ZERO).is_none());
    }

    /// 平坦地形：命中点应正好落在 `R + h` 的球面上。
    #[test]
    fn flat_surface_hits_at_radius_plus_height() {
        let radius = 6_371_000.0;
        let h = Flat(1_200.0);
        for d in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, 2.0, -3.0).normalize()] {
            let ray = ray_towards(d, radius * 3.0);
            let hit = ray_surface(&ray, radius, &h, Relief::default()).expect("应当命中");
            assert!(
                (hit.point.length() - (radius + 1_200.0)).abs() < 2.0,
                "命中半径 {} 偏离 {}",
                hit.point.length(),
                radius + 1_200.0
            );
            assert!((hit.dir - d).length() < 1e-4, "方向不对");
            assert!((hit.height_m - 1_200.0).abs() < 1e-3);
        }
    }

    /// 台阶地形：正对着高的一侧必须命中高面，不能穿到低面。
    #[test]
    fn step_surface_hits_the_raised_side() {
        let radius = 1000.0;
        let h = Step(200.0);
        let ray = ray_towards(Vec3::X, 4000.0);
        let hit = ray_surface(&ray, radius, &h, Relief::default()).unwrap();
        assert!(
            (hit.point.length() - 1200.0).abs() < 2.0,
            "高地一侧命中半径 {}",
            hit.point.length()
        );

        let ray = ray_towards(-Vec3::X, 4000.0);
        let hit = ray_surface(&ray, radius, &h, Relief::default()).unwrap();
        assert!(
            (hit.point.length() - 1000.0).abs() < 2.0,
            "低地一侧命中半径 {}",
            hit.point.length()
        );
    }

    /// 射线从星球旁边掠过：不能返回任何命中。
    #[test]
    fn grazing_ray_misses() {
        let radius = 1000.0;
        let h = Flat(0.0);
        let ray = Ray::new(Vec3::new(0.0, 5000.0, 0.0), Vec3::X).unwrap();
        assert!(ray_surface(&ray, radius, &h, Relief::default()).is_none());
    }

    /// 命中点必须严格在「半径 + 该方向真实高度」的球壳内，
    /// 这是「光标贴合起伏」的数学保证。
    #[test]
    fn hit_lies_on_surface_definition() {
        let radius = 6_371_000.0;
        let h = Step(4_000.0);
        for d in [Vec3::new(1.0, 0.2, 0.3), Vec3::new(-1.0, 0.2, 0.3)] {
            let d = d.normalize();
            let ray = ray_towards(d, radius * 2.5);
            let hit = ray_surface(&ray, radius, &h, Relief::default()).unwrap();
            let expect = radius + h.height_m(hit.dir);
            assert!(
                (hit.point.length() - expect).abs() < 3.0,
                "偏移 {} m",
                (hit.point.length() - expect).abs()
            );
        }
    }

    #[test]
    fn ring_points_are_at_the_requested_angle() {
        let center = Vec3::new(0.2, 0.9, -0.4).normalize();
        let radius = 0.25_f32;
        for d in ring_dirs(center, radius, 32) {
            let ang = d.dot(center).clamp(-1.0, 1.0).acos();
            assert!((ang - radius).abs() < 2e-3, "角半径 {ang} != {radius}");
            assert!((d.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn ring_is_closed_and_evenly_spaced() {
        let dirs = ring_dirs(Vec3::Y, 0.3, 48);
        assert_eq!(dirs.len(), 48);
        // 相邻点的夹角应一致
        let first = dirs[0].dot(dirs[1]).clamp(-1.0, 1.0).acos();
        for i in 1..dirs.len() - 1 {
            let ang = dirs[i].dot(dirs[i + 1]).clamp(-1.0, 1.0).acos();
            assert!((ang - first).abs() < 1e-3);
        }
        // 首尾也相邻（闭合）
        let close = dirs[0].dot(dirs[47]).clamp(-1.0, 1.0).acos();
        assert!((close - first).abs() < 1e-3);
    }

    #[test]
    fn ring_works_at_the_pole() {
        // 中心在极点附近也不能退化
        for c in [Vec3::Y, -Vec3::Y, Vec3::new(1e-4, 1.0, 0.0).normalize()] {
            let dirs = ring_dirs(c, 0.1, 16);
            assert_eq!(dirs.len(), 16);
            for d in dirs {
                assert!((d.length() - 1.0).abs() < 1e-4);
            }
        }
    }
}
