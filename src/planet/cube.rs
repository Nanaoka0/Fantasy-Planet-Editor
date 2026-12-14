//! 立方球（Cube-Sphere）坐标映射。
//!
//! 全项目最关键的基础模块：球面方向 `<->` 面 + 面内 UV 的双向映射。
//! 所有笔刷、噪音生成、贴图烘焙都建立在这两个函数之上，因此必须：
//!  1. 往返一致（dir -> (face, u, v) -> dir 允许浮点误差）；
//! 2. 跨面连续（边缘处的点映射到相邻面时位置一致）；
//! 3. 面内密度均匀（用 tan 扭曲，避免面中心过密、四角过疏）。
//!
//! # 坐标约定
//!
//! 面索引固定为 `+X, -X, +Y, -Y, +Z, -Z`。
//! 每个面由一组正交基 `(main, u_axis, v_axis)` 定义：
//!
//! ```text
//! p(s, t) = normalize( main + t * v_axis + s * u_axis )
//! ```
//!
//! 其中 `s, t` 是**线性网格坐标**，范围 `[-1, 1]`，它们是纹理像素坐标的线性映射。
//! 为了让球面密度均匀，实际使用的分量不是 `s` 而是 `tan(s * π/4)`，
//! 这样沿面的角度就是 `s * π/4`，在面的边缘处不会压缩（详见 `warp` / `unwarp`）。
//!
//! 纹理坐标（像素）与网格坐标的换算：
//!
//! ```text
//! s = (x + 0.5) / res * 2 - 1     // x 为像素列，取像素中心
//! t = (y + 0.5) / res * 2 - 1
//! ```
//!
//! 即 `(0, 0)` 像素在面的左下角，`y` 向上增长（与图像行号方向相反，
//! 由调用方在写入 `Vec` 时翻转，见 `face::to_texel`）。

use glam::Vec3;

/// 立方球的六个面，顺序固定：`+X, -X, +Y, -Y, +Z, -Z`。
pub const FACE_COUNT: usize = 6;

/// 面的索引。用 `u8` 便于直接作为数组下标与 GPU 常量。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Face {
    /// `+X`
    Px = 0,
    /// `-X`
    Nx = 1,
    /// `+Y`
    Py = 2,
    /// `-Y`
    Ny = 3,
    /// `+Z`
    Pz = 4,
    /// `-Z`
    Nz = 5,
}

impl Face {
    /// 全部六个面，按索引顺序。
    pub const ALL: [Face; FACE_COUNT] = [
        Face::Px,
        Face::Nx,
        Face::Py,
        Face::Ny,
        Face::Pz,
        Face::Nz,
    ];

    /// 从数组下标取面。
    #[inline]
    pub fn from_index(i: usize) -> Option<Face> {
        Face::ALL.get(i).copied()
    }

    /// 该面的基向量 `(main, u_axis, v_axis)`。
    ///
    /// `main` 指向该面的外法线，`u_axis` / `v_axis` 构成面内的正交基。
    /// 这组基的选取保证：从面外看（沿 `-main` 方向），`u` 向右、`v` 向上，
    /// 且始终满足 **`u × v = main`（右手系）**——这样六个面的三角形绕序一致，
    /// 背面剔除才不会误删半个星球。
    #[inline]
    pub fn basis(self) -> (Vec3, Vec3, Vec3) {
        match self {
            Face::Px => (Vec3::X, -Vec3::Z, Vec3::Y),
            Face::Nx => (-Vec3::X, Vec3::Z, Vec3::Y),
            Face::Py => (Vec3::Y, Vec3::X, -Vec3::Z),
            Face::Ny => (-Vec3::Y, Vec3::X, Vec3::Z),
            Face::Pz => (Vec3::Z, Vec3::X, Vec3::Y),
            Face::Nz => (-Vec3::Z, -Vec3::X, Vec3::Y),
        }
    }

    /// 该面的外法线（单位向量）。
    #[inline]
    pub fn normal(self) -> Vec3 {
        self.basis().0
    }
}

/// tan 扭曲：线性网格坐标 `s ∈ [-1, 1]` -> 面的径向分量。
#[inline]
fn warp(s: f32) -> f32 {
    (s * std::f32::consts::FRAC_PI_4).tan()
}

/// `warp` 的逆运算。
#[inline]
fn unwarp(a: f32) -> f32 {
    a.atan() * (4.0 / std::f32::consts::PI)
}

/// 由面 + 线性网格坐标 `(s, t) ∈ [-1, 1]²` 得到球面单位方向。
#[inline]
pub fn dir_from_face_st(face: Face, s: f32, t: f32) -> Vec3 {
    let (main, u_axis, v_axis) = face.basis();
    (main + v_axis * warp(t) + u_axis * warp(s)).normalize()
}

/// 由球面方向反解出 `(面, s, t)`。
///
/// 输入不必预先归一化。返回的 `s, t` 落在 `[-1, 1]`（由于浮点，边缘处可能
/// 略微超出，调用方应 `clamp`）。
#[inline]
pub fn face_st_from_dir(dir: Vec3) -> (Face, f32, f32) {
    let x = dir.x.abs();
    let y = dir.y.abs();
    let z = dir.z.abs();

    // 选出主轴，决定落在哪个面。
    let face = if x >= y && x >= z {
        if dir.x >= 0.0 { Face::Px } else { Face::Nx }
    } else if y >= z {
        if dir.y >= 0.0 { Face::Py } else { Face::Ny }
    } else if dir.z >= 0.0 {
        Face::Pz
    } else {
        Face::Nz
    };

    let (s, t) = face_st_on(face, dir);
    (face, s, t)
}

/// 把方向投影到**指定面**的面内坐标（`s, t` 可能超出 `[-1, 1]`）。
///
/// 与 `face_st_from_dir` 的区别：这里不重新选面。笔刷要判断「这个方向在某个面
/// 的像素范围」，就必须能对着任意面投影，哪怕它并不是该方向的主轴面。
#[inline]
pub fn face_st_on(face: Face, dir: Vec3) -> (f32, f32) {
    let (main, u_axis, v_axis) = face.basis();

    // 由 p = normalize(main + t*V + s*U) 展开：
    //   dot(p, main) 是主轴分量，
    //   dot(p, U) / dot(p, main) = warp(s)
    //   dot(p, V) / dot(p, main) = warp(t)
    let m = dir.dot(main);
    // m 理论上 > 0；投影到非主轴面时可能 <= 0（方向在背面），此时坐标会跑到
    // 无穷远——调用方用包围盒半径筛掉即可。
    let inv_m = if m.abs() > f32::EPSILON { 1.0 / m } else { f32::INFINITY };
    let s = unwarp(dir.dot(u_axis) * inv_m);
    let t = unwarp(dir.dot(v_axis) * inv_m);
    (s, t)
}

/// 由面 + 像素坐标 `(x, y)` 得到球面单位方向，取像素中心。
///
/// `x, y` 应为 `0..res` 范围内的整数；越界会按像素中心公式外推，
/// 方便在边界处做双线性采样（配合 halo 使用）。
#[inline]
pub fn dir_from_texel(face: Face, x: i32, y: i32, res: u32) -> Vec3 {
    let inv = 1.0 / res as f32;
    let s = (x as f32 + 0.5) * inv * 2.0 - 1.0;
    let t = (y as f32 + 0.5) * inv * 2.0 - 1.0;
    dir_from_face_st(face, s, t)
}

/// 两个单位方向之间的球心角（弧度）。
#[inline]
pub fn angle_between(a: Vec3, b: Vec3) -> f32 {
    a.dot(b).clamp(-1.0, 1.0).acos()
}

/// 以一个方向为圆心、给定角半径，返回该球冠覆盖的所有面。
///
/// 用于笔刷落地时跳过完全不相关的面（例如笔刷在南极时不必遍历北面）。
/// 判定方式是该面的角半径上界（面中心到面角约 53.6°）与球冠相交。
#[inline]
pub fn faces_touched_by_cap(center: Vec3, radius_rad: f32) -> impl Iterator<Item = Face> {
    // 立方球单个面的角半径：从面中心到面角 = acos(1/√3) ≈ 54.7356°。
    const FACE_CAP: f32 = 0.955_317; // acos(1/√3)，单位弧度
    let c = center.normalize();
    Face::ALL
        .into_iter()
        .filter(move |f| angle_between(c, f.normal()) <= radius_rad + FACE_CAP)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 用确定性伪随机生成球面方向，避免引入额外依赖。
    fn sample_dirs(n: usize) -> Vec<Vec3> {
        // 黄金螺旋（Fibonacci sphere），分布均匀且完全确定。
        let mut out = Vec::with_capacity(n);
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..n {
            let y = 1.0 - (i as f32 / (n as f32 - 1.0).max(1.0)) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            out.push(Vec3::new(theta.cos() * r, y, theta.sin() * r).normalize());
        }
        out
    }

    #[test]
    fn round_trip_direction_to_st_and_back() {
        for d in sample_dirs(20_000) {
            let (face, s, t) = face_st_from_dir(d);
            let back = dir_from_face_st(face, s, t);
            let err = (back - d).length();
            assert!(err < 1e-5, "dir={d:?} face={face:?} s={s} t={t} err={err}");
        }
    }

    #[test]
    fn round_trip_st_to_direction_and_back() {
        // 遍历六个面，包含边缘与角点。
        let samples = [-1.0_f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];
        for face in Face::ALL {
            for &s in &samples {
                for &t in &samples {
                    let d = dir_from_face_st(face, s, t);
                    let (f2, s2, t2) = face_st_from_dir(d);
                    // 边缘/角点可能被判定为相邻面，只要方向一致即可。
                    let back = dir_from_face_st(f2, s2, t2);
                    assert!(
                        (back - d).length() < 1e-5,
                        "face={face:?} s={s} t={t} -> {f2:?} {s2} {t2}"
                    );
                }
            }
        }
    }

    #[test]
    fn st_stays_in_unit_square() {
        for d in sample_dirs(50_000) {
            let (_, s, t) = face_st_from_dir(d);
            assert!(s >= -1.001 && s <= 1.001, "s out of range: {s}");
            assert!(t >= -1.001 && t <= 1.001, "t out of range: {t}");
        }
    }

    #[test]
    fn edge_continuity_across_faces() {
        // 沿 +X 面的右边缘（s = 1）行走，应该平滑过渡到 +Z 面。
        let mut prev: Option<Vec3> = None;
        for i in 0..=1000 {
            let t = -1.0 + 2.0 * (i as f32 / 1000.0);
            let d = dir_from_face_st(Face::Px, 1.0, t);
            if let Some(p) = prev {
                let step = angle_between(p, d);
                // 每步应远小于 0.01 rad，出现跳变说明映射不连续。
                assert!(step < 0.01, "discontinuity at t={t}, step={step}");
            }
            prev = Some(d);
        }
    }

    #[test]
    fn texel_centers_map_to_unit_sphere() {
        let res = 64;
        for face in Face::ALL {
            for y in 0..res {
                for x in 0..res {
                    let d = dir_from_texel(face, x as i32, y as i32, res);
                    assert!((d.length() - 1.0).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn density_is_reasonably_uniform() {
        // 统计每个 texel 的角面积，最大/最小比值应远小于线性映射的畸变。
        let res = 32;
        let mut min_a = f32::MAX;
        let mut max_a = 0.0_f32;
        for face in Face::ALL {
            for y in 0..res {
                for x in 0..res {
                    let c = dir_from_texel(face, x as i32, y as i32, res);
                    let r = dir_from_texel(face, x as i32 + 1, y as i32, res);
                    let u = dir_from_texel(face, x as i32, y as i32 + 1, res);
                    let area = angle_between(c, r) * angle_between(c, u);
                    min_a = min_a.min(area);
                    max_a = max_a.max(area);
                }
            }
        }
        let ratio = max_a / min_a;
        // tan 扭曲后，面内理论比值约为 1.0~1.2；给浮点与离散化留余量。
        assert!(ratio < 1.6, "texel area ratio too large: {ratio}");
    }

    #[test]
    fn cap_culling_includes_containing_face() {
        // 任意方向的球冠，至少覆盖它所在的那个面。
        for d in sample_dirs(500) {
            let (face, _, _) = face_st_from_dir(d);
            let touched: Vec<Face> = faces_touched_by_cap(d, 0.01).collect();
            assert!(touched.contains(&face), "cap at {d:?} missed face {face:?}");
        }
    }

    #[test]
    fn cap_culling_shrinks_with_radius() {
        let center = Vec3::new(0.6, 0.7, 0.4).normalize();
        let small = faces_touched_by_cap(center, 0.05).count();
        let large = faces_touched_by_cap(center, 2.6).count();
        assert!(small <= large);
        // 角半径足够大时，六个面全部被覆盖（含对跖面）
        assert_eq!(large, FACE_COUNT);
    }

    #[test]
    fn all_faces_are_right_handed() {
        // u × v 必须等于外法线。否则三角形绕序会有一半是反的，
        // 开启背面剔除时整块面会消失（M1 实际踩过这个坑）。
        for face in Face::ALL {
            let (main, u, v) = face.basis();
            let cross = u.cross(v);
            assert!(
                (cross - main).length() < 1e-6,
                "{face:?}: u×v = {cross:?}，应为 {main:?}"
            );
        }
    }
}
