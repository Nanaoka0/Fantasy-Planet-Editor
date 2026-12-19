//! 生成管线内部用的球面高度场采样工具。
//!
//! 生成阶段的侵蚀、水文、气候都按「球面方向」读写高度，而不是在某一张面贴图上
//! 做平面邻域：跨面用立方球映射把越界的虚拟 texel 落到邻面上，接缝自然连续。
//! 这里只依赖 `planet::cube` 与 `glam`，保持领域层纯净。

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use glam::Vec3;

use crate::planet::cube::{dir_from_texel, face_st_from_dir, Face};

/// 极简快速哈希器（FxHash 风格）：侵蚀/水文的稀疏增量表用。
///
/// 标准库默认 SipHash 对「每个液滴每步都要查几次」太慢；这里键都是
/// 由程序生成的下标，不需要抗碰撞攻击性。
#[derive(Default, Clone, Copy)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// 快速哈希表（键是程序生成的下标 / cell 号）。
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// 稀疏增量表（扁平 cell 下标 → 高度变化量，米）。
pub type DeltaMap = FastMap<usize, f32>;

/// 面内像素 -> 该面扁平下标（`face * res² + y * res + x`）。
#[inline]
pub fn cell_index(face: Face, x: u32, y: u32, res: u32) -> usize {
    face as usize * (res as usize) * (res as usize) + y as usize * res as usize + x as usize
}

/// 扁平下标 -> `(face, x, y)`。
#[inline]
pub fn cell_parts(cell: usize, res: u32) -> (Face, u32, u32) {
    let r2 = (res as usize) * (res as usize);
    let face = Face::from_index(cell / r2).unwrap_or(Face::Px);
    let rem = cell % r2;
    (face, (rem % res as usize) as u32, (rem / res as usize) as u32)
}

/// 扁平下标对应的球面单位方向（像素中心）。
#[inline]
pub fn cell_dir(cell: usize, res: u32) -> Vec3 {
    let (face, x, y) = cell_parts(cell, res);
    dir_from_texel(face, x as i32, y as i32, res)
}

/// 按扁平下标读六个面（对外仍用 `Vec<Vec<f32>>` 存储，方便和渲染/编辑器对接）。
#[inline]
pub fn face_value(faces: &[Vec<f32>], res: u32, cell: usize) -> f32 {
    let r2 = (res as usize) * (res as usize);
    let f = cell / r2;
    let rem = cell % r2;
    faces[f][rem]
}

/// 面内虚拟 texel -> 实际面扁平下标。
///
/// 越过面边缘时，用 `dir_from_texel` 把方向外推到球面，再经 `face_st_from_dir`
/// 落到邻面的最近像素。这样双线性采样在接缝处连续，侵蚀液滴跨面不会撞墙。
#[inline]
pub fn actual_cell(face: Face, x: i32, y: i32, res: u32) -> usize {
    let r = res as i32;
    if x >= 0 && y >= 0 && x < r && y < r {
        return cell_index(face, x as u32, y as u32, res);
    }
    let d = dir_from_texel(face, x, y, res);
    let (f2, s, t) = face_st_from_dir(d);
    let tx = (((s * 0.5 + 0.5) * res as f32).floor() as i32).clamp(0, r - 1);
    let ty = (((t * 0.5 + 0.5) * res as f32).floor() as i32).clamp(0, r - 1);
    cell_index(f2, tx as u32, ty as u32, res)
}

/// 双线性采样的四个角：`([cell; 4], [weight; 4])`。
///
/// 权重按 `(00, 10, 01, 11)` 排列，和恒为 1；每个 cell 都是实际面内下标
/// （跨面时已映射到邻面）。
#[inline]
pub fn bilinear_weights(res: u32, dir: Vec3) -> ([usize; 4], [f32; 4]) {
    let d = dir.normalize_or_zero();
    let (face, s, t) = face_st_from_dir(d);
    let r = res as f32;
    let fx = ((s * 0.5 + 0.5) * r - 0.5).clamp(-0.999, r - 0.001);
    let fy = ((t * 0.5 + 0.5) * r - 0.5).clamp(-0.999, r - 0.001);
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let c00 = actual_cell(face, x0, y0, res);
    let c10 = actual_cell(face, x0 + 1, y0, res);
    let c01 = actual_cell(face, x0, y0 + 1, res);
    let c11 = actual_cell(face, x0 + 1, y0 + 1, res);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    ([c00, c10, c01, c11], [w00, w10, w01, w11])
}

/// 按球面方向双线性采样高度（米）。只读，不修改六面。
#[inline]
pub fn sample_height(faces: &[Vec<f32>], res: u32, dir: Vec3) -> f32 {
    let (cells, w) = bilinear_weights(res, dir);
    let mut sum = 0.0;
    for i in 0..4 {
        sum += face_value(faces, res, cells[i]) * w[i];
    }
    sum
}

/// 带局部增量表的双线性采样：`高度 + delta`。
///
/// 侵蚀的每个并行块有自己的增量表，块内液滴顺序执行时能立刻看到彼此的改动，
/// 块之间又不需要共享可变状态。
#[inline]
pub fn sample_height_delta(
    faces: &[Vec<f32>],
    res: u32,
    dir: Vec3,
    delta: &DeltaMap,
) -> f32 {
    let (cells, w) = bilinear_weights(res, dir);
    let mut sum = 0.0;
    for i in 0..4 {
        let c = cells[i];
        let d = delta.get(&c).copied().unwrap_or(0.0);
        sum += (face_value(faces, res, c) + d) * w[i];
    }
    sum
}

/// 把某个高度变化量按双线性权重摊到周围四个 texel 的局部增量表上。
#[inline]
pub fn add_height_delta(delta: &mut DeltaMap, res: u32, dir: Vec3, amount: f32) {
    if amount == 0.0 || !amount.is_finite() {
        return;
    }
    let (cells, w) = bilinear_weights(res, dir);
    for i in 0..4 {
        let ww = w[i];
        if ww > 1e-8 {
            *delta.entry(cells[i]).or_insert(0.0) += amount * ww;
        }
    }
}

/// 把一组面从 `res` 双线性重采样到 `out_res`（逐 texel 按方向采样）。
pub fn resample_faces(faces: &[Vec<f32>], res: u32, out_res: u32) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    if res == out_res {
        return faces.to_vec();
    }
    Face::ALL
        .into_iter()
        .map(|face| {
            let mut out = vec![0.0f32; (out_res as usize) * (out_res as usize)];
            out.par_chunks_mut(out_res as usize)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..out_res {
                        let dir = dir_from_texel(face, x as i32, y as i32, out_res);
                        row[x as usize] = sample_height(faces, res, dir);
                    }
                });
            out
        })
        .collect()
}

/// 把六面扁平化成 `Vec<f32>`，总长 `6 * res²`，方便水文按扁平下标运算。
pub fn flatten(faces: &[Vec<f32>]) -> Vec<f32> {
    let mut out = Vec::with_capacity(faces.iter().map(|f| f.len()).sum());
    for f in faces {
        out.extend_from_slice(f);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::cube::dir_from_face_st;

    fn linear_faces(res: u32) -> Vec<Vec<f32>> {
        Face::ALL
            .into_iter()
            .map(|face| {
                let mut out = vec![0.0f32; (res as usize) * (res as usize)];
                for y in 0..res {
                    for x in 0..res {
                        let d = dir_from_texel(face, x as i32, y as i32, res);
                        out[y as usize * res as usize + x as usize] =
                            d.x * 3000.0 + d.y * 2000.0;
                    }
                }
                out
            })
            .collect()
    }

    #[test]
    fn bilinear_reproduces_texel_center() {
        let res = 24;
        let faces = linear_faces(res);
        for face in Face::ALL {
            for (x, y) in [(0, 0), (5, 7), (res - 1, res - 1), (res / 2, 3)] {
                let d = dir_from_texel(face, x as i32, y as i32, res);
                let got = sample_height(&faces, res, d);
                let want = faces[face as usize][y as usize * res as usize + x as usize];
                assert!((got - want).abs() < 1e-2, "{face:?} ({x},{y}) 采样 {got} != {want}");
            }
        }
    }

    #[test]
    fn bilinear_is_continuous_across_face_seams() {
        let res = 24;
        let faces = linear_faces(res);
        // 沿 +X 面右边缘内外各取一点：跨过 s = 1 后落到邻面，值应连续。
        let eps = 0.004f32;
        for t in [-0.8f32, -0.25, 0.0, 0.4, 0.85] {
            let a = dir_from_face_st(Face::Px, 1.0 - eps, t);
            let b = dir_from_face_st(Face::Px, 1.0 + eps, t);
            let ha = sample_height(&faces, res, a);
            let hb = sample_height(&faces, res, b);
            assert!(
                (ha - hb).abs() < 350.0,
                "接缝两侧高度跳变 {ha} vs {hb}（t={t}）"
            );
        }
    }

    #[test]
    fn bilinear_weights_sum_to_one_and_cells_are_in_range() {
        let res = 16;
        let total = 6 * (res as usize) * (res as usize);
        for d in [
            Vec3::X,
            -Vec3::Y,
            Vec3::new(1.0, 2.0, 3.0).normalize(),
            Vec3::new(-0.3, 0.9, 0.2).normalize(),
        ] {
            let (cells, w) = bilinear_weights(res, d);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            for c in cells {
                assert!(c < total, "cell {c} 越界");
            }
        }
    }

    #[test]
    fn delta_sampling_matches_base_plus_added_delta() {
        let res = 16;
        let faces = linear_faces(res);
        let d = Vec3::new(0.3, 0.5, 0.8).normalize();
        let base = sample_height(&faces, res, d);
        let mut delta = DeltaMap::default();
        add_height_delta(&mut delta, res, d, 123.0);
        let got = sample_height_delta(&faces, res, d, &delta);
        // 增量按双线性权重摊到 4 个 texel，原地采样回来是 amount × Σw²
        // （贴着 texel 中心≈amount；在四格交点处为 amount/4）。总增量守恒。
        let (_, w) = bilinear_weights(res, d);
        let sum_sq: f32 = w.iter().map(|v| v * v).sum();
        assert!(
            (got - (base + 123.0 * sum_sq)).abs() < 1e-2,
            "{got} vs {}",
            base + 123.0 * sum_sq
        );
        let total: f32 = delta.values().sum();
        assert!((total - 123.0).abs() < 1e-2, "总增量不守恒: {total}");
    }
}
