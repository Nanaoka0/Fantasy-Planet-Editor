//! 高度场存储与量化。
//!
//! 每个面存一份 `u16` 高度图，带 4 像素 halo（从相邻面复制过来的边缘数据）。
//! halo 的意义：平滑、法线、侵蚀这类邻域运算在面边界处能读到正确的邻居，
//! 从而消除接缝。
//!
//! 之所以用 `u16` 而不是 `f32`：
//!  - 8192² × 6 的 `f32` 要 1.6 GB，`u16` 只要 805 MB；
//!  - 16 位在 ±11000m 的量程下精度约 0.34m，对地形足够；
//!  - 导出 16-bit PNG 时不需要再转换。

use glam::Vec3;

use crate::planet::cube::{face_st_from_dir, Face};

/// 量化范围：把 `u16` 线性映射到米。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightRange {
    /// 对应 `u16 == 0` 的海拔（米），通常是海沟深度。
    pub min_m: f32,
    /// 对应 `u16 == 65535` 的海拔（米），通常是最高峰。
    pub max_m: f32,
}

impl HeightRange {
    /// 默认量程：-11000m（马里亚纳海沟）到 +9000m（珠峰）。
    pub const DEFAULT: HeightRange = HeightRange {
        min_m: -11_000.0,
        max_m: 9_000.0,
    };

    /// 米 -> 量化值。超范围会被截断。
    #[inline]
    pub fn to_u16(self, meters: f32) -> u16 {
        let span = (self.max_m - self.min_m).max(1e-6);
        let t = ((meters - self.min_m) / span).clamp(0.0, 1.0);
        (t * u16::MAX as f32).round() as u16
    }

    /// 量化值 -> 米。
    #[inline]
    pub fn to_meters(self, q: u16) -> f32 {
        let t = q as f32 / u16::MAX as f32;
        self.min_m + t * (self.max_m - self.min_m)
    }

    /// 单个量化步长对应的米数，用于估算精度。
    #[inline]
    pub fn step_m(self) -> f32 {
        (self.max_m - self.min_m) / u16::MAX as f32
    }
}

/// 半开区间表示的脏矩形，坐标是**面内像素坐标**（不含 halo 偏移）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl DirtyRect {
    /// 空矩形（用于累加起点）。
    pub const EMPTY: DirtyRect = DirtyRect {
        x0: u32::MAX,
        y0: u32::MAX,
        x1: 0,
        y1: 0,
    };

    /// 单个像素的矩形。
    #[inline]
    pub fn texel(x: u32, y: u32) -> Self {
        Self {
            x0: x,
            y0: y,
            x1: x + 1,
            y1: y + 1,
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    pub fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub fn area(self) -> u64 {
        self.width() as u64 * self.height() as u64
    }

    /// 并入另一个矩形。
    #[inline]
    pub fn union(self, other: DirtyRect) -> DirtyRect {
        if other.is_empty() {
            return self;
        }
        if self.is_empty() {
            return other;
        }
        DirtyRect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    /// 截断到 `res × res` 的面内范围。
    #[inline]
    pub fn clamp_to(self, res: u32) -> DirtyRect {
        DirtyRect {
            x0: self.x0.min(res),
            y0: self.y0.min(res),
            x1: self.x1.min(res),
            y1: self.y1.min(res),
        }
    }

    /// 按整数对齐切分成 tile（用于撤销快照与分块上传）。
    pub fn tiles(self, tile: u32) -> impl Iterator<Item = DirtyRect> {
        let mut out = Vec::new();
        if tile == 0 {
            return out.into_iter();
        }
        let tx0 = self.x0 / tile;
        let ty0 = self.y0 / tile;
        let tx1 = (self.x1 + tile - 1) / tile;
        let ty1 = (self.y1 + tile - 1) / tile;
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                out.push(DirtyRect {
                    x0: tx * tile,
                    y0: ty * tile,
                    x1: ((tx + 1) * tile).min(self.x1),
                    y1: ((ty + 1) * tile).min(self.y1),
                });
            }
        }
        out.into_iter()
    }
}

/// 单个面的高度图，带 halo。
pub struct FaceHeight {
    res: u32,
    halo: u32,
    data: Vec<u16>,
    stride: u32,
}

impl FaceHeight {
    /// 新建一个全零（等于 `HeightRange.min_m`）的面。
    ///
    /// # Panics
    /// `res` 必须大于 0。
    pub fn new(res: u32, halo: u32) -> Self {
        assert!(res > 0, "face resolution must be > 0");
        let stride = res + halo * 2;
        Self {
            res,
            halo,
            data: vec![0; (stride * stride) as usize],
            stride,
        }
    }

    #[inline]
    pub fn res(&self) -> u32 {
        self.res
    }

    #[inline]
    pub fn halo(&self) -> u32 {
        self.halo
    }

    #[inline]
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// 原始数据，长度 `stride²`，索引顺序为行优先。
    #[inline]
    pub fn raw(&self) -> &[u16] {
        &self.data
    }

    /// 带 halo 的坐标（`x, y` 可为负或超出 `res`），越界会被截断到 halo 边缘。
    #[inline]
    fn raw_index(&self, x: i32, y: i32) -> usize {
        let h = self.halo as i32;
        let max = self.stride as i32 - 1;
        let xi = (x + h).clamp(0, max) as usize;
        let yi = (y + h).clamp(0, max) as usize;
        yi * self.stride as usize + xi
    }

    /// 读取面内像素（可读 halo 区域）。
    #[inline]
    pub fn get(&self, x: i32, y: i32) -> u16 {
        self.data[self.raw_index(x, y)]
    }

    /// 写入面内像素（可写 halo 区域）。
    #[inline]
    pub fn set(&mut self, x: i32, y: i32, value: u16) {
        let i = self.raw_index(x, y);
        self.data[i] = value;
    }

    /// 在像素坐标系（中心在 `+0.5`）做双线性采样，返回量化值。
    ///
    /// `fx, fy ∈ [0, res]`；越界会被截断到边缘像素。
    pub fn sample_bilinear(&self, fx: f32, fy: f32) -> f32 {
        let x = fx - 0.5;
        let y = fy - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let tx = x - x0;
        let ty = y - y0;

        let x0 = x0 as i32;
        let y0 = y0 as i32;

        let v00 = self.get(x0, y0) as f32;
        let v10 = self.get(x0 + 1, y0) as f32;
        let v01 = self.get(x0, y0 + 1) as f32;
        let v11 = self.get(x0 + 1, y0 + 1) as f32;

        let a = v00 + (v10 - v00) * tx;
        let b = v01 + (v11 - v01) * tx;
        a + (b - a) * ty
    }

    /// 在面内像素坐标处计算法线（中心差分），返回世界空间方向。
    ///
    /// `meters_per_texel` 是该面在赤道附近的地面分辨率，用于把高度差换算成斜率。
    pub fn normal_at(
        &self,
        x: i32,
        y: i32,
        range: HeightRange,
        dir_center: Vec3,
        tangent_u: Vec3,
        tangent_v: Vec3,
        meters_per_texel: f32,
    ) -> Vec3 {
        let hl = range.to_meters(self.get(x - 1, y));
        let hr = range.to_meters(self.get(x + 1, y));
        let hd = range.to_meters(self.get(x, y - 1));
        let hu = range.to_meters(self.get(x, y + 1));

        let scale = 1.0 / (2.0 * meters_per_texel.max(1e-3));
        let du = (hr - hl) * scale;
        let dv = (hu - hd) * scale;

        // 曲面法线 = 方向向量 - 沿切向的梯度分量
        (dir_center - tangent_u * du - tangent_v * dv).normalize_or_zero()
    }

    /// 读一个面内区域的量化值（行优先，右开区间）。
    ///
    /// 越界会被夹到 `[0, res]`，保证返回值长度与夹过的矩形一致。
    pub fn read_region(&self, rect: DirtyRect) -> Vec<u16> {
        let r = rect.clamp_to(self.res);
        let mut out = Vec::with_capacity(r.area() as usize);
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                out.push(self.get(x as i32, y as i32));
            }
        }
        out
    }

    /// 写回一个面内区域（长度必须等于 `rect.area()`）。
    pub fn write_region(&mut self, rect: DirtyRect, data: &[u16]) {
        let r = rect.clamp_to(self.res);
        assert_eq!(
            data.len(),
            r.area() as usize,
            "区域数据长度不符：{} vs {}",
            data.len(),
            r.area()
        );
        let mut i = 0;
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                self.set(x as i32, y as i32, data[i]);
                i += 1;
            }
        }
    }

    /// 用一整张 `res × res` 的量化数据覆盖面内容（**不动 halo**）。    ///
    /// `data` 为行优先、`y` 随 `t` 增长（与 `generate_faces` 的输出同序）。
    /// 这是热路径（8192² 时 6700 万像素），所以按行 `copy_from_slice`，
    /// 不走逐像素的 `set`。
    ///
    /// # Panics
    /// `data` 长度必须等于 `res²`。
    pub fn write_res(&mut self, data: &[u16]) {
        let res = self.res as usize;
        assert_eq!(data.len(), res * res, "面数据尺寸不符");
        let stride = self.stride as usize;
        let h = self.halo as usize;
        for y in 0..res {
            let dst = (y + h) * stride + h;
            let src = y * res;
            self.data[dst..dst + res].copy_from_slice(&data[src..src + res]);
        }
    }

    /// 从另一个面（或自身）的像素数据填充 halo。
    ///
    /// 由调用方提供“对某个 halo 像素，应该从哪个面的哪个像素取”的映射，
    /// 这样本模块不需要知道立方球拓扑。
    pub fn fill_halo<F>(&mut self, mut source: F)
    where
        F: FnMut(i32, i32) -> Option<(i32, i32)>,
    {
        let h = self.halo as i32;
        let r = self.res as i32;
        for y in -h..(r + h) {
            for x in -h..(r + h) {
                if x >= 0 && x < r && y >= 0 && y < r {
                    continue;
                }
                if let Some((sx, sy)) = source(x, y) {
                    let v = self.get(sx, sy);
                    self.set(x, y, v);
                }
            }
        }
    }
}

/// 六个面的高度场（CPU 权威副本）。
///
/// 这是**唯一的地形真数据**：编辑（M4 的笔刷）改这里，再按脏矩形上传到 GPU；
/// 拾取、光标贴地、导出都从这里读。GPU 生成的 f32 结果也会被读数回来量化进这里。
///
/// 六个面各自带 halo（4px 从邻面复制），保证平滑/法线这类邻域运算跨面正确。
pub struct HeightField {
    res: u32,
    halo: u32,
    range: HeightRange,
    faces: [FaceHeight; 6],
}

impl HeightField {
    /// 建一份全零的高度场（等价于最低海拔）。
    pub fn new(res: u32, halo: u32) -> Self {
        Self::with_range(res, halo, HeightRange::DEFAULT)
    }

    /// 用指定量程建一份空高度场。
    pub fn with_range(res: u32, halo: u32, range: HeightRange) -> Self {
        Self {
            res,
            halo,
            range,
            faces: std::array::from_fn(|_| FaceHeight::new(res, halo)),
        }
    }

    #[inline]
    pub fn res(&self) -> u32 {
        self.res
    }

    #[inline]
    pub fn halo(&self) -> u32 {
        self.halo
    }

    #[inline]
    pub fn range(&self) -> HeightRange {
        self.range
    }

    /// 按面索引读取（`Face as usize`）。
    #[inline]
    pub fn face(&self, face: Face) -> &FaceHeight {
        &self.faces[face as usize]
    }

    /// 按面索引可变读取。
    #[inline]
    pub fn face_mut(&mut self, face: Face) -> &mut FaceHeight {
        &mut self.faces[face as usize]
    }

    /// 把一张 `res²` 的**米**数据（行优先，`y` 随 `t` 增长）量化后写进某个面。
    pub fn set_face_meters(&mut self, face: Face, meters: &[f32]) {
        let range = self.range;
        let quantized: Vec<u16> = meters.iter().map(|&m| range.to_u16(m)).collect();
        self.face_mut(face).write_res(&quantized);
    }

    /// 把六个面的米数据一次性写入（顺序同 `Face::ALL`）。
    ///
    /// 量化在 8192² 时是 6700 万次浮点运算，单线程要几十毫秒，
    /// 所以按面并行——六个面天然独立。
    pub fn set_all_meters(&mut self, faces: &[Vec<f32>]) {
        use rayon::prelude::*;

        assert_eq!(faces.len(), 6, "必须正好六个面");
        let range = self.range;
        let quantized: Vec<Vec<u16>> = faces
            .par_iter()
            .map(|data| data.iter().map(|&m| range.to_u16(m)).collect())
            .collect();
        for (face, data) in Face::ALL.iter().zip(&quantized) {
            self.face_mut(*face).write_res(data);
        }
    }

    /// 沿球面方向采样高度（米，相对海平面）。
    ///
    /// 用双线性插值，且把采样点夹到 `[0.5, res-0.5]`——只读真实像素，
    /// 绝不读到还没填充的 halo，因此不需要先跑 `fill_halo`。
    pub fn height_m(&self, dir: Vec3) -> f32 {
        let (face, s, t) = face_st_from_dir(dir);
        let res = self.res as f32;
        // s = 2 * (x + 0.5) / res - 1  =>  像素坐标（中心在 .5）
        let fx = ((s * 0.5 + 0.5) * res).clamp(0.5, res - 0.5);
        let fy = ((t * 0.5 + 0.5) * res).clamp(0.5, res - 0.5);
        let q = self.face(face).sample_bilinear(fx, fy);
        self.range.to_meters(q.round().clamp(0.0, u16::MAX as f32) as u16)
    }

    /// 某方向上的地表点（世界坐标，米）。
    #[inline]
    pub fn surface_point(&self, dir: Vec3, planet_radius_m: f32) -> Vec3 {
        dir.normalize_or_zero() * (planet_radius_m + self.height_m(dir))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_round_trip() {
        let r = HeightRange::DEFAULT;
        for m in [-11_000.0, -5_000.0, 0.0, 1_000.0, 4_000.0, 9_000.0] {
            let q = r.to_u16(m);
            let back = r.to_meters(q);
            assert!(
                (back - m).abs() < r.step_m() * 2.0,
                "{m} -> {q} -> {back}"
            );
        }
    }

    #[test]
    fn range_clamps() {
        let r = HeightRange::DEFAULT;
        assert_eq!(r.to_u16(-99_000.0), 0);
        assert_eq!(r.to_u16(99_000.0), u16::MAX);
    }

    #[test]
    fn precision_is_sub_meter() {
        assert!(HeightRange::DEFAULT.step_m() < 0.5);
    }

    #[test]
    fn dirty_rect_union_and_area() {
        let a = DirtyRect::texel(10, 10);
        let b = DirtyRect::texel(20, 30);
        let u = a.union(b);
        assert_eq!(u.x0, 10);
        assert_eq!(u.y1, 31);
        assert_eq!(u.area(), (20 - 10 + 1) as u64 * (30 - 10 + 1) as u64);
    }

    #[test]
    fn dirty_rect_empty_identity() {
        let a = DirtyRect::texel(5, 5);
        assert_eq!(a.union(DirtyRect::EMPTY), a);
        assert_eq!(DirtyRect::EMPTY.union(a), a);
        assert!(DirtyRect::EMPTY.is_empty());
    }

    #[test]
    fn dirty_rect_clamps_to_face() {
        let r = DirtyRect {
            x0: 0,
            y0: 0,
            x1: 100,
            y1: 100,
        }
        .clamp_to(64);
        assert_eq!(r.x1, 64);
        assert_eq!(r.y1, 64);
    }

    #[test]
    fn face_get_set_with_halo() {
        let mut f = FaceHeight::new(8, 2);
        f.set(0, 0, 100);
        assert_eq!(f.get(0, 0), 100);
        // halo 区域可读可写
        f.set(-1, -1, 55);
        assert_eq!(f.get(-1, -1), 55);
        // 越界被夹到 halo 的最外圈（这里是 (-2,-2)），不能 panic
        f.set(-2, -2, 66);
        assert_eq!(f.get(-99, -99), 66);
        assert_eq!(f.get(999, 999), f.get(9, 9));
    }

    #[test]
    fn bilinear_samples_within_range() {
        let mut f = FaceHeight::new(4, 1);
        for y in 0..4 {
            for x in 0..4 {
                f.set(x, y, (x * 4 + y) as u16 * 100);
            }
        }
        for i in 0..=40 {
            let t = i as f32 / 10.0;
            let v = f.sample_bilinear(t, t);
            assert!((0.0..=1500.0).contains(&v), "sample out of range: {v}");
        }
    }

    #[test]
    fn bilinear_hits_texel_centers() {
        let mut f = FaceHeight::new(4, 1);
        f.set(1, 1, 1000);
        // 像素 (1,1) 的中心在 (1.5, 1.5)
        assert!((f.sample_bilinear(1.5, 1.5) - 1000.0).abs() < 1e-3);
    }

    #[test]
    fn halo_fill_uses_source_mapping() {
        let mut f = FaceHeight::new(4, 1);
        f.set(0, 0, 42);
        // 把 halo 全部映射到 (0,0)
        f.fill_halo(|_x, _y| Some((0, 0)));
        assert_eq!(f.get(-1, 2), 42);
        assert_eq!(f.get(4, 4), 42);
    }

    #[test]
    fn normal_is_unit_and_points_up_on_flat_terrain() {
        let r = HeightRange::DEFAULT;
        let mut f = FaceHeight::new(8, 1);
        for y in 0..8 {
            for x in 0..8 {
                f.set(x, y, r.to_u16(100.0));
            }
        }
        let n = f.normal_at(
            4,
            4,
            r,
            Vec3::Z,
            Vec3::X,
            Vec3::Y,
            1000.0,
        );
        assert!((n.length() - 1.0).abs() < 1e-4);
        assert!((n - Vec3::Z).length() < 1e-3);
    }
}
