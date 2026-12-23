//! 手绘栅格蒙版：六个面各一张 `0..1` 的权重图。
//!
//! 存储只做纯数据与绘制：不依赖 GPU / 界面。蒙版以立方球面六面贴图保存，
//! 采样时跨面映射到邻面，绘制时按球面角距离衰减，所以跨面、跨接缝连续。
//! 实际模拟时的分辨率（`core_res`）可能与此处不同，由 `gen::layers::mask`
//! 按球面方向重采样。

use glam::Vec3;

use crate::planet::cube::{dir_from_texel, face_st_from_dir, face_st_on, faces_touched_by_cap, Face};

/// 手绘蒙版的默认每面分辨率上限（像素）。足够平滑，又不会为每个图层吃掉几百 MB。
pub const DEFAULT_PAINTED_RES: u32 = 512;

/// 六面 f32 栅格蒙版，值域 `[0, 1]`。
#[derive(Clone, Debug, PartialEq)]
pub struct RasterMask {
    res: u32,
    faces: [Vec<f32>; 6],
}

impl RasterMask {
    /// 新建全 0 蒙版。`res` 至少为 2。
    pub fn new(res: u32) -> Self {
        let res = res.max(2);
        let len = (res as usize) * (res as usize);
        Self {
            res,
            faces: std::array::from_fn(|_| vec![0.0f32; len]),
        }
    }

    #[inline]
    pub fn res(&self) -> u32 {
        self.res
    }

    /// 六个面的只读数据（顺序同 `Face::ALL`）。
    #[inline]
    pub fn faces(&self) -> &[Vec<f32>; 6] {
        &self.faces
    }

    #[inline]
    pub fn face(&self, face: Face) -> &[f32] {
        &self.faces[face as usize]
    }

    #[inline]
    pub fn face_mut(&mut self, face: Face) -> &mut [f32] {
        &mut self.faces[face as usize]
    }

    /// 读面内像素（越界夹到边缘）。
    #[inline]
    pub fn get(&self, face: Face, x: i32, y: i32) -> f32 {
        let r = self.res as i32;
        let x = x.clamp(0, r - 1) as usize;
        let y = y.clamp(0, r - 1) as usize;
        self.faces[face as usize][y * self.res as usize + x]
    }

    /// 写面内像素（越界忽略），返回值是否真的发生变化。
    #[inline]
    pub fn set(&mut self, face: Face, x: i32, y: i32, value: f32) -> bool {
        let r = self.res as i32;
        if x < 0 || y < 0 || x >= r || y >= r {
            return false;
        }
        let v = value.clamp(0.0, 1.0);
        let slot = &mut self.faces[face as usize][y as usize * self.res as usize + x as usize];
        if *slot != v {
            *slot = v;
            true
        } else {
            false
        }
    }

    /// 全部填成同一个值。
    pub fn fill(&mut self, value: f32) {
        let v = value.clamp(0.0, 1.0);
        for f in &mut self.faces {
            f.fill(v);
        }
    }

    /// 全部清零。
    pub fn clear(&mut self) {
        self.fill(0.0);
    }

    /// 是否全为 0。
    pub fn is_empty(&self) -> bool {
        self.faces.iter().flatten().all(|&v| v <= 0.0)
    }

    /// 某 texel 的值；越界时映射到邻面最近 texel（保证跨面采样连续）。
    #[inline]
    fn texel_wrap(&self, face: Face, x: i32, y: i32) -> f32 {
        let r = self.res as i32;
        if x >= 0 && y >= 0 && x < r && y < r {
            return self.faces[face as usize][y as usize * self.res as usize + x as usize];
        }
        let d = dir_from_texel(face, x, y, self.res);
        let (f2, s, t) = face_st_from_dir(d);
        let tx = (((s * 0.5 + 0.5) * self.res as f32).floor() as i32).clamp(0, r - 1);
        let ty = (((t * 0.5 + 0.5) * self.res as f32).floor() as i32).clamp(0, r - 1);
        self.faces[f2 as usize][ty as usize * self.res as usize + tx as usize]
    }

    /// 按球面方向双线性采样（跨面连续）。
    pub fn sample(&self, dir: Vec3) -> f32 {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO {
            return 0.0;
        }
        let (face, s, t) = face_st_from_dir(d);
        let r = self.res as f32;
        let fx = ((s * 0.5 + 0.5) * r - 0.5).clamp(-0.999, r - 0.001);
        let fy = ((t * 0.5 + 0.5) * r - 0.5).clamp(-0.999, r - 0.001);
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let v00 = self.texel_wrap(face, x0, y0);
        let v10 = self.texel_wrap(face, x0 + 1, y0);
        let v01 = self.texel_wrap(face, x0, y0 + 1);
        let v11 = self.texel_wrap(face, x0 + 1, y0 + 1);
        let a = v00 + (v10 - v00) * tx;
        let b = v01 + (v11 - v01) * tx;
        (a + (b - a) * ty).clamp(0.0, 1.0)
    }

    /// 在球面上画一个软边圆斑。
    ///
    /// - `center`：球面方向（不必归一化）；
    /// - `radius_rad`：角半径（弧度）；
    /// - `amount`：正数绘制、负数擦除；中心处每笔增减 `|amount|`，向边缘按
    ///   smoothstep 衰减到 0；结果夹在 `[0, 1]`。
    ///
    /// 返回实际发生变化的 texel 数。
    pub fn paint_dab(&mut self, center: Vec3, radius_rad: f32, amount: f32) -> usize {
        if amount == 0.0 || !amount.is_finite() {
            return 0;
        }
        self.dab(center, radius_rad, |old, falloff| old + amount * falloff)
    }

    /// 把圆斑内的权重向 `target`（0..1）按 `alpha`（每帧收敛比例）混合：
    /// 用于「蒙版权重」笔刷，连续涂抹会稳定收敛到目标权重，而不是无限累加。
    ///
    /// 返回实际发生变化的 texel 数。
    pub fn blend_dab(&mut self, center: Vec3, radius_rad: f32, target: f32, alpha: f32) -> usize {
        if !(alpha > 0.0) || !alpha.is_finite() {
            return 0;
        }
        let target = target.clamp(0.0, 1.0);
        self.dab(center, radius_rad, |old, falloff| {
            old + (target - old) * alpha * falloff
        })
    }

    /// `paint_dab` / `blend_dab` 的公共外壳：按球面角半径遍历受影响的局部像素，
    /// 把 `falloff ∈ [0, 1]`（smoothstep）交给 `apply(old, falloff)` 计算新值。
    fn dab(
        &mut self,
        center: Vec3,
        radius_rad: f32,
        mut apply: impl FnMut(f32, f32) -> f32,
    ) -> usize {
        let c = center.normalize_or_zero();
        if c == Vec3::ZERO || !(radius_rad > 0.0) {
            return 0;
        }
        let radius = radius_rad.min(std::f32::consts::PI);
        let res = self.res;
        let r = res as i32;
        let cos_r = radius.cos();
        // 面内坐标 (s, t) ∈ [-1, 1] 对应约 90°，并带 tan 扭曲；给足余量后
        // 只在局部包围盒里遍历，避免每笔扫全图。
        let margin = (radius * 1.6).min(2.0);
        let mut changed = 0usize;
        let faces: Vec<Face> = if radius > 1.3 {
            Face::ALL.to_vec()
        } else {
            faces_touched_by_cap(c, radius).collect()
        };
        for face in faces {
            let (sc, tc) = face_st_on(face, c);
            let x0 = (((sc - margin) * 0.5 + 0.5) * res as f32).floor() as i32;
            let x1 = (((sc + margin) * 0.5 + 0.5) * res as f32).ceil() as i32;
            let y0 = (((tc - margin) * 0.5 + 0.5) * res as f32).floor() as i32;
            let y1 = (((tc + margin) * 0.5 + 0.5) * res as f32).ceil() as i32;
            let (x0, x1) = (x0.max(0), x1.min(r - 1));
            let (y0, y1) = (y0.max(0), y1.min(r - 1));
            if x0 > x1 || y0 > y1 {
                continue;
            }
            let data = &mut self.faces[face as usize];
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let d = dir_from_texel(face, x, y, res);
                    let cos_a = d.dot(c).clamp(-1.0, 1.0);
                    if cos_a < cos_r {
                        continue;
                    }
                    let ang = cos_a.acos();
                    let t = (1.0 - ang / radius).clamp(0.0, 1.0);
                    let falloff = t * t * (3.0 - 2.0 * t);
                    let idx = y as usize * res as usize + x as usize;
                    let old = data[idx];
                    let new = apply(old, falloff).clamp(0.0, 1.0);
                    if (new - old).abs() > 1e-6 {
                        data[idx] = new;
                        changed += 1;
                    }
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_mask_is_zero_and_clear_works() {
        let mut m = RasterMask::new(32);
        assert!(m.is_empty());
        assert_eq!(m.res(), 32);
        assert_eq!(m.sample(Vec3::Z), 0.0);
        m.fill(0.7);
        assert!(!m.is_empty());
        assert!((m.sample(Vec3::Z) - 0.7).abs() < 1e-5);
        m.clear();
        assert!(m.is_empty());
    }

    #[test]
    fn paint_dab_is_local_and_smooth() {
        let mut m = RasterMask::new(64);
        let changed = m.paint_dab(Vec3::Z, 0.35, 1.0);
        assert!(changed > 0);
        let center = m.sample(Vec3::Z);
        assert!(center > 0.95, "中心应接近满权重: {center}");
        // 远离圆斑的方向保持为 0
        assert_eq!(m.sample(-Vec3::Z), 0.0);
        assert_eq!(m.sample(Vec3::X), 0.0);
        // 软边：距中心一半半径处介于 0 与中心之间
        let mid_dir = (Vec3::Z * 0.175f32.cos() + Vec3::X * 0.175f32.sin()).normalize();
        let mid = m.sample(mid_dir);
        assert!(mid > 0.05 && mid < center, "边缘应平滑衰减: {mid}");
    }

    #[test]
    fn erase_lowers_weight_and_clamps() {
        let mut m = RasterMask::new(48);
        m.paint_dab(Vec3::Z, 0.4, 1.0);
        let before = m.sample(Vec3::Z);
        m.paint_dab(Vec3::Z, 0.4, -0.6);
        let after = m.sample(Vec3::Z);
        assert!(after < before, "擦除应降低权重: {before} -> {after}");
        assert!(after >= 0.0);
        // 过量擦除不会变成负数
        m.paint_dab(Vec3::Z, 0.4, -5.0);
        assert!(m.is_empty());
    }

    #[test]
    fn paint_is_continuous_across_face_seam() {
        // 在 +X 面与 +Z 面的交界附近画一笔，两侧邻面都应得到权重。
        let mut m = RasterMask::new(48);
        let seam = Vec3::new(0.72, 0.1, 0.69).normalize();
        m.paint_dab(seam, 0.25, 1.0);
        let a = m.sample((seam + Vec3::X * 0.02).normalize());
        let b = m.sample((seam - Vec3::X * 0.02).normalize());
        assert!(a > 0.3 && b > 0.3, "接缝两侧都应有权重: {a} / {b}");
        assert!((a - b).abs() < 0.25, "接缝两侧权重不应跳变: {a} vs {b}");
    }

    #[test]
    fn blend_dab_converges_to_target_weight() {
        let mut m = RasterMask::new(64);
        // 反复涂抹向目标权重 0.4 收敛，且不会超过目标值。
        for _ in 0..12 {
            m.blend_dab(Vec3::Z, 0.35, 0.4, 0.4);
        }
        let center = m.sample(Vec3::Z);
        assert!((center - 0.4).abs() < 0.02, "应收敛到目标权重: {center}");
        // 擦除到 0 同样收敛，不出现负值。
        for _ in 0..12 {
            m.blend_dab(Vec3::Z, 0.35, 0.0, 0.4);
        }
        assert!(m.sample(Vec3::Z) < 0.01);
        assert!(m.faces().iter().flatten().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn sample_is_bilinear_between_texels() {
        let mut m = RasterMask::new(16);
        // 在 +Z 面中心附近找一个 texel 并点亮它，采样相邻方向应介于 0 和 1 之间。
        m.set(Face::Pz, 8, 8, 1.0);
        let d = dir_from_texel(Face::Pz, 8, 8, 16);
        assert!((m.sample(d) - 1.0).abs() < 1e-5);
        let d2 = dir_from_texel(Face::Pz, 10, 10, 16);
        assert!(m.sample(d2) < 0.5);
    }
}
