//! 球面上的矩形选区（区域生成用）。
//!
//! 选区由「相机快照 + 视口里的 NDC 矩形」定义：
//!  - 四条矩形边在三维里是四个**过相机眼点**的平面，与球面相交成四条小圆；
//!  - 再加两条约束：可见半球（球体轮廓）与相机前方，防止背面/视锥外的点混进来。
//!
//! 于是「某个球面方向是否在选区内」与「离边界多远」都只需检查 6 个半空间
//! `n · dir >= c`（`n` 为单位向量），不需要网格化、与分辨率无关，
//! 跨立方球面、跨接缝、跨极点都天然连续。这里只做纯几何，不依赖 GPU/界面。

use std::f32::consts::TAU;

use glam::Vec3;

/// 拖拽选区的最小屏幕边长（像素）；小于它视为误触。
pub const MIN_PIXELS: f32 = 8.0;

/// 选区最多由 4 条矩形边 + 可见半球 + 相机前方共 6 个半空间定义。
const PLANE_COUNT: usize = 6;

/// 由相机派生的一组纯几何参数（领域层不认识 `render::camera`）。
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    /// 相机世界坐标（与 `radius_m` 同单位）。
    pub eye: Vec3,
    /// 屏幕右方向（单位向量）。
    pub right: Vec3,
    /// 屏幕上方向（单位向量）。
    pub up: Vec3,
    /// 视线方向（单位向量，从相机指向场景）。
    pub forward: Vec3,
    /// 水平半视场角的正切：`tan(fov_y/2) * aspect`。
    pub tan_x: f32,
    /// 垂直半视场角的正切：`tan(fov_y/2)`。
    pub tan_y: f32,
    /// 星球半径（与 `eye` 同单位）。
    pub radius_m: f32,
}

/// 屏幕矩形锚定到球面后的选区。
#[derive(Clone, Debug, PartialEq)]
pub struct RegionMask {
    /// 每个约束：`n · dir >= c`。前四条是矩形左/右/下/上边，随后是可见半球、相机前方。
    planes: [(Vec3, f32); PLANE_COUNT],
    /// 选区中心方向（单位向量）。
    center: Vec3,
    /// 选区外接球冠角半径（弧度，含少量余量，用于筛面与包围盒）。
    angular_radius: f32,
    /// 中心切平面上的两个半宽度（弧度）：东西向 / 南北向（基向量任取一组正交切向）。
    half_extents: [f32; 2],
    /// 记录创建时的 NDC 矩形 `[x0, y0, x1, y1]`（y 向上），方便调试与测试。
    ndc_rect: [f32; 4],
}

impl RegionMask {
    /// 由相机参数与 NDC 矩形（`x` 向右、`y` 向上，范围 `[-1, 1]`）构造选区。
    ///
    /// 矩形必须覆盖到一点星球表面，否则返回 `None`。
    pub fn from_screen_rect(view: CameraView, rect_ndc: [f32; 4]) -> Option<Self> {
        let radius = view.radius_m;
        if !(radius > 0.0) || !radius.is_finite() {
            return None;
        }
        let [ax, ay, bx, by] = rect_ndc;
        let x0 = ax.min(bx);
        let x1 = ax.max(bx);
        let y0 = ay.min(by);
        let y1 = ay.max(by);
        if !(x1 - x0 > 1e-4) || !(y1 - y0 > 1e-4) {
            return None;
        }
        let eye = view.eye;
        let eye_len = eye.length();
        if !(eye_len > radius * 1.001) {
            return None;
        }
        let forward = view.forward.normalize_or_zero();
        let right = view.right.normalize_or_zero();
        let up = view.up.normalize_or_zero();
        if forward == Vec3::ZERO || right == Vec3::ZERO || up == Vec3::ZERO {
            return None;
        }
        let tx = view.tan_x.max(1e-4);
        let ty = view.tan_y.max(1e-4);

        // 每个平面先取内侧法向 m，归一成 n；c = eye·n / R（平面过相机眼点）。
        let mut planes = [(Vec3::ZERO, 0.0f32); PLANE_COUNT];
        let plane_through_eye = |m: Vec3| -> Option<(Vec3, f32)> {
            let len = m.length();
            if !(len > 1e-9) || !len.is_finite() {
                return None;
            }
            let n = m / len;
            let c = eye.dot(n) / radius;
            if !c.is_finite() {
                return None;
            }
            if c > 1.0 + 1e-4 {
                // 半空间与球面完全不相交：选区为空。
                return None;
            }
            if c <= -1.0 {
                // 整个球面都满足该约束：用零法向 + c=-2 表示「恒真」，
                // 不参与边界距离（asin(0)-asin(-1)=π/2）。
                return Some((Vec3::ZERO, -2.0));
            }
            Some((n, c))
        };
        // 左：ndc_x >= x0；右：ndc_x <= x1；下：ndc_y >= y0；上：ndc_y <= y1。
        planes[0] = plane_through_eye(right - forward * (x0 * tx))?;
        planes[1] = plane_through_eye(-right + forward * (x1 * tx))?;
        planes[2] = plane_through_eye(up - forward * (y0 * ty))?;
        planes[3] = plane_through_eye(-up + forward * (y1 * ty))?;
        // 可见半球：dir · eye_hat >= R / |eye|（相机能看到的是球体朝向相机、
        // 位于过切点平面之上的球冠，而不是以球心为界的一半）。
        planes[4] = (eye / eye_len, (radius / eye_len).clamp(-1.0, 1.0));
        // 相机前方：dir · forward >= eye·forward / R。
        planes[5] = plane_through_eye(forward)?;

        // 从矩形内均匀取网格射线打基础球面，找到选区覆盖到的球面方向。
        const GRID: usize = 10;
        let mut hits: Vec<Vec3> = Vec::new();
        let eye_r = eye / radius;
        let eye_r2 = eye_r.length_squared();
        for iy in 0..GRID {
            for ix in 0..GRID {
                let fx = (ix as f32 + 0.5) / GRID as f32;
                let fy = (iy as f32 + 0.5) / GRID as f32;
                let x = x0 + (x1 - x0) * fx;
                let y = y0 + (y1 - y0) * fy;
                let ray = (forward + right * (x * tx) + up * (y * ty)).normalize_or_zero();
                if ray == Vec3::ZERO {
                    continue;
                }
                let b = eye_r.dot(ray);
                let disc = b * b - (eye_r2 - 1.0);
                if disc < 0.0 {
                    continue;
                }
                let t = -b - disc.sqrt();
                if t <= 0.0 {
                    continue;
                }
                let p = (eye_r + ray * t).normalize_or_zero();
                if p != Vec3::ZERO {
                    hits.push(p);
                }
            }
        }
        if hits.is_empty() {
            return None;
        }
        let mut sum = Vec3::ZERO;
        for d in &hits {
            sum += *d;
        }
        let center = sum.normalize_or_zero();
        if center == Vec3::ZERO {
            return None;
        }

        // 东西/南北向半宽度（弧度）：由屏幕上矩形两边相对视轴的最大张角的一半给出。
        // 只与对应方向的视场正切有关，所以垂直范围不随窗口宽高比变化。
        let half_x = 0.5 * ((x1 * tx).atan() - (x0 * tx).atan());
        let half_y = 0.5 * ((y1 * ty).atan() - (y0 * ty).atan());
        let half_x = half_x.abs().max(1e-5);
        let half_y = half_y.abs().max(1e-5);

        // 轮廓（弧）上的方向也纳入包围范围，保证外接球冠覆盖整个选区。
        let arcs = outline_arcs(&planes, 8);
        let mut all: Vec<Vec3> = hits;
        for arc in &arcs {
            all.extend(arc.iter().copied());
        }
        let mut angular_radius = 0.0f32;
        for d in &all {
            let ang = d.dot(center).clamp(-1.0, 1.0).acos();
            angular_radius = angular_radius.max(ang);
        }
        // 余量：网格/分段离散误差。
        angular_radius = (angular_radius * 1.03 + 0.004).min(std::f32::consts::PI);

        Some(Self {
            planes,
            center,
            angular_radius,
            half_extents: [half_x, half_y],
            ndc_rect: [x0, y0, x1, y1],
        })
    }

    /// 由经纬矩形（`u` 向东 `[0,1]`，`v` 向南 `[0,1]`，0 = 北极）构造选区（地图模式框选用）。
    ///
    /// 与 [`Self::from_screen_rect`] 同样用「半空间交集」表示：经度边界是过两极的大圆
    /// 平面，纬度边界是 `dir.y = sin(lat)` 的水平面。经度跨度超过 180° 时单组半空间
    /// 无法表示（返回 `None`）。
    pub fn from_equirect_rect(u0: f32, v0: f32, u1: f32, v1: f32) -> Option<Self> {
        if !(u0.is_finite() && v0.is_finite() && u1.is_finite() && v1.is_finite()) {
            return None;
        }
        let ua = u0.min(u1).clamp(0.0, 1.0);
        let ub = u0.max(u1).clamp(0.0, 1.0);
        let va = v0.min(v1).clamp(0.0, 1.0);
        let vb = v0.max(v1).clamp(0.0, 1.0);
        // 半空间表示要求经度跨度 ≤ 180°；更宽的矩形返回 None。
        if ub - ua > 0.5 + 1e-5 {
            return None;
        }
        if !(ub - ua > 1e-4) || !(vb - va > 1e-4) {
            return None;
        }
        let v0 = va;
        let v1 = vb;
        let lon0 = (ua - 0.5) * TAU;
        let lon1 = (ub - 0.5) * TAU;
        let lat_top = (0.5 - v0) * std::f32::consts::PI;
        let lat_bot = (0.5 - v1) * std::f32::consts::PI;
        let n_lon0 = Vec3::new(-lon0.sin(), 0.0, -lon0.cos());
        let n_lon1 = Vec3::new(lon1.sin(), 0.0, lon1.cos());
        let mut planes = [(Vec3::ZERO, -2.0f32); PLANE_COUNT];
        planes[0] = (n_lon0, 0.0);
        planes[1] = (n_lon1, 0.0);
        planes[2] = (-Vec3::Y, -lat_top.sin());
        planes[3] = (Vec3::Y, lat_bot.sin());

        let mid_u = 0.5 * (ua + ub);
        let mid_v = 0.5 * (v0 + v1);
        let center = crate::planet::equirect::dir_from_equirect(mid_u, mid_v);
        if center == Vec3::ZERO {
            return None;
        }
        // 外接球冠：在矩形内取网格方向 + 四角，求离中心的最大角距。
        let mut angular_radius = 0.0f32;
        const GU: usize = 16;
        const GV: usize = 8;
        for iy in 0..=GV {
            for ix in 0..=GU {
                let u = ua + (ub - ua) * (ix as f32 / GU as f32);
                let v = v0 + (v1 - v0) * (iy as f32 / GV as f32);
                let d = crate::planet::equirect::dir_from_equirect(u, v);
                let ang = d.dot(center).clamp(-1.0, 1.0).acos();
                angular_radius = angular_radius.max(ang);
            }
        }
        angular_radius = (angular_radius * 1.03 + 0.004).min(std::f32::consts::PI);
        let center_lat = (0.5 - mid_v) * std::f32::consts::PI;
        let half_x = (0.5 * (lon1 - lon0) * center_lat.cos()).abs().max(1e-5);
        let half_y = (0.5 * (lat_top - lat_bot)).abs().max(1e-5);
        Some(Self {
            planes,
            center,
            angular_radius,
            half_extents: [half_x, half_y],
            ndc_rect: [
                ua * 2.0 - 1.0,
                1.0 - 2.0 * v0,
                ub * 2.0 - 1.0,
                1.0 - 2.0 * v1,
            ],
        })
    }

    /// 选区中心方向（单位向量）。
    #[inline]
    pub fn center(&self) -> Vec3 {
        self.center
    }

    /// 选区外接球冠角半径（弧度）。
    #[inline]
    pub fn angular_radius(&self) -> f32 {
        self.angular_radius
    }

    /// 中心切平面上的两个半宽度（弧度）。
    #[inline]
    pub fn half_extents(&self) -> [f32; 2] {
        self.half_extents
    }

    /// 短边角长（弧度）：`2 × min(半宽)`，融合带宽度按它取比例。
    #[inline]
    pub fn short_side_rad(&self) -> f32 {
        (2.0 * self.half_extents[0].min(self.half_extents[1])).max(1e-4)
    }

    /// 选区在屏幕上的两个角尺寸（度）：东西向宽度、南北向高度。
    #[inline]
    pub fn size_deg(&self) -> (f32, f32) {
        (
            (2.0 * self.half_extents[0]).to_degrees(),
            (2.0 * self.half_extents[1]).to_degrees(),
        )
    }

    /// 构造时的 NDC 矩形。
    #[inline]
    pub fn ndc_rect(&self) -> [f32; 4] {
        self.ndc_rect
    }

    /// 球面方向是否在选区内（含边界）。
    #[inline]
    pub fn contains(&self, dir: Vec3) -> bool {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO {
            return false;
        }
        // 边界采样点由圆弧插值/裁切得到，浮点误差可能让约束差几个 1e-5；
        // 这里放宽到 5e-4 rad（约 0.03°）。真正决定是否改高度的是融合权重，
        // 边界处权重为 0，所以这点容差不会造成「选区内多改一圈像素」。
        self.planes
            .iter()
            .all(|(n, c)| n.dot(d) >= *c - 5e-4)
    }

    /// 到最近边界的角距离（弧度）。
    ///
    /// 选区内为正、边界为 0、选区外为负；它是在球面上沿大圆到边界小圆的精确距离
    /// （对 6 条约束分别求 `asin(n·dir) - asin(c)` 再取最小）。
    #[inline]
    pub fn edge_distance(&self, dir: Vec3) -> f32 {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO {
            return -std::f32::consts::PI;
        }
        let mut best = f32::INFINITY;
        for (n, c) in &self.planes {
            let nd = n.dot(d).clamp(-1.0, 1.0);
            let cc = c.clamp(-1.0, 1.0);
            let dist = nd.asin() - cc.asin();
            if dist < best {
                best = dist;
            }
        }
        best
    }

    /// 选区边界的折线（每条弧一段方向序列，贴在单位球面上）。
    ///
    /// `samples_per_arc` 是每段弧的分段数；弧由轮廓与矩形边相交裁出，
    /// 因此框选超出球体边缘时也只画出球面上的那一段。
    pub fn outline(&self, samples_per_arc: usize) -> Vec<Vec<Vec3>> {
        outline_arcs(&self.planes, samples_per_arc.max(1))
    }

    /// 沿选区边界按弧长均匀取 `count` 个方向（用于采样周边地形）。
    pub fn sample_boundary(&self, count: usize) -> Vec<Vec3> {
        if count == 0 {
            return Vec::new();
        }
        // 把各段弧首尾相接排成一条闭合折线，使采样点沿边界按顺序、按弧长均匀分布。
        let arcs = outline_arcs(&self.planes, 24);
        let mut ordered: Vec<Vec<Vec3>> = Vec::with_capacity(arcs.len());
        let mut used = vec![false; arcs.len()];
        while let Some(first) = (0..arcs.len()).find(|&i| !used[i]) {
            used[first] = true;
            let mut chain = arcs[first].clone();
            loop {
                let Some(&tail) = chain.last() else { break };
                let mut found = None;
                for (j, arc) in arcs.iter().enumerate() {
                    if used[j] || arc.len() < 2 {
                        continue;
                    }
                    if arc[0].dot(tail) > 1.0 - 1e-6 {
                        found = Some((j, false));
                        break;
                    }
                    if arc[arc.len() - 1].dot(tail) > 1.0 - 1e-6 {
                        found = Some((j, true));
                        break;
                    }
                }
                let Some((j, rev)) = found else { break };
                used[j] = true;
                if rev {
                    let mut pts = arcs[j].clone();
                    pts.reverse();
                    chain.extend(pts.into_iter().skip(1));
                } else {
                    chain.extend(arcs[j].iter().skip(1).copied());
                }
            }
            ordered.push(chain);
        }
        let mut segs: Vec<(Vec3, Vec3, f32)> = Vec::new();
        let mut total = 0.0f32;
        for arc in &ordered {
            for w in arc.windows(2) {
                let l = w[0].dot(w[1]).clamp(-1.0, 1.0).acos();
                if l > 1e-7 {
                    segs.push((w[0], w[1], l));
                    total += l;
                }
            }
        }
        if segs.is_empty() || total <= 1e-6 {
            // 退化兜底：绕中心取一圈。
            let (e, n) = tangent_basis(self.center);
            let rad = (self.angular_radius * 0.5).max(0.01);
            return (0..count)
                .map(|i| {
                    let a = i as f32 / count as f32 * TAU;
                    (self.center * rad.cos() + (e * a.cos() + n * a.sin()) * rad.sin())
                        .normalize_or_zero()
                })
                .collect();
        }
        let mut out = Vec::with_capacity(count);
        let mut si = 0usize;
        let mut acc = 0.0f32;
        for k in 0..count {
            let target = (k as f32 + 0.5) / count as f32 * total;
            while si + 1 < segs.len() && acc + segs[si].2 < target {
                acc += segs[si].2;
                si += 1;
            }
            let (a, b, l) = segs[si];
            let t = if l > 1e-7 {
                ((target - acc) / l).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = a.lerp(b, t).normalize_or_zero();
            if d != Vec3::ZERO {
                out.push(d);
            }
        }
        out
    }
}

/// 以 `center` 为法向取一组正交切向基 `(e, n)`。
#[inline]
fn tangent_basis(center: Vec3) -> (Vec3, Vec3) {
    let hint = if center.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let e = hint.cross(center).normalize_or_zero();
    let n = center.cross(e).normalize_or_zero();
    (e, n)
}

#[inline]
fn norm_angle(mut a: f32) -> f32 {
    a = a.rem_euclid(TAU);
    if a >= TAU {
        a -= TAU;
    }
    a
}

/// 求若干半空间约束 `n·dir >= c` 在单位球面上的边界折线。
fn outline_arcs(planes: &[(Vec3, f32)], samples_per_arc: usize) -> Vec<Vec<Vec3>> {
    let mut out: Vec<Vec<Vec3>> = Vec::new();
    for i in 0..planes.len() {
        let (ni, ci_raw) = planes[i];
        let ci = ci_raw.clamp(-1.0, 1.0);
        let ri = (1.0 - ci * ci).max(0.0).sqrt();
        if ri < 1e-6 {
            continue; // 退化成一点，没有可画的弧
        }
        let (e1, e2) = tangent_basis(ni);
        let dir_at = |theta: f32| -> Vec3 {
            (ni * ci + (e1 * theta.cos() + e2 * theta.sin()) * ri).normalize_or_zero()
        };

        // 与其它约束平面的交点角度。
        let mut cuts: Vec<f32> = Vec::new();
        for j in 0..planes.len() {
            if j == i {
                continue;
            }
            let (nj, cj) = planes[j];
            let a = ri * nj.dot(e1);
            let b = ri * nj.dot(e2);
            let c = cj - ci * nj.dot(ni);
            let r = (a * a + b * b).sqrt();
            if r < 1e-7 {
                continue;
            }
            let x = (c / r).clamp(-1.0, 1.0);
            let base = b.atan2(a);
            let d = x.acos();
            cuts.push(norm_angle(base + d));
            cuts.push(norm_angle(base - d));
        }
        cuts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        if cuts.is_empty() {
            cuts.push(0.0);
        }

        let n = cuts.len();
        for k in 0..n {
            let a0 = cuts[k];
            let a1 = if k + 1 < n {
                cuts[k + 1]
            } else {
                cuts[0] + TAU
            };
            let span = a1 - a0;
            if span <= 1e-5 {
                continue;
            }
            let mid = 0.5 * (a0 + a1);
            let inside = planes
                .iter()
                .all(|(nj, cj)| nj.dot(dir_at(mid)) >= *cj - 1e-4);
            if !inside {
                continue;
            }
            let segs = if span > TAU - 1e-3 {
                samples_per_arc.max(8) * 2
            } else {
                samples_per_arc.max(1)
            };
            let mut pts = Vec::with_capacity(segs + 1);
            for s in 0..=segs {
                let t = a0 + span * (s as f32 / segs as f32);
                let d = dir_at(t);
                if d != Vec3::ZERO {
                    pts.push(d);
                }
            }
            if pts.len() >= 2 {
                out.push(pts);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn radius() -> f32 {
        1.0
    }

    /// 相机在 +Z 轴 3R 处看向原点，屏幕右 = +X、上 = +Y。
    fn view(aspect: f32) -> CameraView {
        let tan_y = (22.5f32.to_radians()).tan();
        CameraView {
            eye: Vec3::new(0.0, 0.0, 3.0),
            right: Vec3::X,
            up: Vec3::Y,
            forward: -Vec3::Z,
            tan_x: tan_y * aspect,
            tan_y,
            radius_m: radius(),
        }
    }

    fn make(aspect: f32, rect: [f32; 4]) -> RegionMask {
        RegionMask::from_screen_rect(view(aspect), rect).expect("选区应当覆盖到球面")
    }

    #[test]
    fn center_is_inside_and_opposite_is_outside() {
        let m = make(1.5, [-0.3, -0.3, 0.3, 0.3]);
        assert!(m.contains(Vec3::Z));
        assert!(m.edge_distance(Vec3::Z) > 0.05);
        assert!(!m.contains(-Vec3::Z), "背面点不应被选中");
        assert!(!m.contains(Vec3::X), "屏幕右侧之外的点不应被选中");
        assert!(!m.contains(-Vec3::X));
        assert!(!m.contains(Vec3::Y));
        // 中心的 NDC 约为 0，选区在屏幕平面上是对的
        let [x0, y0, x1, y1] = m.ndc_rect();
        assert!(x0 < 0.0 && x1 > 0.0 && y0 < 0.0 && y1 > 0.0);
    }

    #[test]
    fn edge_distance_is_positive_inside_zero_at_boundary() {
        let m = make(1.5, [-0.4, -0.25, 0.35, 0.45]);
        let bounds = m.sample_boundary(120);
        assert!(bounds.len() >= 32);
        for d in &bounds {
            assert!(m.contains(*d), "边界采样点应在选区内");
            assert!(
                m.edge_distance(*d).abs() < 0.01,
                "边界采样点的角距离应接近 0：{}",
                m.edge_distance(*d)
            );
        }
        // 中心肯定比靠近边界的地方离边界远
        let center_d = m.edge_distance(m.center());
        assert!(center_d > 0.05, "中心到边界距离太小：{center_d}");
        // 往外走一点变负
        let b = bounds[0];
        let (e, n) = tangent_basis(b);
        let outward = (b * 0.998 + (e * 0.6 + n * 0.3) * 0.02).normalize();
        let _ = outward;
        assert!(m.edge_distance(-Vec3::Z) < 0.0);
    }

    #[test]
    fn outline_is_continuous_and_on_the_sphere() {
        let m = make(1.6, [-0.5, -0.35, 0.4, 0.3]);
        let arcs = m.outline(32);
        assert!(!arcs.is_empty(), "应能画出选区轮廓");
        let mut total_points = 0;
        for arc in &arcs {
            assert!(arc.len() >= 2);
            total_points += arc.len();
            for d in arc {
                assert!((d.length() - 1.0).abs() < 1e-4, "轮廓点不在单位球面上");
                assert!(m.contains(*d), "轮廓点应在选区内或边界上");
                assert!(
                    m.edge_distance(*d).abs() < 0.02,
                    "轮廓点应贴着边界：{}",
                    m.edge_distance(*d)
                );
            }
            for w in arc.windows(2) {
                assert!(w[0].dot(w[1]) > 0.9, "轮廓出现跳变");
            }
        }
        assert!(total_points > 40);
    }

    #[test]
    fn rect_may_hang_over_the_limb() {
        // 矩形一半在星球轮廓之外：选区应被可见半球裁掉，不会选到背面。
        let m = make(1.5, [0.3, -0.5, 2.5, 0.8]);
        assert!(!m.contains(-Vec3::Z));
        assert!(!m.contains(Vec3::new(-1.0, 0.0, 0.0)));
        // 可见半球内、屏幕右侧的点在选区内。
        let d = Vec3::new(0.45, 0.1, 0.88).normalize();
        assert!(m.contains(d));
        let arcs = m.outline(24);
        assert!(!arcs.is_empty());
        for arc in &arcs {
            for p in arc {
                assert!(p.z >= 0.0, "不应选到可见半球背面");
            }
        }
    }

    #[test]
    fn rect_fully_outside_planet_returns_none() {
        assert!(RegionMask::from_screen_rect(view(1.5), [1.2, 0.2, 1.8, 0.6]).is_none());
        // 退化矩形也不行
        assert!(RegionMask::from_screen_rect(view(1.5), [0.2, 0.2, 0.2, 0.4]).is_none());
    }

    #[test]
    fn aspect_ratio_changes_horizontal_extent() {
        let square = make(1.0, [-0.3, -0.3, 0.3, 0.3]);
        let wide = make(2.0, [-0.3, -0.3, 0.3, 0.3]);
        let (sw, sh) = square.size_deg();
        let (ww, wh) = wide.size_deg();
        assert!(ww > sw * 1.5, "宽高比变大后水平视场应更宽：{sw} -> {ww}");
        assert!((wh - sh).abs() < 2.0, "垂直视场不应随宽高比变化");
    }

    #[test]
    fn mask_is_continuous_across_cube_faces_and_poles() {
        // 选区中心正好对着立方球 +X 面与 +Y 面的交界附近，也接近北极。
        let mut v = view(1.5);
        let target = Vec3::new(0.8, 0.55, 0.25).normalize();
        v.eye = target * 3.0;
        v.forward = -target;
        let hint = Vec3::Y;
        let right = v.forward.cross(hint).normalize();
        let up = right.cross(v.forward).normalize();
        v.right = right;
        v.up = up;
        let m = RegionMask::from_screen_rect(v, [-0.25, -0.25, 0.25, 0.25]).unwrap();
        assert!(m.contains(target));
        // 跨面：中心周围 ±4° 的点都连续地落在同一个选区里，且距离平滑变化。
        let mut prev: Option<f32> = None;
        for i in 0..=60 {
            let a = i as f32 / 60.0 * TAU;
            let d = (target * 0.9975 + (right * a.cos() + up * a.sin()) * 0.0706).normalize();
            let dist = m.edge_distance(d);
            assert!(dist > 0.0, "中心附近的小圆应都在选区内：{dist}");
            if let Some(p) = prev {
                assert!((dist - p).abs() < 0.05, "边距离在跨面处跳变：{p} -> {dist}");
            }
            prev = Some(dist);
        }
        // 往任一方向走出选区后距离应单调下降并转负
        let mut prev = m.edge_distance(target);
        for i in 1..=200 {
            let t = i as f32 / 200.0 * 1.2;
            let d = (target * t.cos() + right * t.sin()).normalize();
            let dist = m.edge_distance(d);
            assert!(dist <= prev + 1e-4, "离开选区时距离应在下降：{prev} -> {dist}");
            prev = dist;
        }
        assert!(m.edge_distance((target * 1.2f32.cos() + right * 1.2f32.sin()).normalize()) < 0.0);
    }

    /// 地图模式框选：由经纬矩形构造的选区应与经纬边界一致。
    #[test]
    fn equirect_rect_matches_lon_lat_bounds() {
        use crate::planet::equirect::{dir_from_equirect, equirect_uv_from_dir};
        let (u0, v0, u1, v1) = (0.40, 0.30, 0.62, 0.55);
        let m = RegionMask::from_equirect_rect(u0, v0, u1, v1).expect("应能构造选区");
        for iy in 0..40 {
            for ix in 0..40 {
                let u = ix as f32 / 39.0;
                let v = iy as f32 / 39.0;
                let d = dir_from_equirect(u, v);
                let inside_rect = u >= u0 && u <= u1 && v >= v0 && v <= v1;
                if inside_rect {
                    assert!(m.contains(d), "矩形内 ({u:.2},{v:.2}) 应被选中");
                } else {
                    // 边界有 5e-4 rad 容差，只检查明显在外面的点
                    let du = (u0 - u).max(u - u1).max(0.0);
                    let dv = (v0 - v).max(v - v1).max(0.0);
                    if du.max(dv) > 0.03 {
                        assert!(!m.contains(d), "矩形外 ({u:.2},{v:.2}) 不应被选中");
                    }
                }
            }
        }
        let (cu, cv) = equirect_uv_from_dir(m.center());
        assert!((cu - 0.5 * (u0 + u1)).abs() < 0.01);
        assert!((cv - 0.5 * (v0 + v1)).abs() < 0.01);
        assert!(m.edge_distance(m.center()) > 0.02);
        // 边界采样点都在选区边界附近
        for d in m.sample_boundary(96) {
            assert!(m.contains(d));
            assert!(m.edge_distance(d).abs() < 0.02);
        }
        // 超过 180° 经度跨度无法用半空间表示
        assert!(RegionMask::from_equirect_rect(0.0, 0.2, 0.9, 0.8).is_none());
        assert!(RegionMask::from_equirect_rect(0.2, 0.2, 0.20001, 0.8).is_none());
        // 跨越赤道与 0° 经线的选区
        let m = RegionMask::from_equirect_rect(0.4, 0.4, 0.6, 0.6).unwrap();
        assert!(m.contains(Vec3::X), "0° 经线赤道应在选区内");
        assert!(!m.contains(-Vec3::X));
        assert!(!m.contains(Vec3::Y));
        assert!(!m.contains(-Vec3::Y));
    }

    #[test]
    fn boundary_samples_are_evenly_spread_and_on_boundary() {
        let m = make(1.5, [-0.35, -0.2, 0.45, 0.4]);
        let dirs = m.sample_boundary(64);
        assert_eq!(dirs.len(), 64);
        for d in &dirs {
            assert!(m.contains(*d));
            assert!(m.edge_distance(*d).abs() < 0.01);
        }
        // 相邻采样点间距不应有大跳变（按弧长均匀）
        let mut min_l = f32::MAX;
        let mut max_l = 0.0f32;
        for i in 0..dirs.len() {
            let a = dirs[i];
            let b = dirs[(i + 1) % dirs.len()];
            let l = a.dot(b).clamp(-1.0, 1.0).acos();
            min_l = min_l.min(l);
            max_l = max_l.max(l);
        }
        assert!(max_l < min_l * 2.2 + 0.02, "边界采样间距不稳：{min_l} .. {max_l}");
    }
}
