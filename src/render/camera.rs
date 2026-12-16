//! 自由轨道相机：像谷歌地球那样绕星球旋转、俯仰、滚转、升降、缩放。
//!
//! # 模型
//!
//! 相机绕**地面目标点**（`lon` / `lat` 对应的地表点）运动，位置由三个角度决定：
//!
//!  - `lon` / `lat`：目标点的经纬度（不再夹紧，可以拖过南北极）；
//!  - `tilt`：从目标点正上方（0）向地平线倾斜的角度（90° = 平视地平线）；
//!  - `bearing`：整个视野绕**视线轴**的旋转，0 = 正北朝上（不限制，可以歪头）。
//!
//! 视线**永远指向目标点**：目标点恒在屏幕中央，画面不会「离开」它。
//! 想抬头看天就把俯仰抬到 90°，想升降就改「高度」（`set_altitude_m`，
//! 单位米，任何俯仰下都真的是相机离地高度）。
//!
//! 关于「北」：`up_ref` 是一个跟着目标点**平行移动**的切向量。
//! 拖过极点时它跟着大圆一起转，所以极点处不会像 `(0,1,0)` 投影那样退化成零向量，
//! 纬度因此不需要再夹在 ±85°。界面直接设经纬度时它会被重置成地理正北。
//!
//! 缩放改变的是**离目标点的高度**，所以镜头会真的朝地面俯冲、地形在画面里放大；
//! 如果相机始终看向球心，改距离只会让可见球冠从 72° 变到 78°，几乎没有缩放感。
//! 而如果只抬高相机、旋转视线来「俯仰」，低空大俯仰会直接把镜头对到太空里——
//! 绕目标点旋转才不会出现这种画面（见 `PROJECT_PLAN.md` M5.5 踩坑 1）。

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Quat, Vec3};

/// 俯仰上限：90° = 视线水平，地平线落在画面中央、上半屏是天空。
///
/// 再往上是「从地面下方仰视」，绕目标点的轨道模型会钻到地表以下，
/// 所以这里停在正水平。
const MAX_TILT: f32 = std::f32::consts::FRAC_PI_2;
/// 最近距离 = 1.005 个星球半径（地球约 32 km 高）。
const MIN_ZOOM: f32 = 1.005;
/// 最远距离 = 30 个星球半径。
const MAX_ZOOM: f32 = 30.0;
/// 拖动灵敏度的上限（弧度 / 像素）= 0.25°/px。
///
/// 远景（> 6 个星球半径）时「抓住地面」换算出来的灵敏度会超过这个值，
/// 那时整个星球在画面里只有几十像素，按比例算会一划转半圈以上。
const MAX_DRAG_SENS: f32 = 0.25 * std::f32::consts::PI / 180.0;
/// 默认视口高度（物理像素）。窗口 resize 时会被真实值覆盖。
const DEFAULT_VIEWPORT_H: f32 = 900.0;
/// 一格滚轮把视点拉向光标的最大角度：0.14 rad ≈ 8°。
const MAX_ZOOM_PULL: f32 = 0.14;
/// 滚轮灵敏度：一格约 22%。
const WHEEL_SENS: f32 = 0.25;

/// 绕地面目标点运行的自由球面轨道相机。
///
/// 相机是**自由**的：目标点可以拖过南北极（北向是平行移动量，不是地理正北），
/// 俯仰可以一直抬到地平线（90°），高度可以直接填（米），方位（滚转）不受限，
/// 可以歪头甚至倒过来看。视线始终指向目标点，画面不会离开它。
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    /// 目标点的经度（弧度）。0 在 +X，+90° 在 +Z。
    pub lon: f32,
    /// 目标点的纬度（弧度），范围 `[-π/2, π/2]`。越过极点时会折到另一侧
    /// （经度同时转 180°），所以可以一路拖过北极再拖回来，不会卡住。
    pub lat: f32,
    /// 方位角：视野绕视线的旋转（0 = 正北朝上）。不限制，可以自由滚转。
    pub bearing: f32,
    /// 俯仰：0 = 正上方俯视，90° = 平视地平线。上限 90°。
    pub tilt: f32,
    /// 到目标点的距离（米）。俯仰为 0 时等于「星球半径 + 高度」。
    pub distance: f32,
    /// 垂直视场角（弧度）。
    pub fov_y: f32,
    /// 星球半径，用于限制缩放范围与近裁面。
    pub planet_radius: f32,
    /// 视口高度（物理像素）。拖动灵敏度按它换算成「地面跟着手走」的速度。
    pub viewport_h: f32,
    /// 目标点处的「北」参考方向（单位切向量）。
    ///
    /// 拖动时它跟着目标点一起平行移动，所以极点处也不会退化；
    /// 界面直接设经纬度时由 `level_north()` 重置成地理正北。
    pub up_ref: Vec3,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        let lon = std::f32::consts::FRAC_PI_2 - 0.6;
        let lat = 0.35;
        Self {
            // 与旧版 yaw = 0.6 / pitch = 0.35 的默认视角等价
            lon,
            lat,
            bearing: 0.0,
            tilt: 0.0,
            distance: 3.2,
            fov_y: 45.0_f32.to_radians(),
            planet_radius: 1.0,
            viewport_h: DEFAULT_VIEWPORT_H,
            up_ref: geographic_north(lon, lat),
        }
    }
}

/// 给定经纬度的地理正北切向量。极点处退化为零向量，调用方要自行兜底。
fn geographic_north(lon: f32, lat: f32) -> Vec3 {
    let (sp, cp) = lat.sin_cos();
    let (sl, cl) = lon.sin_cos();
    // d(dir)/dlat
    Vec3::new(-sp * cl, cp, -sp * sl)
}


impl OrbitCamera {
    /// 以星球半径为单位重新计算世界距离。
    pub fn set_radius(&mut self, radius_m: f32) {
        // 半径没变时不做任何事，避免每帧乘除带来的浮点漂移
        if (radius_m - self.planet_radius).abs() <= 1e-3 {
            return;
        }
        // 保持「几个星球半径」的观感
        let factor = self.distance / self.planet_radius.max(1e-6);
        self.planet_radius = radius_m;
        self.distance = (factor * radius_m).clamp(
            radius_m * MIN_ZOOM,
            radius_m * MAX_ZOOM,
        );
    }

    /// 目标点的球面单位方向。
    pub fn target(&self) -> Vec3 {
        let (sp, cp) = self.lat.sin_cos();
        let (sl, cl) = self.lon.sin_cos();
        Vec3::new(cp * cl, sp, cp * sl)
    }

    /// 相机到目标点的「悬空距离」（米）。贴地时有一个很小的下限，避免除零。
    fn standoff(&self) -> f32 {
        (self.distance - self.planet_radius).max(self.planet_radius * 1e-4)
    }

    /// 目标点处的「北」参考方向：`up_ref` 在切平面里的投影。
    ///
    /// 拖动时 `up_ref` 跟着目标点平行移动，所以到达极点时它仍然是一个
    /// 方向明确的切向量；只有两者几乎平行（数值退化）时才回退到任意切向量。
    fn tangent_up(&self) -> Vec3 {
        let n = self.target();
        let t = self.up_ref - n * n.dot(self.up_ref);
        if t.length_squared() > 1e-8 {
            t.normalize()
        } else {
            fallback_tangent(n)
        }
    }

    /// 视点处的「正北」切向单位向量（正北朝上的那个方向）。
    pub fn north(&self) -> Vec3 {
        self.tangent_up()
    }

    /// 目标点处的「东」单位切向量（与 `north` 正交）。
    pub fn east(&self) -> Vec3 {
        self.target().cross(self.tangent_up()).normalize_or_zero()
    }

    /// 叠加方位角之后的「屏幕上方」参考方向。
    pub fn view_north(&self) -> Vec3 {
        let n = self.target();
        if self.bearing == 0.0 {
            return self.tangent_up();
        }
        (Quat::from_axis_angle(n, self.bearing) * self.tangent_up()).normalize_or_zero()
    }

    /// 相机世界坐标。
    ///
    /// 相机绕**地面目标点**（`target * 半径`）旋转：俯仰把它沿一条以目标点为圆心、
    /// 半径 `distance - 半径` 的圆弧抬起来。方向是**朝屏幕下方**退（与画面里的
    /// 「上」相反），这样抬头时地平线出现在画面上方、北方仍然朝上——和谷歌地球
    /// 一致。若朝 `view_north` 方向抬，`up` 会在大俯仰时与视线几乎反向，
    /// 视图基退化（M5.5 修复）。
    pub fn eye(&self) -> Vec3 {
        let n = self.target();
        let (st, ct) = self.tilt.sin_cos();
        let r = self.planet_radius;
        n * r + (n * ct - self.view_north() * st) * self.standoff()
    }

    /// 视线方向：从相机指向目标点。俯仰 0 = 垂直向下看目标点。
    fn axis_forward(&self) -> Vec3 {
        let n = self.target();
        let (st, ct) = self.tilt.sin_cos();
        -(n * ct - self.view_north() * st)
    }

    /// 屏幕上方（与 `axis_forward` 正交）。
    fn axis_up(&self) -> Vec3 {
        let n = self.target();
        let (st, ct) = self.tilt.sin_cos();
        n * st + self.view_north() * ct
    }

    /// 叠加了正交化之后的 `(forward, up)`。
    ///
    /// 两者在解析上已经正交，这里再投影一次只是防浮点漂移：
    /// 45° 附近 `up` 与 `forward` 一旦反向，`cross` 会退化成零向量，
    /// 整个视图矩阵变成 NaN（整帧空白，M5.5 踩坑 12）。
    fn view_axes(&self) -> (Vec3, Vec3) {
        let f = self.axis_forward().normalize_or_zero();
        let u = (self.axis_up() - f * f.dot(self.axis_up())).normalize_or_zero();
        if u == Vec3::ZERO {
            (f, self.tangent_up())
        } else {
            (f, u)
        }
    }

    /// 视线方向（单位向量），始终指向目标点。
    pub fn forward(&self) -> Vec3 {
        self.view_axes().0
    }

    /// 相机的上方向（屏幕上方在世界里的方向）。
    ///
    /// 俯仰 0 时是正北；越贴近地平线，「上」越接近当地天顶，
    /// 地平线因此始终是水平的（不会跟着俯仰滚转）。
    pub fn up(&self) -> Vec3 {
        self.view_axes().1
    }

    pub fn view(&self) -> Mat4 {
        let eye = self.eye();
        // 必须用 `look_to_mat4(eye, 方向, up)`，不能写 `look_at_mat4(eye, eye + 方向, up)`：
        // 星球尺度下 eye ≈ 6.4e6 m，而方向是 1 m 量级的向量，`eye + 方向` 在
        // f32 里会被舍入回 eye 本身（某些朝向下某个分量正好抵消），
        // `center - eye` 变成零向量 → 整个视图矩阵 NaN → 画面整帧空白。
        // 这正是「有些纬度整个星球不见」的根因（M5.5 修复）。
        view::look_to_mat4(eye, self.forward(), self.up())
    }

    /// 相机离星球表面（球面）的高度（米），界面的「高度」就显示这个值。
    ///
    /// 俯仰 0 时就是 `distance - 半径`；倾斜后相机沿圆弧被抬起，
    /// 同样的 `distance` 对应的高度会更小。`set_altitude_m` 是它的反函数。
    pub fn altitude(&self) -> f32 {
        (self.eye().length() - self.planet_radius).max(0.0)
    }

    /// 投影矩阵。DirectX 约定 = NDC Z ∈ [0, 1]、Y 向上，正是 wgpu 的要求。
    ///
    /// 近裁面按「相机离地表多远」推导：贴地时自动收紧，拉到远景时放宽，
    /// 深度精度就不会在两种视角下互相拖累。
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let r = self.planet_radius.max(1.0);
        let near = (self.altitude() * 0.05).max(r * 1e-4);
        let far = self.distance + r * 2.0;
        directx::perspective(self.fov_y, aspect.max(0.1), near, far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// 相机距离 / 星球半径。
    pub fn zoom_factor(&self) -> f32 {
        self.distance / self.planet_radius.max(1e-6)
    }

    /// 设为「几个星球半径」的距离。
    pub fn set_zoom(&mut self, factor: f32) {
        let f = factor.clamp(MIN_ZOOM, MAX_ZOOM);
        self.distance = f * self.planet_radius.max(1e-6);
    }

    /// 直接设置视点经纬度（度）。
    ///
    /// 纬度超出 ±90° 时会折到另一侧（经度同时加 180°），所以拖过极点后
    /// 面板上的数字仍然有意义；经度会绕回 `(-180, 180]`。
    /// 「北」参考同时重置成地理正北（这是面板上「回正」以外的唯一入口）。
    pub fn set_lonlat_deg(&mut self, lon_deg: f32, lat_deg: f32) {
        let mut lon = lon_deg.to_radians();
        let mut lat = lat_deg.to_radians();
        if lat > std::f32::consts::FRAC_PI_2 {
            lat = std::f32::consts::PI - lat;
            lon += std::f32::consts::PI;
        } else if lat < -std::f32::consts::FRAC_PI_2 {
            lat = -std::f32::consts::PI - lat;
            lon += std::f32::consts::PI;
        }
        self.lon = wrap_pi(lon);
        self.lat = lat.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        self.level_north();
    }

    /// 把「北」参考重置成当前目标点的地理正北。
    ///
    /// 极点处地理正北退化成零向量，这时保留原来的 `up_ref`（它已经是切向量）。
    fn level_north(&mut self) {
        let n = self.target();
        let g = Vec3::Y - n * n.y;
        if g.length_squared() > 1e-8 {
            self.up_ref = g.normalize();
        }
    }

    pub fn set_tilt_deg(&mut self, tilt_deg: f32) {
        self.tilt = tilt_deg.to_radians().clamp(0.0, MAX_TILT);
    }

    /// 直接设置方位角（度，绕视线轴的滚转）。会被绕回 `(-180°, 180°]`。
    pub fn set_bearing_deg(&mut self, bearing_deg: f32) {
        self.bearing = wrap_pi(bearing_deg.to_radians());
    }

    /// 直接设置相机离地高度（米）。
    ///
    /// 相机始终看向目标点，高度与 `distance` 由俯仰联系在一起：
    ///
    /// ```text
    /// |eye| = |n·R + (n·cos t − vn·sin t)·s| ,  s = distance − R
    /// h = |eye| − R  ⇒  s = −R·cos t + √(R²·cos²t + 2Rh + h²)
    /// ```
    ///
    /// 俯仰 0 时 `s = h`（就是原来那个「距离 − 半径」）；
    /// 平视（90°）时同样的高度需要离目标点远得多（地球 30 km 高约 618 km），
    /// 所以「高度」在任何俯仰下都真的是相机离地高度，而不是离目标点的距离。
    pub fn set_altitude_m(&mut self, altitude_m: f32) {
        let r = self.planet_radius.max(1.0);
        let h = altitude_m.max(0.0);
        // f64：R 在 6.4e6 量级，而 h 可能只有几十米，f32 会把 2Rh 的细节吃掉。
        let (r64, h64, c64) = (r as f64, h as f64, self.tilt.cos() as f64);
        let s = -r64 * c64 + (r64 * r64 * c64 * c64 + 2.0 * r64 * h64 + h64 * h64).sqrt();
        self.distance = ((r64 + s) as f32).clamp(r * MIN_ZOOM, r * MAX_ZOOM);
    }

    /// 拖动时「每像素走多少弧度」。
    ///
    /// 谷歌地球的手感是**抓住地面**：光标下的地表点跟着手走。屏幕上 1 像素
    /// 在目标点所在深度对应多少世界距离，就沿球面走多少：
    ///
    /// ```text
    /// 世界 / 像素 = 2 · (distance − R) · tan(fov/2) / 视口高度
    /// 弧度 / 像素 = 世界 / 像素 / R
    /// ```
    ///
    /// 这必须和缩放挂钩：贴着地面（1.005 R）时世界/像素只有远景的 1/40，
    /// 用固定灵敏度的话滚一格滚轮就快 40 倍，画面直接「跳」到另一个大陆。
    /// 上限只是防止拉到 30 R 时一划转半圈。
    pub fn drag_sens(&self) -> f32 {
        let r = self.planet_radius.max(1e-6);
        let h = self.viewport_h.max(1.0);
        let world_per_px = 2.0 * self.standoff() * (self.fov_y * 0.5).tan() / h;
        (world_per_px / r).clamp(1e-6, MAX_DRAG_SENS)
    }

    /// 拖动旋转：`dx, dy` 是像素位移。
    ///
    /// 横向转经度（像拨动地球仪），纵向转纬度。都作用于**视点**，
    /// 所以画面里的地表会跟着鼠标走，方向和谷歌地球一致。
    ///
    /// 先把屏幕位移旋回「东/北」坐标：转方位之后屏幕右方不再是正东，
    /// 不补偿的话斜着拖会往斜方向跑。
    ///
    /// 位移是在**目标点的切平面**里走一步再归一到球面（沿大圆），
    /// 不是简单地给经度除以 `cos(lat)`：后者在 ±85° 放大 11 倍，
    /// 极区横着拖一下经度就飞出去几百度（M5.5 踩坑）。大圆位移没有奇点，
    /// 高纬度处仍然是「同样的像素走同样的地面距离」。
    ///
    /// 越过极点时不做任何夹紧：`lat_lon_of` 会把方向折回 `[-90°, 90°]`
    /// （经度同时转 180°），所以可以一路拖过北极再拖回来。
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        let sens = self.drag_sens();
        let (sb, cb) = self.bearing.sin_cos();
        let east = (dx * cb + dy * sb) * sens;
        let north = (-dx * sb + dy * cb) * sens;
        if east == 0.0 && north == 0.0 {
            return;
        }
        let n = self.target();
        let north_dir = self.tangent_up();
        let moved = n + self.east() * east + north_dir * north;
        let moved = moved.normalize_or_zero();
        if moved == Vec3::ZERO {
            return;
        }
        self.move_focus_to(moved);
    }

    /// 把目标点沿大圆移到 `moved`，并把「北」参考一起平行移动。
    ///
    /// 平行移动是关键：如果每次都从 `(0,1,0)` 重新算北，到达极点时它退化成
    /// 零向量，画面会瞬间翻转或卡死；跟着转过去的 `up_ref` 在极点依然有效。
    fn move_focus_to(&mut self, moved: Vec3) {
        let n = self.target();
        // from_rotation_arc 在 n 与 moved 相反时选任意轴（等于转过半个星球）。
        let q = Quat::from_rotation_arc(n, moved);
        let up = q * self.up_ref;
        let (lon, lat) = lat_lon_of(moved);
        self.lon = wrap_pi(lon);
        self.lat = lat;
        // 去掉法向上的分量，防浮点漂移；几乎退化时换任意切向量。
        let tangent = up - moved * moved.dot(up);
        self.up_ref = if tangent.length_squared() > 1e-8 {
            tangent.normalize()
        } else {
            fallback_tangent(moved)
        };
    }

    /// 拖动俯仰：向下拖贴近地平线，向上拖回到正上方。
    pub fn tilt_by(&mut self, dy: f32) {
        // 俯仰用固定灵敏度：它和「地面跟手」无关，是给镜头找角度用的。
        self.tilt = (self.tilt + dy * 0.005).clamp(0.0, MAX_TILT);
    }

    /// 拖动旋转方位（罗盘）。不限制角度：可以一路滚过头顶倒过来看。
    pub fn bearing_by(&mut self, dx: f32) {
        self.bearing = wrap_pi(self.bearing + dx * 0.005);
    }

    /// 滚轮缩放。`delta` 为正表示放大（拉近）。
    pub fn zoom(&mut self, delta: f32) {
        let factor = (-delta * WHEEL_SENS).exp();
        let d = (self.distance * factor).clamp(
            self.planet_radius * MIN_ZOOM,
            self.planet_radius * MAX_ZOOM,
        );
        self.distance = d;
    }

    /// 朝光标下的地表点缩放：放大时视点向该点靠拢。
    ///
    /// 这是谷歌地球最顺手的细节——滚轮指着哪儿就放大哪儿，
    /// 不用先旋转再缩放。缩小（`delta < 0`）时视点原地不动：
    /// 往后退的时候把视点也往外拽，手感是「被甩开」，反而不稳。
    ///
    /// 拉近的**步长上限**（`MAX_ZOOM_PULL`）不能省：远景时光标可能在
    /// 70° 以外，按比例拉会让一格滚轮把视点甩过 20°，看上去就是「跳」。
    pub fn zoom_toward(&mut self, delta: f32, cursor: Option<Vec3>) {
        let before = self.zoom_factor();
        self.zoom(delta);
        let Some(dir) = cursor else {
            return;
        };
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return;
        }
        let after = self.zoom_factor();
        if before <= 0.0 || after <= 0.0 {
            return;
        }
        let n = self.target();
        let ang = n.dot(dir).clamp(-1.0, 1.0).acos();
        if ang < 1e-5 {
            return;
        }
        // 放大时 after < before，比例为正，视点向光标靠拢。
        let pull = (1.0 - after / before) * 2.0;
        let step = (ang * pull).clamp(-MAX_ZOOM_PULL, MAX_ZOOM_PULL);
        let t = (step / ang).clamp(0.0, 1.0);
        if t <= 0.0 {
            return;
        }
        // 沿大圆朝光标走 t（nlerp 足够：单步最大 8°）。
        let moved = (n * (1.0 - t) + dir * t).normalize_or_zero();
        if moved == Vec3::ZERO {
            return;
        }
        self.move_focus_to(moved);
    }

    /// 回正：俯仰归零、罗盘归正北，经纬度、高度保持不变。
    pub fn reset_north(&mut self) {
        self.tilt = 0.0;
        self.bearing = 0.0;
        self.level_north();
    }

    /// 由归一化设备坐标（x 向右、y 向上，范围 `[-1, 1]`）生成世界空间射线。
    ///
    /// 用**投影矩阵的逆**反算近裁面上的点，而不是自己拼基向量：
    /// 这样射线与光栅化用的是同一套矩阵，任何相机参数变化都不会让光标跑偏。
    pub fn ray_from_ndc(&self, ndc: glam::Vec2, aspect: f32) -> crate::planet::pick::Ray {
        let eye = self.eye();
        let inv = self.view_proj(aspect).inverse();
        // DirectX 约定：NDC 的 z = 0 就是近裁面
        let p = inv * glam::Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
        let near = p.truncate() / p.w;
        crate::planet::pick::Ray::new(eye, near - eye).unwrap_or(crate::planet::pick::Ray {
            origin: eye,
            dir: Vec3::NEG_Z,
        })
    }
}

/// 把弧度绕回 `(-π, π]`。
#[inline]
fn wrap_pi(rad: f32) -> f32 {
    let t = std::f32::consts::TAU;
    let mut x = (rad + std::f32::consts::PI).rem_euclid(t) - std::f32::consts::PI;
    if x <= -std::f32::consts::PI {
        x += t;
    }
    x
}

/// 球面方向 → `(经度, 纬度)`（弧度）。
#[inline]
fn lat_lon_of(dir: Vec3) -> (f32, f32) {
    let d = dir.normalize_or_zero();
    (d.z.atan2(d.x), d.y.clamp(-1.0, 1.0).asin())
}

/// 给定球面方向的任意单位切向量。
///
/// 只在上方向退化时兜底（例如 `up_ref` 恰好与目标点平行，或面板把纬度
/// 直接设到极点后旧的 up_ref 失效）。优先把世界 +Y 投影到切平面，
/// 太短则退而用世界 +X。
fn fallback_tangent(n: Vec3) -> Vec3 {
    let a = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = a - n * n.dot(a);
    if t.length_squared() > 1e-8 {
        t.normalize()
    } else {
        Vec3::Z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(lat: f32, lon: f32) -> OrbitCamera {
        OrbitCamera {
            lat,
            lon,
            // 和 `set_lonlat_deg` 一样：北参考 = 该点的地理正北。
            up_ref: geographic_north(lon, lat),
            ..Default::default()
        }
    }

    /// 屏幕坐标（NDC）投影，用在「正北朝上」这类断言里。
    fn project(c: &OrbitCamera, p: Vec3) -> glam::Vec2 {
        let clip = c.view_proj(1.0) * p.extend(1.0);
        glam::Vec2::new(clip.x / clip.w, clip.y / clip.w)
    }

    #[test]
    fn eye_is_outside_planet() {
        let c = OrbitCamera {
            planet_radius: 6_371_000.0,
            distance: 6_371_000.0 * 3.0,
            ..Default::default()
        };
        assert!(c.eye().length() > c.planet_radius);
    }

    #[test]
    fn zoom_never_enters_planet() {
        let mut c = OrbitCamera {
            planet_radius: 1000.0,
            distance: 2000.0,
            ..Default::default()
        };
        for _ in 0..100 {
            c.zoom(1.0);
        }
        assert!(c.distance >= c.planet_radius);
    }

    #[test]
    fn zoom_never_flees() {
        let mut c = OrbitCamera {
            planet_radius: 1000.0,
            distance: 2000.0,
            ..Default::default()
        };
        for _ in 0..100 {
            c.zoom(-1.0);
        }
        assert!(c.distance <= c.planet_radius * 30.0);
    }

    #[test]
    fn zoom_is_monotonic_and_smooth() {
        let mut c = camera(0.2, 0.4);
        c.planet_radius = 6_371_000.0;
        c.distance = 6_371_000.0 * 30.0;
        let mut prev = c.distance;
        for _ in 0..10 {
            c.zoom(1.0);
            assert!(c.distance < prev, "放大后距离没有变小");
            assert!(c.distance > prev * 0.5, "单格滚轮缩得太猛");
            prev = c.distance;
        }
    }

    /// 纬度不再夹紧：一直向上拖会**穿过北极**，落到另一侧继续走。
    #[test]
    fn dragging_passes_over_the_poles() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.distance = 6371.0 * 3.2;
        c.viewport_h = 900.0;

        // 一路向北：纬度到 90° 后折回、经度翻 180°，不会卡住。
        let mut crossed = false;
        let mut prev_lon = c.lon;
        for _ in 0..400 {
            c.orbit(0.0, 30.0);
            assert!(
                c.lat >= -std::f32::consts::FRAC_PI_2 - 1e-4
                    && c.lat <= std::f32::consts::FRAC_PI_2 + 1e-4,
                "纬度没有折回 ±90°：{}",
                c.lat.to_degrees()
            );
            if (c.lon - prev_lon).abs() > std::f32::consts::FRAC_PI_2 {
                crossed = true;
            }
            prev_lon = c.lon;
            assert!(c.eye().is_finite(), "越过极点后相机坐标坏了");
            assert!(
                c.view_proj(16.0 / 9.0).to_cols_array().iter().all(|v| v.is_finite()),
                "越过极点后投影矩阵坏了"
            );
        }
        assert!(crossed, "连续向北拖动没有越过极点（经度没有翻转）");
    }

    /// 俯仰仍然停在 0…90°，不会钻到地平线以下。
    #[test]
    fn tilt_stops_at_the_horizon() {
        let mut c = camera(0.0, 0.0);
        for _ in 0..1000 {
            c.tilt_by(100.0);
        }
        assert!(c.tilt <= MAX_TILT + 1e-6);
        assert!(c.eye().length() > c.planet_radius, "俯仰拉满后相机钻进了星球");
        for _ in 0..1000 {
            c.tilt_by(-100.0);
        }
        assert!(c.tilt >= 0.0);
    }

    /// 「高度」是真正的离地高度：任何俯仰下设定多少、`altitude()` 就回报多少。
    ///
    /// 俯仰 0 时它等于 `distance − 半径`（老的距离语义）；
    /// 平视时同样的高度要在 600+ km 外，否则视线水平就钻到地下了。
    #[test]
    fn altitude_can_be_set_directly() {
        let mut c = camera(0.2, 0.5);
        c.planet_radius = 6_371_000.0;
        for tilt_deg in [0.0f32, 30.0, 60.0, 90.0] {
            c.set_tilt_deg(tilt_deg);
            for h_m in [40_000.0f32, 100_000.0, 500_000.0, 5_000_000.0] {
                c.set_altitude_m(h_m);
                let got = c.altitude();
                assert!(
                    (got - h_m).abs() < h_m * 1e-3,
                    "俯仰 {tilt_deg}°、设定 {h_m} m，实际 {got} m"
                );
                assert!(c.eye().length() > c.planet_radius, "相机钻进了星球");
            }
        }
        // 俯仰 0 时它就是「距离 − 半径」，和老的距离滑块完全等价。
        c.set_tilt_deg(0.0);
        c.set_altitude_m(50_000.0);
        assert!((c.distance - c.planet_radius - 50_000.0).abs() < 1.0);
        // 平视时同样的高度必须离目标点远得多，否则水平视线会钻进地下。
        c.set_tilt_deg(90.0);
        c.set_altitude_m(100_000.0);
        assert!(
            c.distance - c.planet_radius > 600_000.0,
            "平视 100 km 高时离目标点只有 {} m",
            c.distance - c.planet_radius
        );
    }

    /// 方位可以直接设：绕视线轴滚转，视线仍然指向目标点。
    #[test]
    fn bearing_can_be_set_directly() {
        let mut c = camera(0.4, 1.2);
        c.set_bearing_deg(90.0);
        assert!((c.bearing - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        // 超出 ±180° 会绕回
        c.set_bearing_deg(270.0);
        assert!((c.bearing + std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        // 滚转不改变视线指向（目标点仍在中心）
        let center = project(&c, c.target() * c.planet_radius);
        assert!(center.length() < 1e-3, "滚转后目标点离开了屏幕中央");
    }
    #[test]
    fn dragging_right_moves_the_globe_right() {
        // 视点经度增加 → 地表的投影向屏幕右侧移动。
        let mut c = camera(0.0, 0.0);
        let landmark = c.target();
        let before = project(&c, landmark);
        c.orbit(60.0, 0.0); // 向右拖 60 px
        let after = project(&c, landmark);
        assert!(
            after.x > before.x + 0.02,
            "向右拖动后地表应向右移动：{before:?} -> {after:?}"
        );
        assert!((after.y - before.y).abs() < 0.02, "横向拖动不该带纵向漂移");
    }

    /// 转方位之后「拖到哪走到哪」依然成立：横向拖动只产生横向位移。
    #[test]
    fn dragging_follows_the_screen_axes_when_rotated() {
        for bearing_deg in [0.0f32, 45.0, 90.0, -120.0] {
            let mut c = camera(0.35, 0.8);
            c.bearing = bearing_deg.to_radians();
            let landmark = c.target();
            let before = project(&c, landmark);
            c.orbit(12.0, 0.0);
            let after = project(&c, landmark);
            assert!(
                after.x > before.x + 0.01,
                "方位 {bearing_deg}° 时向右拖，地表没有向右移动：{before:?} -> {after:?}"
            );
            assert!(
                (after.y - before.y).abs() < 0.01,
                "方位 {bearing_deg}° 时横向拖动带出了纵向漂移：{before:?} -> {after:?}"
            );
        }
    }

    /// 高纬度处横向拖动不该变快：同样的像素应当走同样的地面距离。
    #[test]
    fn horizontal_drag_is_slower_near_the_poles_in_longitude() {
        let mut low = camera(0.0, 0.0);
        let mut high = camera(80f32.to_radians(), 0.0);
        low.orbit(30.0, 0.0);
        high.orbit(30.0, 0.0);
        let d_low = low.lon.abs();
        let d_high = high.lon.abs();
        assert!(
            d_high > d_low * 3.0,
            "高纬度的经度应当走得更多（地面距离相同）：{d_low} vs {d_high}"
        );
        // 地面距离（乘以 cos lat）要基本一致。沿大圆走时纬度会略降，
        // 所以用 5% 的相对误差，而不是严格相等。
        let ground_low = d_low * low.lat.cos();
        let ground_high = d_high * high.lat.cos();
        assert!(
            (ground_low - ground_high).abs() < ground_low * 0.05,
            "地面距离不一致：{ground_low} vs {ground_high}"
        );
    }

    /// 拖动灵敏度必须跟着缩放走：贴地时一像素只走几十米，远景才走十几公里。
    ///
    /// 这正是「视角乱跳」的根因：旧版固定 0.005 rad/px，
    /// 贴到 1.005 R 时拖 40 px 就把视点甩过 12°（1300 km）。
    #[test]
    fn drag_sensitivity_follows_the_zoom_level() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.viewport_h = 900.0;
        c.distance = 6371.0 * 3.2;
        let wide = c.drag_sens();
        c.distance = 6371.0 * MIN_ZOOM;
        let close = c.drag_sens();
        assert!(
            close < wide / 20.0,
            "贴地时的拖动灵敏度没有跟着缩小：远景 {wide} 贴地 {close}"
        );

        // 贴地拖 100 px：地面只该走几百米（< 0.5°）
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.viewport_h = 900.0;
        c.distance = 6371.0 * MIN_ZOOM;
        let start = c.target();
        c.orbit(100.0, 0.0);
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(deg < 0.5, "贴地拖 100 px 走了 {deg}°，太远");
    }

    /// 极区横向拖动不能失控：旧版的 `/cos(lat)` 在 84° 把灵敏度放大 9 倍，
    /// 拖 200 px 经度转了 650°（绕了两圈），看上去就是视角在乱转。
    #[test]
    fn dragging_never_spins_at_the_poles() {
        let mut c = camera(84f32.to_radians(), 0.0);
        c.planet_radius = 6371.0;
        c.distance = 6371.0 * 3.2;
        c.viewport_h = 900.0;
        let start = c.target();
        c.orbit(200.0, 0.0);
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(deg < 100.0, "极区拖 200 px 转了 {deg}°，仍然在乱转");
        assert!(c.lat <= 84f32.to_radians() + 1e-4, "极区横向拖动把纬度顶上去了");
    }

    /// 一格滚轮把视点拉向光标的角度要有上限：远景时光标可能在 70° 以外，
    /// 按比例拉会一格甩过 20°，看上去就是「跳」。
    #[test]
    fn one_wheel_notch_pulls_at_most_eight_degrees() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.distance = 6371.0 * 3.2;
        let far = Vec3::new(70f32.to_radians().cos(), 0.0, 70f32.to_radians().sin());
        let start = c.target();
        c.zoom_toward(1.0, Some(far));
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(deg <= MAX_ZOOM_PULL.to_degrees() + 0.01, "一格滚轮跳了 {deg}°");
        assert!(deg > 1.0, "一格滚轮几乎没动，缩放焦点失效了");
    }

    /// 回正后：屏幕上方就是正北。
    #[test]
    fn north_is_up_when_level() {
        for (lat, lon) in [(0.4, 1.1), (-1.2, -2.4), (0.7, -0.3)] {
            let mut c = camera(lat, lon);
            c.tilt = 0.6;
            c.bearing = 0.9;
            c.reset_north();

            let n = c.target();
            let north = c.north();
            let center = project(&c, n * c.planet_radius);
            let uphill = project(
                &c,
                (n * c.planet_radius + north * c.planet_radius * 0.05).normalize()
                    * c.planet_radius,
            );
            assert!(
                uphill.y > center.y + 0.02,
                "纬度 {lat} 处正北没有朝上：{center:?} -> {uphill:?}"
            );
            assert!(
                uphill.x.abs() < 0.01,
                "纬度 {lat} 处正北没有对正屏幕中线：{uphill:?}"
            );
        }
    }

    /// 回正只动俯仰与方位，不改变所在位置和高度。
    #[test]
    fn reset_north_keeps_the_location() {
        let mut c = camera(0.5, -1.0);
        c.tilt = 0.7;
        c.bearing = -0.4;
        c.distance = c.planet_radius * 4.0;
        let n = c.target();
        let d = c.distance;
        c.reset_north();
        assert!((c.target() - n).length() < 1e-6);
        assert_eq!(c.tilt, 0.0);
        assert_eq!(c.bearing, 0.0);
        assert_eq!(c.distance, d);
    }

    #[test]
    fn bearing_rotates_the_horizon() {
        let mut c = camera(0.3, 0.8);
        c.bearing = 0.0;
        let up0 = c.up();
        c.bearing = std::f32::consts::FRAC_PI_2;
        let up1 = c.up();
        assert!(
            (up0.dot(up1) - 0.0).abs() < 1e-3,
            "方位转 90° 后上方向应正好转过 90°：{}",
            up0.dot(up1)
        );
    }

    /// 俯仰 = 绕地面目标点转：目标点始终在画面中央，相机沿圆弧抬起。
    ///
    /// 这一条是「像谷歌地球」的核心：如果只是把视线抬起来，
    /// 低空大俯仰会直接看到太空（M6 第一版就踩了这个坑）。
    #[test]
    fn tilt_orbits_around_the_ground_target() {
        let mut c = camera(-0.6, 1.9);
        c.planet_radius = 6371.0;
        c.distance = 6400.0;
        let target = c.target() * c.planet_radius;
        let standoff = c.distance - c.planet_radius;

        for deg in [0.0f32, 20.0, 45.0, 65.0, MAX_TILT.to_degrees()] {
            c.set_tilt_deg(deg);
            let center = project(&c, target);
            assert!(
                center.length() < 1e-3,
                "俯仰 {deg}° 时目标点不在屏幕中央：{center:?}"
            );
            // 相机到目标点的距离恒等于 distance - 半径
            assert!(
                ((c.eye() - target).length() - standoff).abs() < 1e-3,
                "俯仰 {deg}° 时相机离目标点的距离变了"
            );
            // 视线正好指向目标点
            let to_target = (target - c.eye()).normalize();
            assert!(
                to_target.dot(c.forward()) > 0.9999,
                "俯仰 {deg}° 时视线没有对准目标点"
            );
            // 相机永远在地表外面
            assert!(c.eye().length() > c.planet_radius);
        }

        // 俯仰 0 时相机在目标点正上方，俯仰拉满时几乎贴地平线
        c.set_tilt_deg(0.0);
        assert!(c.forward().dot(c.target()) < -0.999, "俯仰 0 应垂直向下看");
        c.set_tilt_deg(MAX_TILT.to_degrees());
        assert!(c.forward().dot(c.target()) > -0.2, "俯仰后视线应接近水平");
        assert!(c.altitude() > 0.0);
    }

    /// 缩放必须真的把地形放大：这是旧相机（永远看向球心）最缺的手感。
    #[test]
    fn zoom_enlarges_the_ground_patch() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.distance = 6371.0 * 3.2;

        let n = c.target();
        let east = n.cross(c.north()).normalize();
        let (s, cs) = 5f32.to_radians().sin_cos();
        let p1 = (n * cs + east * s) * c.planet_radius;
        let p2 = (n * cs - east * s) * c.planet_radius;
        let spread = |c: &OrbitCamera| {
            let (a, b) = (project(c, p1), project(c, p2));
            (a.x - b.x).abs()
        };

        let wide = spread(&c);
        c.set_zoom(1.2);
        let close = spread(&c);
        assert!(
            close > wide * 3.0,
            "拉近后地面点没有在画面里分开：{wide} -> {close}"
        );
    }

    #[test]
    fn zoom_toward_pulls_the_target_under_the_cursor() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 1000.0;
        c.distance = 3000.0;
        // 光标在视点以东 20°
        let cursor = Vec3::new(20f32.to_radians().cos(), 0.0, 20f32.to_radians().sin());
        let before = c.target().dot(cursor).clamp(-1.0, 1.0).acos();
        for _ in 0..5 {
            c.zoom_toward(1.0, Some(cursor));
        }
        let after = c.target().dot(cursor).clamp(-1.0, 1.0).acos();
        assert!(after < before - 0.1, "视点没有朝光标靠拢：{before} -> {after}");
    }

    /// 缩放不改变俯仰/方位，也不让相机掉进星球。
    #[test]
    fn zoom_toward_keeps_the_camera_outside() {
        let mut c = camera(0.0, 0.0);
        c.planet_radius = 6371.0;
        c.distance = 7000.0;
        for _ in 0..200 {
            c.zoom_toward(1.0, Some(Vec3::X));
        }
        assert!(c.distance >= c.planet_radius);
        assert_eq!(c.tilt, 0.0);
        assert_eq!(c.bearing, 0.0);
    }

    #[test]
    fn lonlat_round_trip() {
        let mut c = camera(0.0, 0.0);
        c.set_lonlat_deg(-120.0, 40.0);
        assert!((c.lon - (-120f32).to_radians()).abs() < 1e-4);
        assert!((c.lat - 40f32.to_radians()).abs() < 1e-4);

        // 经度绕回、纬度折到另一侧：190°,95° 与 10°,85° 是同一个点。
        c.set_lonlat_deg(190.0, 95.0);
        assert!(c.lon >= -std::f32::consts::PI && c.lon <= std::f32::consts::PI);
        assert!(c.lat <= std::f32::consts::FRAC_PI_2 + 1e-6);
        assert!((c.lat - 85f32.to_radians()).abs() < 1e-4);
        assert!((c.lon - 10f32.to_radians()).abs() < 1e-4);

        let mut c = camera(0.0, 0.0);
        c.set_lonlat_deg(190.0, 95.0);
        let mut folded = camera(0.0, 0.0);
        folded.set_lonlat_deg(10.0, 85.0);
        assert!(
            (c.target() - folded.target()).length() < 1e-5,
            "折过极点后的目标点与另一侧不一致"
        );
    }

    #[test]
    fn projection_is_finite() {
        let c = OrbitCamera {
            planet_radius: 6371.0,
            distance: 20000.0,
            ..Default::default()
        };
        let m = c.view_proj(16.0 / 9.0);
        assert!(m.to_cols_array().iter().all(|v| v.is_finite()));
    }

    /// 任何纬度、星球尺度的真实单位下，视图矩阵都必须有限、目标点都在画面中央。
    ///
    /// 曾经的写法是 `look_at(eye, eye + forward, up)`：f32 在 `eye ≈ 6.4e6 m`
    /// 处步长是 1 m，某些朝向下 `eye + forward` 被舍入回 `eye` 本身，
    /// `center - eye` 变成零向量 → 整帧空白（纬度 60° 时整个星球消失）。
    #[test]
    fn view_matrix_is_finite_across_latitudes() {
        for deg in [0.0f32, 30.0, 55.0, 60.0, 84.0, 89.9, -60.0, -89.9] {
            for tilt_deg in [0.0f32, 45.0, 90.0] {
                let mut c = camera(deg.to_radians(), 0.0);
                c.planet_radius = 6_371_000.0;
                c.distance = c.planet_radius * 3.2;
                c.viewport_h = 900.0;
                c.set_tilt_deg(tilt_deg);
                let m = c.view_proj(16.0 / 9.0);
                assert!(
                    m.to_cols_array().iter().all(|v| v.is_finite()),
                    "纬度 {deg}°、俯仰 {tilt_deg}° 时视图矩阵出现 NaN：view={:?} proj={:?}",
                    c.view().to_cols_array(),
                    c.proj(16.0 / 9.0).to_cols_array()
                );
                // 视线基必须正交：俯仰在 45° 附近曾出现 up ≈ −forward，
                // cross 退化成零向量，整个视图矩阵变 NaN。
                assert!(
                    c.up().dot(c.forward()).abs() < 1e-4,
                    "纬度 {deg}°、俯仰 {tilt_deg}° 时 up 与 forward 不正交：{}",
                    c.up().dot(c.forward())
                );
                assert!((c.up().length() - 1.0).abs() < 1e-4);
                assert!((c.forward().length() - 1.0).abs() < 1e-4);
                let center = project(&c, c.target() * c.planet_radius);
                assert!(
                    center.length() < 1e-3,
                    "纬度 {deg}°、俯仰 {tilt_deg}° 时目标点不在屏幕中央：{center:?}"
                );
            }
        }
    }

    /// 相机贴着地表时，近裁面必须仍然在星球外面，否则地表会被切掉。
    #[test]
    fn near_plane_stays_outside_when_close() {
        let r = 6_371_000.0;
        let c = OrbitCamera {
            planet_radius: r,
            distance: r * MIN_ZOOM,
            ..Default::default()
        };
        let near = (c.distance - r) * 0.05;
        assert!(near < c.distance - r);
        let m = c.view_proj(1.0);
        assert!(m.to_cols_array().iter().all(|v| v.is_finite()));
    }

    /// 从每个面正前方观察，检查三角形在 NDC 里的绕序是否一致。
    /// wgpu 开启背面剔除后，绕序不一致的面会整块消失（M1 踩过）。
    #[test]
    fn all_faces_wind_the_same_way() {
        use crate::planet::cube::{dir_from_face_st, Face};

        let n = 4u32;
        let mut signs = Vec::new();

        for face in Face::ALL {
            // 相机放在该面正前方
            let normal = face.normal();
            let up = if normal.y.abs() > 0.9 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            let eye = normal * 3.0;
            let view = view::look_at_mat4(eye, Vec3::ZERO, up);
            let proj = directx::perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
            let vp = proj * view;

            // 网格四边形的第一个三角形：(-1,-1), (-1+2/n,-1), (-1,-1+2/n)
            let d = 2.0 / n as f32;
            let s0 = -1.0;
            let t0 = -1.0;
            let p0 = dir_from_face_st(face, s0, t0);
            let p1 = dir_from_face_st(face, s0 + d, t0);
            let p2 = dir_from_face_st(face, s0, t0 + d);

            let project = |p: Vec3| {
                let clip = vp * p.extend(1.0);
                glam::Vec2::new(clip.x / clip.w, clip.y / clip.w)
            };
            let a = project(p0);
            let b = project(p1);
            let c = project(p2);
            let cross = (b - a).perp_dot(c - a);
            assert!(cross.abs() > 1e-6, "{face:?} 投影后退化");
            signs.push((face, cross.signum()));
        }

        let first = signs[0].1;
        for (face, s) in &signs {
            assert_eq!(
                *s, first,
                "{face:?} 的绕序与 {:?} 相反，会被背面剔除",
                signs[0].0
            );
        }
    }

    /// 用真实渲染相机检查朝向相机的面：它们在 NDC 里的绕序必须一致。
    ///
    /// `front_face` 的取值由 `front_face_matches_renderer` 的断言锁定，
    /// 这里只保证「朝向相机的面绕序统一」。
    #[test]
    fn visible_faces_wind_the_same_way() {
        use crate::planet::cube::{dir_from_face_st, Face};

        let cam = OrbitCamera::default();
        let vp = cam.view_proj(16.0 / 9.0);
        let eye = cam.eye();

        let project = |p: Vec3| {
            let clip = vp * p.extend(1.0);
            glam::Vec2::new(clip.x / clip.w, clip.y / clip.w)
        };

        let mut visible = 0;
        let mut signs = Vec::new();
        for face in Face::ALL {
            let center = face.normal();
            if center.dot((eye - center).normalize()) <= 0.0 {
                continue; // 背向相机，会被星球自身遮挡
            }
            visible += 1;
            let (s0, t0, d) = (-0.5, -0.5, 0.2);
            let a = project(dir_from_face_st(face, s0, t0) * cam.planet_radius);
            let b = project(dir_from_face_st(face, s0 + d, t0) * cam.planet_radius);
            let c = project(dir_from_face_st(face, s0, t0 + d) * cam.planet_radius);
            let cross = (b - a).perp_dot(c - a);
            assert!(cross.abs() > 1e-6, "{face:?} 投影后退化");
            signs.push((face, cross.signum()));
        }

        assert!(visible >= 1, "相机没看到任何面？");
        let first = signs[0].1;
        for (face, s) in &signs {
            assert_eq!(*s, first, "{face:?} 与 {:?} 绕序相反", signs[0].0);
        }
    }
}
