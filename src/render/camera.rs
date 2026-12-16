//! 自由相机：位置由「高度 + 距离」决定，朝向由「俯仰 + 滚转」决定。
//!
//! # 模型
//!
//! - `lon` / `lat`：目标点（视线基准）的经纬度。不夹紧，可以一路拖过南北极；
//! - `height`：相机离球面（地表）的高度，单位米。这是**海拔**，不是到目标的距离；
//! - `distance`：相机到目标点的距离，单位米。和高度一起决定相机的横向偏移：
//!
//!   ```text
//!   cos t = ((R + h)² − R² − d²) / (2 · R · d)
//!   eye   = n·R + (n·cos t − vn·sin t) · d
//!   ```
//!
//!   `d = h` 时相机在目标点正上方（俯视）；`d` 越大相机越靠侧面、越接近平视。
//!   两者都能在面板上直接填，改一个不会悄悄改掉另一个（只有越界时才会夹）。
//! - `pitch`：相机**自身**绕右轴的俯仰。0 = 正对目标点，正值 = 抬头；
//! - `bearing`：相机**自身**绕视线轴的滚转。0 = 正北朝上，不限制角度。
//!
//! 中键拖动只改 `pitch` / `bearing`：相机原地转，位置一动不动，目标点因此会
//! 上下移出画面中心（这正是「旋转相机本身」）。右键拖动才是绕目标点转球体，
//! 相机跟着目标点一起走。滚轮同时缩 `height` 和 `distance`，所以是朝地面俯冲。
//!
//! 关于「北」：`up_ref` 是一个跟着目标点**平行移动**的切向量。
//! 拖过极点时它跟着大圆一起转，所以极点处不会像 `(0,1,0)` 投影那样退化成零向量，
//! 纬度因此不需要再夹在 ±85°。界面直接设经纬度时它会被重置成地理正北。

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Quat, Vec3};

/// 相机的最低离地高度 = 0.5% 个星球半径（地球约 32 km）。
const MIN_ZOOM: f32 = 1.005;
/// 相机离球心的最高距离 = 30 个星球半径。
const MAX_ZOOM: f32 = 30.0;
/// 镜头自身的俯仰上限：±90°，也就是从「正对目标点」起可以抬头/低头各 90°。
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;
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
/// 镜头俯仰 / 滚转的拖动灵敏度：0.005 rad ≈ 0.29°/px。
const LOOK_SENS: f32 = 0.005;

/// 自由相机：位置 = 目标点 + 高度 + 距离，朝向 = 俯仰 + 滚转。
///
/// 位置和朝向是分开的：中键只转镜头（`pitch` / `bearing`），相机坐标不变；
/// 高度和距离是两个独立的数，面板上分别可填。
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    /// 目标点的经度（弧度）。0 在 +X，+90° 在 +Z。
    pub lon: f32,
    /// 目标点的纬度（弧度），范围 `[-π/2, π/2]`。越过极点时会折到另一侧
    /// （经度同时转 180°），所以可以一路拖过北极再拖回来，不会卡住。
    pub lat: f32,
    /// 镜头自身的滚转：绕视线轴的旋转（0 = 正北朝上）。不限制，可以歪头。
    pub bearing: f32,
    /// 镜头自身的俯仰：0 = 正对目标点，正 = 抬头，负 = 低头。上限 ±90°。
    pub pitch: f32,
    /// 相机离球面的高度（米）。**海拔**，不是到目标点的距离。
    pub height: f32,
    /// 相机到目标点的距离（米）。必须 ≥ `height`，否则几何上不存在。
    pub distance: f32,
    /// 垂直视场角（弧度）。
    pub fov_y: f32,
    /// 星球半径，用于限制高度范围与近裁面。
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
            pitch: 0.0,
            // 离地 2.2 R、离目标点 2.2 R ⇒ 相机在 3.2 R 处垂直俯视。
            height: 2.2,
            distance: 2.2,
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
    /// 以星球半径为单位重新计算世界距离（高度和距离一起按比例缩放）。
    pub fn set_radius(&mut self, radius_m: f32) {
        // 半径没变时不做任何事，避免每帧乘除带来的浮点漂移
        if (radius_m - self.planet_radius).abs() <= 1e-3 {
            return;
        }
        let hr = self.height / self.planet_radius.max(1e-6);
        let dr = self.distance / self.planet_radius.max(1e-6);
        self.planet_radius = radius_m;
        self.height = hr * radius_m;
        self.distance = dr * radius_m;
        self.clamp_position();
    }

    /// 目标点的球面单位方向。
    pub fn target(&self) -> Vec3 {
        let (sp, cp) = self.lat.sin_cos();
        let (sl, cl) = self.lon.sin_cos();
        Vec3::new(cp * cl, sp, cp * sl)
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

    /// 目标点处的「正北」切向单位向量。
    pub fn north(&self) -> Vec3 {
        self.tangent_up()
    }

    /// 目标点处的「东」单位切向量（与 `north` 正交）。
    pub fn east(&self) -> Vec3 {
        self.target().cross(self.tangent_up()).normalize_or_zero()
    }

    /// 把高度 / 距离夹回几何上成立的区间：
    ///
    /// - 高度 `[0.5% R, 29 R]`（避免贴到地表或跑到 30 R 外）；
    /// - 距离 `[height, 2R + height]`（近于高度时相机在目标点正上方，
    ///   远于「星球直径 + 高度」时到了星球另一侧，三角形解不出来）。
    fn clamp_position(&mut self) {
        let r = self.planet_radius.max(1.0);
        self.height = self
            .height
            .clamp(r * (MIN_ZOOM - 1.0), r * (MAX_ZOOM - 1.0));
        let max_d = r * 2.0 + self.height;
        self.distance = self.distance.clamp(self.height, max_d);
    }

    /// 相机相对目标点竖直方向的夹角 `t` 的正余弦（由高度和距离反解）。
    ///
    /// `cos t = ((R + h)² − R² − d²) / (2 R d)`。用 f64 算：R 在 6.4e6 量级，
    /// 而 h 可能只有几十米，f32 会把 `2Rh` 的细节吃掉。
    fn position_sin_cos(&self) -> (f32, f32) {
        let r = self.planet_radius.max(1.0) as f64;
        let h = self.height.max(0.0) as f64;
        let d = self.distance.max(1e-3) as f64;
        let c = (((r + h) * (r + h) - r * r - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0);
        let s = (1.0 - c * c).max(0.0).sqrt();
        (s as f32, c as f32)
    }

    /// 相机相对目标点竖直方向的夹角 `t`（弧度），0 = 正上方。
    pub fn position_tilt(&self) -> f32 {
        let (s, c) = self.position_sin_cos();
        s.atan2(c)
    }

    /// 相机世界坐标。
    ///
    /// 相机在目标点上方、离地 `height`、离目标点 `distance` 的那个点上：
    /// 由这两个数反解出横向偏移角 `t`，再沿「南」方向退出去。
    /// 俯仰（`pitch`）**不**参与位置计算——它是镜头自己的旋转。
    pub fn eye(&self) -> Vec3 {
        let n = self.target();
        let (st, ct) = self.position_sin_cos();
        let r = self.planet_radius;
        n * r + (n * ct - self.tangent_up() * st) * self.distance
    }

    /// 没有叠加镜头俯仰/滚转时的「正对目标点」基。
    ///
    /// 返回 `(forward, up)`：`tilt = 0` 时是 `(−n, 正北)`，
    /// 平视时是 `(正北, 天顶)`，和谷歌地球一致。
    fn base_axes(&self) -> (Vec3, Vec3) {
        let n = self.target();
        let (st, ct) = self.position_sin_cos();
        let vn = self.tangent_up();
        (-(n * ct - vn * st), n * st + vn * ct)
    }

    /// 叠加了镜头俯仰与滚转之后的 `(forward, up)`。
    ///
    /// 两步都是**绕相机自己的轴**转，`eye()` 不受影响：
    /// 先绕右轴俯仰（正 = 抬头），再绕视线轴滚转。
    fn view_axes(&self) -> (Vec3, Vec3) {
        let (mut f, mut u) = self.base_axes();
        if self.pitch != 0.0 {
            let right = f.cross(u).normalize_or_zero();
            if right != Vec3::ZERO {
                let q = Quat::from_axis_angle(right, self.pitch);
                f = q * f;
                u = q * u;
            }
        }
        if self.bearing != 0.0 {
            // 负号：和旧的「方位=绕目标点法向旋转」保持同一个视觉方向
            // （右键拖动补偿公式 `dragging_follows_the_screen_axes_when_rolled`
            // 依赖这个约定）。
            u = Quat::from_axis_angle(f, -self.bearing) * u;
        }
        let f = f.normalize_or_zero();
        // 再投影一次只是防浮点漂移：45° 附近 `up` 与 `forward` 一旦反向，
        // `cross` 会退化成零向量，整个视图矩阵变成 NaN（整帧空白，M5.5 踩坑 12）。
        let u = (u - f * f.dot(u)).normalize_or_zero();
        if u == Vec3::ZERO {
            (f, self.tangent_up())
        } else {
            (f, u)
        }
    }

    /// 视线方向（单位向量）。`pitch = 0` 时正好指向目标点。
    pub fn forward(&self) -> Vec3 {
        self.view_axes().0
    }

    /// 相机的上方向（屏幕上方在世界里的方向）。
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
    /// 按位置反算而不是直接返回 `self.height`：这样单测能真正验证
    /// 「填多少高度，相机就在多少高度」，而不是只验证字段没被改。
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
        // 远裁面要够到星球背面：相机到最远地表的距离最多 `|eye| + R`。
        let far = self.distance + r * 2.0;
        directx::perspective(self.fov_y, aspect.max(0.1), near, far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// 相机离球心的距离 / 星球半径（1.005…30）。
    pub fn zoom_factor(&self) -> f32 {
        (self.planet_radius + self.height) / self.planet_radius.max(1e-6)
    }

    /// 设为「几个星球半径」的相机离球心距离。
    ///
    /// 保持当前的「距离 / 高度」比例，所以斜视时拉近不会突然变成俯视。
    pub fn set_zoom(&mut self, factor: f32) {
        let f = factor.clamp(MIN_ZOOM, MAX_ZOOM);
        let r = self.planet_radius.max(1e-6);
        let ratio = if self.height > 1e-3 {
            self.distance / self.height
        } else {
            1.0
        };
        self.height = (f - 1.0) * r;
        self.distance = self.height * ratio;
        self.clamp_position();
    }

    /// 直接设置目标点经纬度（度）。
    ///
    /// 纬度超出 ±90° 时会折到另一侧（经度同时加 180°），所以拖过极点后
    /// 面板上的数字仍然有意义；经度会绕回 `(-180, 180]`。
    /// 「北」参考同时重置成地理正北。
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

    /// 直接设置镜头自身的俯仰（度）。正值抬头、负值低头，夹在 ±90°。
    pub fn set_pitch_deg(&mut self, pitch_deg: f32) {
        self.pitch = pitch_deg.to_radians().clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// 直接设置滚转角（度，绕视线轴）。会被绕回 `(-180°, 180°]`。
    pub fn set_bearing_deg(&mut self, bearing_deg: f32) {
        self.bearing = wrap_pi(bearing_deg.to_radians());
    }

    /// 直接设置相机离地高度（米）。
    ///
    /// 距离保持不变；只有高度超过距离时，距离才被顶到高度
    /// （相机必须位于目标点正上方才可能离地更高）。
    pub fn set_height_m(&mut self, altitude_m: f32) {
        self.height = altitude_m.max(0.0);
        self.clamp_position();
    }

    /// 直接设置相机到目标点的距离（米）。
    ///
    /// 高度不变；距离被夹到 `[height, 2R + height]`。设得比高度还近时
    /// 相机会停在目标点正上方（`t = 0`），不会钻进地下。
    pub fn set_distance_m(&mut self, distance_m: f32) {
        self.distance = distance_m.max(0.0);
        self.clamp_position();
    }

    /// 拖动时「每像素走多少弧度」。
    ///
    /// 谷歌地球的手感是**抓住地面**：光标下的地表点跟着手走。屏幕上 1 像素
    /// 在目标点所在深度对应多少世界距离，就沿球面走多少：
    ///
    /// ```text
    /// 世界 / 像素 = 2 · distance · tan(fov/2) / 视口高度
    /// 弧度 / 像素 = 世界 / 像素 / R
    /// ```
    ///
    /// 这必须和缩放挂钩：贴着地面时世界/像素只有远景的百分之一，
    /// 用固定灵敏度的话滚一格滚轮就快几十倍，画面直接「跳」到另一个大陆。
    /// 上限只是防止拉到 30 R 时一划转半圈。
    pub fn drag_sens(&self) -> f32 {
        let r = self.planet_radius.max(1e-6);
        let h = self.viewport_h.max(1.0);
        let world_per_px = 2.0 * self.distance * (self.fov_y * 0.5).tan() / h;
        (world_per_px / r).clamp(1e-6, MAX_DRAG_SENS)
    }

    /// 右键拖动：绕目标点转球体。`dx, dy` 是像素位移。
    ///
    /// 横向转经度（像拨动地球仪），纵向转纬度。都作用于**视点**，
    /// 所以画面里的地表会跟着鼠标走，方向和谷歌地球一致。
    ///
    /// 先把屏幕位移旋回「东/北」坐标：滚转之后屏幕右方不再是正东，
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

    /// 中键上下拖动：镜头自身俯仰。**不移动相机**。
    ///
    /// 正 `dy`（往下拖）抬头，负 `dy` 低头；夹在 ±90°。
    pub fn pitch_by(&mut self, dy: f32) {
        self.pitch = (self.pitch + dy * LOOK_SENS).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// 中键左右拖动：镜头绕视线轴滚转。**不移动相机**，目标点保持居中。
    pub fn bearing_by(&mut self, dx: f32) {
        self.bearing = wrap_pi(self.bearing + dx * LOOK_SENS);
    }

    /// 滚轮缩放。`delta` 为正表示放大（拉近）。
    ///
    /// 高度和距离按同一比例缩放，所以镜头是沿视线朝地面俯冲 / 往后退，
    /// 斜视角度基本不变。
    pub fn zoom(&mut self, delta: f32) {
        let factor = (-delta * WHEEL_SENS).exp();
        self.height *= factor;
        self.distance *= factor;
        self.clamp_position();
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

    /// 回正：镜头俯仰、滚转归零（正对目标点、正北朝上），位置与高度不变。
    pub fn reset_north(&mut self) {
        self.pitch = 0.0;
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

    /// 真实地球尺度、默认视角（相机在 3.2 R、垂直俯视）。
    fn earth() -> OrbitCamera {
        let mut c = camera(0.2, 0.5);
        c.planet_radius = 6_371_000.0;
        c.height = c.planet_radius * 2.2;
        c.distance = c.height;
        c.viewport_h = 900.0;
        c
    }

    /// 屏幕坐标（NDC）投影，用在「目标点在中央」这类断言里。
    fn project(c: &OrbitCamera, p: Vec3) -> glam::Vec2 {
        let clip = c.view_proj(1.0) * p.extend(1.0);
        glam::Vec2::new(clip.x / clip.w, clip.y / clip.w)
    }

    #[test]
    fn eye_is_outside_planet() {
        let c = earth();
        assert!(c.eye().length() > c.planet_radius);
        assert!(
            (c.altitude() - c.height).abs() < c.height * 1e-3,
            "height={} altitude={}",
            c.height,
            c.altitude()
        );
    }

    #[test]
    fn zoom_never_enters_planet() {
        let mut c = earth();
        for _ in 0..100 {
            c.zoom(1.0);
        }
        assert!(c.height >= c.planet_radius * (MIN_ZOOM - 1.0) - 1.0);
        assert!(c.eye().length() > c.planet_radius);
        assert!(c.distance >= c.height - 1.0);
    }

    #[test]
    fn zoom_never_flees() {
        let mut c = earth();
        for _ in 0..100 {
            c.zoom(-1.0);
        }
        assert!(c.height <= c.planet_radius * (MAX_ZOOM - 1.0) + 1.0);
        assert!(c.distance <= c.planet_radius * (2.0 + MAX_ZOOM) + 1.0);
    }

    #[test]
    fn zoom_is_monotonic_and_smooth() {
        let mut c = earth();
        c.height = c.planet_radius * (MAX_ZOOM - 1.0);
        c.distance = c.height;
        let mut prev = c.zoom_factor();
        for _ in 0..10 {
            c.zoom(1.0);
            let now = c.zoom_factor();
            assert!(now < prev, "放大后相机离球心没有变近");
            assert!(now > prev * 0.5, "单格滚轮缩得太猛");
            prev = now;
        }
    }

    /// 纬度不再夹紧：一直向上拖会**穿过北极**，落到另一侧继续走。
    #[test]
    fn dragging_passes_over_the_poles() {
        let mut c = earth();
        c.lat = 0.0;
        c.lon = 0.0;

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
                c.view_proj(16.0 / 9.0)
                    .to_cols_array()
                    .iter()
                    .all(|v| v.is_finite()),
                "越过极点后投影矩阵坏了"
            );
        }
        assert!(crossed, "连续向北拖动没有越过极点（经度没有翻转）");
    }

    /// 镜头俯仰夹在 ±90°，相机本身不动、也不会钻进星球。
    #[test]
    fn pitch_stops_at_vertical() {
        let mut c = earth();
        let eye = c.eye();
        for _ in 0..1000 {
            c.pitch_by(100.0);
        }
        assert!(c.pitch <= MAX_PITCH + 1e-6);
        assert!((c.eye() - eye).length() < 1e-2, "俯仰把相机挪走了");
        for _ in 0..1000 {
            c.pitch_by(-100.0);
        }
        assert!(c.pitch >= -MAX_PITCH - 1e-6);
        assert!(
            c.eye().length() > c.planet_radius,
            "俯仰拉满后相机钻进了星球"
        );
    }

    /// 「高度」是真正的离地高度：设多少、`altitude()` 就回报多少。
    #[test]
    fn height_can_be_set_directly() {
        let mut c = earth();
        c.distance = 800_000.0;
        for h_m in [40_000.0f32, 100_000.0, 500_000.0, 5_000_000.0] {
            c.set_height_m(h_m);
            let got = c.altitude();
            assert!((got - h_m).abs() < h_m * 1e-3, "设定 {h_m} m，实际 {got} m");
            assert!(c.eye().length() > c.planet_radius, "相机钻进了星球");
        }
        // 距离比高度远得多时，两者确实不是一个东西。
        c.set_height_m(100_000.0);
        c.set_distance_m(800_000.0);
        assert!((c.altitude() - 100_000.0).abs() < 100.0);
        assert!((c.distance - 800_000.0).abs() < 1.0);
        assert!((c.altitude() - c.distance).abs() > 500_000.0);
    }

    /// 高度和距离是两个独立的数：各自设、按几何关系组合，越界才夹。
    #[test]
    fn height_and_distance_are_two_options() {
        let mut c = earth();
        let target = c.target() * c.planet_radius;

        c.set_height_m(100_000.0);
        c.set_distance_m(800_000.0);
        assert!((c.altitude() - 100_000.0).abs() < 100.0);
        assert!((c.distance - 800_000.0).abs() < 1.0);
        // 相机到目标点的距离就是面板上的「距离」。
        assert!(
            ((c.eye() - target).length() - 800_000.0).abs() < 10.0,
            "相机到目标点的距离不是 {}：{}",
            800_000.0,
            (c.eye() - target).length()
        );

        // 距离不能小于高度：夹到正上方（t = 0），相机仍在地表外。
        c.set_distance_m(1_000.0);
        assert!((c.distance - c.height).abs() < 1.0);
        assert!(c.position_tilt() < 1e-4, "距离 < 高度时没有落到正上方");
        assert!(c.eye().length() > c.planet_radius);

        // 抬高高度时，距离被顶到高度；不会出现「高度 > 距离」的非法状态。
        c.set_distance_m(500_000.0);
        c.set_height_m(900_000.0);
        assert!(c.distance >= c.height - 1.0);
        assert!(c.eye().length() > c.planet_radius);
    }

    /// 方位可以直接设：绕视线轴滚转，视线仍然指向目标点。
    #[test]
    fn bearing_can_be_set_directly() {
        let mut c = earth();
        c.set_bearing_deg(90.0);
        assert!((c.bearing - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        // 超出 ±180° 会绕回
        c.set_bearing_deg(270.0);
        assert!((c.bearing + std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        // 滚转不改变视线指向（目标点仍在中心），也不移动相机。
        let eye = c.eye();
        let center = project(&c, c.target() * c.planet_radius);
        assert!(center.length() < 1e-3, "滚转后目标点离开了屏幕中央");
        assert!(eye.is_finite());
    }

    /// 中键拖动是**原地转镜头**：相机坐标不变，俯仰让目标点上下移动，
    /// 滚转只让画面绕中心倾斜。
    #[test]
    fn middle_drag_rotates_the_camera_in_place() {
        // 左右拖 = 绕视线轴滚转：相机不动，目标点仍在画面中央。
        let mut c = earth();
        let target = c.target() * c.planet_radius;
        let eye = c.eye();
        c.bearing_by(80.0);
        assert!((c.eye() - eye).length() < 1e-2, "中键滚转移动了相机");
        assert!(
            project(&c, target).length() < 1e-3,
            "滚转让居中的目标点跑掉了"
        );

        // 往下拖 200 px = +1 rad ≈ 57°：抬头，目标点移到画面下方。
        let mut c = earth();
        let eye = c.eye();
        let target = c.target() * c.planet_radius;
        let center = project(&c, target);
        let forward_before = c.forward();
        c.pitch_by(200.0);
        assert!(
            (c.eye() - eye).length() < 1e-2,
            "中键俯仰移动了相机：{:?} -> {:?}",
            eye,
            c.eye()
        );
        assert!(
            c.forward().dot(forward_before) < 0.999,
            "俯仰没有改变镜头朝向"
        );
        let after = project(&c, target);
        assert!(
            after.y < center.y - 0.1,
            "抬头后目标点没有向下移出中心：{center:?} -> {after:?}"
        );
        assert!(
            after.x.abs() < 0.05,
            "俯仰不该带出横向位移：{center:?} -> {after:?}"
        );
    }

    /// 右键拖动：视点经度增加 → 地表的投影向屏幕右侧移动。
    #[test]
    fn dragging_right_moves_the_globe_right() {
        let mut c = earth();
        let landmark = c.target() * c.planet_radius;
        let before = project(&c, landmark);
        c.orbit(60.0, 0.0); // 向右拖 60 px
        let after = project(&c, landmark);
        assert!(
            after.x > before.x + 0.02,
            "向右拖动后地表应向右移动：{before:?} -> {after:?}"
        );
        assert!((after.y - before.y).abs() < 0.02, "横向拖动不该带纵向漂移");
    }

    /// 滚转之后「拖到哪走到哪」依然成立：横向拖动只产生横向位移。
    #[test]
    fn dragging_follows_the_screen_axes_when_rolled() {
        for bearing_deg in [0.0f32, 45.0, 90.0, -120.0] {
            let mut c = earth();
            c.bearing = bearing_deg.to_radians();
            let landmark = c.target() * c.planet_radius;
            let before = project(&c, landmark);
            c.orbit(12.0, 0.0);
            let after = project(&c, landmark);
            assert!(
                after.x > before.x + 0.01,
                "滚转 {bearing_deg}° 时向右拖，地表没有向右移动：{before:?} -> {after:?}"
            );
            assert!(
                (after.y - before.y).abs() < 0.01,
                "滚转 {bearing_deg}° 时横向拖动带出了纵向漂移：{before:?} -> {after:?}"
            );
        }
    }

    /// 高纬度处横向拖动不该变快：同样的像素应当走同样的地面距离。
    #[test]
    fn horizontal_drag_is_slower_near_the_poles_in_longitude() {
        let mut low = earth();
        low.lat = 0.0;
        low.lon = 0.0;
        let mut high = earth();
        high.set_lonlat_deg(0.0, 80.0);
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
    #[test]
    fn drag_sensitivity_follows_the_zoom_level() {
        let mut c = earth();
        let wide = c.drag_sens();
        c.set_zoom(MIN_ZOOM);
        let close = c.drag_sens();
        assert!(
            close < wide / 20.0,
            "贴地时的拖动灵敏度没有跟着缩小：远景 {wide} 贴地 {close}"
        );

        // 贴地拖 100 px：地面只该走几百米（< 0.5°）
        let mut c = earth();
        c.set_zoom(MIN_ZOOM);
        let start = c.target();
        c.orbit(100.0, 0.0);
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(deg < 0.5, "贴地拖 100 px 走了 {deg}°，太远");
    }

    /// 极区横向拖动不能失控：旧版的 `/cos(lat)` 在 84° 把灵敏度放大 9 倍，
    /// 拖 200 px 经度转了 650°（绕了两圈），看上去就是视角在乱转。
    #[test]
    fn dragging_never_spins_at_the_poles() {
        let mut c = earth();
        c.set_lonlat_deg(0.0, 84.0);
        let start = c.target();
        c.orbit(200.0, 0.0);
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(deg < 100.0, "极区拖 200 px 转了 {deg}°，仍然在乱转");
        assert!(
            c.lat <= 84f32.to_radians() + 1e-4,
            "极区横向拖动把纬度顶上去了"
        );
    }

    /// 一格滚轮把视点拉向光标的角度要有上限：远景时光标可能在 70° 以外，
    /// 按比例拉会一格甩过 20°，看上去就是「跳」。
    #[test]
    fn one_wheel_notch_pulls_at_most_eight_degrees() {
        let mut c = earth();
        let far = Vec3::new(70f32.to_radians().cos(), 0.0, 70f32.to_radians().sin());
        let start = c.target();
        c.zoom_toward(1.0, Some(far));
        let deg = start.dot(c.target()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            deg <= MAX_ZOOM_PULL.to_degrees() + 0.01,
            "一格滚轮跳了 {deg}°"
        );
        assert!(deg > 1.0, "一格滚轮几乎没动，缩放焦点失效了");
    }

    /// 回正后：屏幕上方就是正北。
    #[test]
    fn north_is_up_when_level() {
        for (lat, lon) in [(0.4, 1.1), (-1.2, -2.4), (0.7, -0.3)] {
            let mut c = earth();
            c.lat = lat;
            c.lon = lon;
            c.up_ref = geographic_north(lon, lat);
            c.pitch = 0.6;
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

    /// 回正只动俯仰与滚转，不改变位置、高度和距离。
    #[test]
    fn reset_north_keeps_the_location() {
        let mut c = earth();
        c.pitch = 0.7;
        c.bearing = -0.4;
        c.set_distance_m(c.planet_radius * 3.0);
        let n = c.target();
        let (h, d) = (c.height, c.distance);
        c.reset_north();
        assert!((c.target() - n).length() < 1e-6);
        assert_eq!(c.pitch, 0.0);
        assert_eq!(c.bearing, 0.0);
        assert_eq!(c.height, h);
        assert_eq!(c.distance, d);
    }

    #[test]
    fn bearing_rotates_the_horizon() {
        let mut c = earth();
        c.bearing = 0.0;
        let up0 = c.up();
        c.bearing = std::f32::consts::FRAC_PI_2;
        let up1 = c.up();
        assert!(
            (up0.dot(up1) - 0.0).abs() < 1e-3,
            "滚转 90° 后上方向应正好转过 90°：{}",
            up0.dot(up1)
        );
    }

    /// 只看目标点（pitch = 0）时，任何「高度 + 距离」组合都把目标点留在屏幕中央，
    /// 而且相机真的在设定的高度和距离上。
    #[test]
    fn target_stays_centred_when_looking_at_it() {
        let mut c = earth();
        for (h_km, d_km) in [
            (100.0f32, 100.0),
            (100.0, 600.0),
            (3_580.0, 8_000.0),
            (14_016.0, 14_016.0),
        ] {
            c.set_height_m(h_km * 1000.0);
            c.set_distance_m(d_km * 1000.0);
            let center = project(&c, c.target() * c.planet_radius);
            assert!(
                center.length() < 1e-3,
                "高度 {h_km} km / 距离 {d_km} km 时目标点不在中央：{center:?}"
            );
            let target = c.target() * c.planet_radius;
            assert!(
                ((c.eye() - target).length() - c.distance).abs() < 10.0,
                "高度 {h_km} km / 距离 {d_km} km 时相机-目标距离不对"
            );
            assert!(
                (c.altitude() - h_km * 1000.0).abs() < h_km * 1000.0 * 1e-3,
                "高度 {h_km} km 时海拔不对：{}",
                c.altitude()
            );
            assert!(c.eye().length() > c.planet_radius, "相机钻进了星球");
        }
    }

    /// 缩放必须真的把地形放大：这是旧相机（永远看向球心）最缺的手感。
    #[test]
    fn zoom_enlarges_the_ground_patch() {
        let mut c = earth();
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
        let mut c = OrbitCamera {
            planet_radius: 1000.0,
            height: 2000.0,
            distance: 2000.0,
            ..Default::default()
        };
        // 光标在视点以东 20°
        let cursor = Vec3::new(20f32.to_radians().cos(), 0.0, 20f32.to_radians().sin());
        let before = c.target().dot(cursor).clamp(-1.0, 1.0).acos();
        for _ in 0..5 {
            c.zoom_toward(1.0, Some(cursor));
        }
        let after = c.target().dot(cursor).clamp(-1.0, 1.0).acos();
        assert!(
            after < before - 0.1,
            "视点没有朝光标靠拢：{before} -> {after}"
        );
    }

    /// 缩放不改变俯仰/滚转，也不让相机掉进星球。
    #[test]
    fn zoom_toward_keeps_the_camera_outside() {
        let mut c = earth();
        c.set_zoom(1.1);
        for _ in 0..200 {
            c.zoom_toward(1.0, Some(Vec3::X));
        }
        assert!(c.height >= c.planet_radius * (MIN_ZOOM - 1.0) - 1.0);
        assert_eq!(c.pitch, 0.0);
        assert_eq!(c.bearing, 0.0);
    }

    #[test]
    fn lonlat_round_trip() {
        let mut c = earth();
        c.set_lonlat_deg(-120.0, 40.0);
        assert!((c.lon - (-120f32).to_radians()).abs() < 1e-4);
        assert!((c.lat - 40f32.to_radians()).abs() < 1e-4);

        // 经度绕回、纬度折到另一侧：190°,95° 与 10°,85° 是同一个点。
        c.set_lonlat_deg(190.0, 95.0);
        assert!(c.lon >= -std::f32::consts::PI && c.lon <= std::f32::consts::PI);
        assert!(c.lat <= std::f32::consts::FRAC_PI_2 + 1e-6);
        assert!((c.lat - 85f32.to_radians()).abs() < 1e-4);
        assert!((c.lon - 10f32.to_radians()).abs() < 1e-4);

        let mut c = earth();
        c.set_lonlat_deg(190.0, 95.0);
        let mut folded = earth();
        folded.set_lonlat_deg(10.0, 85.0);
        assert!(
            (c.target() - folded.target()).length() < 1e-5,
            "折过极点后的目标点与另一侧不一致"
        );
    }

    #[test]
    fn projection_is_finite() {
        let c = earth();
        let m = c.view_proj(16.0 / 9.0);
        assert!(m.to_cols_array().iter().all(|v| v.is_finite()));
    }

    /// 任何纬度、星球尺度的真实单位下，视图矩阵都必须有限、基向量正交；
    /// `pitch = 0` 时目标点必须在画面中央。
    ///
    /// 曾经的写法是 `look_at(eye, eye + forward, up)`：f32 在 `eye ≈ 6.4e6 m`
    /// 处步长是 1 m，某些朝向下 `eye + forward` 被舍入回 `eye` 本身，
    /// `center - eye` 变成零向量 → 整帧空白（纬度 60° 时整个星球消失）。
    #[test]
    fn view_matrix_is_finite_across_latitudes() {
        for deg in [0.0f32, 30.0, 55.0, 60.0, 84.0, 89.9, -60.0, -89.9] {
            for pitch_deg in [0.0f32, 45.0, 90.0, -90.0] {
                let mut c = earth();
                c.lat = deg.to_radians();
                c.up_ref = geographic_north(c.lon, c.lat);
                c.set_pitch_deg(pitch_deg);
                let m = c.view_proj(16.0 / 9.0);
                assert!(
                    m.to_cols_array().iter().all(|v| v.is_finite()),
                    "纬度 {deg}°、俯仰 {pitch_deg}° 时视图矩阵出现 NaN：view={:?} proj={:?}",
                    c.view().to_cols_array(),
                    c.proj(16.0 / 9.0).to_cols_array()
                );
                assert!(
                    c.up().dot(c.forward()).abs() < 1e-4,
                    "纬度 {deg}°、俯仰 {pitch_deg}° 时 up 与 forward 不正交：{}",
                    c.up().dot(c.forward())
                );
                assert!((c.up().length() - 1.0).abs() < 1e-4);
                assert!((c.forward().length() - 1.0).abs() < 1e-4);
                if pitch_deg == 0.0 {
                    let center = project(&c, c.target() * c.planet_radius);
                    assert!(
                        center.length() < 1e-3,
                        "纬度 {deg}° 时目标点不在屏幕中央：{center:?}"
                    );
                }
            }
        }
    }

    /// 相机贴着地表时，近裁面必须仍然在星球外面，否则地表会被切掉。
    #[test]
    fn near_plane_stays_outside_when_close() {
        let r = 6_371_000.0;
        let c = OrbitCamera {
            planet_radius: r,
            height: r * (MIN_ZOOM - 1.0),
            distance: r * (MIN_ZOOM - 1.0),
            ..Default::default()
        };
        let near = c.altitude() * 0.05;
        assert!(near < c.altitude());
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
