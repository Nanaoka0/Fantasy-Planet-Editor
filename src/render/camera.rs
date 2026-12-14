//! 轨道相机：围绕星球旋转、缩放。

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Vec3};

/// 围绕原点（星球中心）的球面轨道相机。
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    /// 水平角（弧度）。
    pub yaw: f32,
    /// 垂直角（弧度），限制在 ±90° 附近避免翻转。
    pub pitch: f32,
    /// 到星球中心的距离（米）。
    pub distance: f32,
    /// 垂直视场角（弧度）。
    pub fov_y: f32,
    /// 星球半径，用于限制缩放范围与近裁面。
    pub planet_radius: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.35,
            distance: 3.2,
            fov_y: 45.0_f32.to_radians(),
            planet_radius: 1.0,
        }
    }
}

impl OrbitCamera {
    /// 以星球半径为单位重新计算世界距离。
    pub fn set_radius(&mut self, radius_m: f32) {
        // 半径没变时不做任何事，避免每帧乘除带来的浮点漂移
        if (radius_m - self.planet_radius).abs() <= 1e-3 {
            return;
        }
        // 保持“几个星球半径”的观感
        let factor = self.distance / self.planet_radius.max(1e-6);
        self.planet_radius = radius_m;
        self.distance = (factor * radius_m).max(radius_m * 1.05);
    }

    /// 相机世界坐标。
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        )
    }

    pub fn view(&self) -> Mat4 {
        view::look_at_mat4(self.eye(), Vec3::ZERO, Vec3::Y)
    }

    /// 投影矩阵。DirectX 约定 = NDC Z ∈ [0, 1]、Y 向上，正是 wgpu 的要求。
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let near = (self.planet_radius * 0.001).max(0.1);
        let far = (self.distance + self.planet_radius) * 3.0;
        directx::perspective(self.fov_y, aspect.max(0.1), near, far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// 拖动旋转。`dx, dy` 是像素位移。
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        let sensitivity = 0.006;
        self.yaw -= dx * sensitivity;
        self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5, 1.5);
    }

    /// 滚轮缩放。`delta` 为正表示放大。
    pub fn zoom(&mut self, delta: f32) {
        let factor = (1.0 - delta * 0.12).clamp(0.5, 2.0);
        self.distance = (self.distance * factor)
            .clamp(self.planet_radius * 1.02, self.planet_radius * 30.0);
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn pitch_is_clamped() {
        let mut c = OrbitCamera::default();
        for _ in 0..1000 {
            c.orbit(0.0, 100.0);
        }
        assert!(c.pitch <= 1.5);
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
