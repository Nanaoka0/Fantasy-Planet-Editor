//! 贴地笔刷光标。
//!
//! 光标是**几何体**而不是屏幕空间的圆：每一帧按当前命中方向，
//! 在球面上取一圈方向，再逐点用高度场贴地，于是圆环会顺着山脊起伏、
//! 翻过山背面时被地形正确遮挡。
//!
//! 画两条环：
//!  - 外圈 = 笔刷半径（衰减到 0 的地方）；
//!  - 内圈 = `半径 × 硬度`（满强度的平台边界），硬度为 0 时省略。
//!
//! 线宽按「屏幕像素」换算成角宽，所以缩放时视觉效果恒定。

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::planet::height::HeightField;
use crate::planet::pick::ring_dirs;
use crate::render::camera::OrbitCamera;
use crate::render::planet_renderer::DEPTH_FORMAT;

/// 每圈的分段数：96 段在贴脸观察时也看不出多边形。
pub const SEGMENTS: u32 = 96;

/// 每段 2 个三角形 = 6 个顶点；两条环。
const MAX_VERTICES: u32 = SEGMENTS * 6 * 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CursorVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
}

pub struct CursorRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    vertex_buf: wgpu::Buffer,
    vertex_count: u32,
    scratch: Vec<CursorVertex>,
}

impl CursorRenderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cursor-shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../assets/shaders/cursor.wgsl").into(),
            ),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cursor-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cursor-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cursor-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cursor-vertices"),
            size: (MAX_VERTICES as usize * std::mem::size_of::<CursorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cursor-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cursor-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<CursorVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // 圆环是细带子，正反面都可能朝向相机
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // 不写深度：光标不能被自己挡住，也不能污染后续 pass
                depth_write_enabled: Some(false),
                // `LessEqual` + 负偏移：与地表共面时不会闪
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: -2,
                    slope_scale: -2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group,
            uniform_buf,
            vertex_buf,
            vertex_count: 0,
            scratch: Vec::with_capacity(MAX_VERTICES as usize),
        }
    }

    /// 每帧写入视图投影矩阵。必须在 `begin_render_pass` 之前调用。
    pub fn prepare(&self, queue: &wgpu::Queue, camera: &OrbitCamera, aspect: f32) {
        let uniforms = Uniforms {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// 这一帧不画光标。
    pub fn clear(&mut self) {
        self.vertex_count = 0;
    }

    /// 按命中方向重建贴地圆环。
    ///
    /// `width_rad` 是线宽对应的角宽（由调用方按屏幕像素换算）。
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        field: &HeightField,
        planet_radius_m: f32,
        center: Vec3,
        brush_radius_m: f32,
        hardness: f32,
        width_rad: f32,
    ) {
        let angular = (brush_radius_m / planet_radius_m.max(1.0))
            .clamp(0.0, std::f32::consts::PI);

        self.scratch.clear();

        // 外圈：笔刷边界，偏暗
        add_ribbon(
            &mut self.scratch,
            field,
            planet_radius_m,
            center,
            angular,
            width_rad,
            [1.0, 1.0, 1.0, 0.38],
        );

        // 内圈：满强度平台边界，更亮；硬度为 0 时与外圈重合，直接跳过
        let inner_angular = angular * hardness.clamp(0.0, 0.99);
        if inner_angular > width_rad * 2.0 {
            add_ribbon(
                &mut self.scratch,
                field,
                planet_radius_m,
                center,
                inner_angular,
                width_rad,
                [1.0, 1.0, 1.0, 0.75],
            );
        }

        if self.scratch.is_empty() {
            self.vertex_count = 0;
            return;
        }

        queue.write_buffer(
            &self.vertex_buf,
            0,
            bytemuck::cast_slice(&self.scratch),
        );
        self.vertex_count = self.scratch.len() as u32;
    }

    /// 在星球 pass 里画光标（要在地形和水面之后）。
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

/// 生成一条贴地圆环带子（内边 `angular - width`，外边 `angular + width`）。
fn add_ribbon(
    out: &mut Vec<CursorVertex>,
    field: &HeightField,
    planet_radius_m: f32,
    center: Vec3,
    angular: f32,
    width_rad: f32,
    color: [f32; 4],
) {
    let inner_ang = (angular - width_rad).max(1e-5);
    let outer_ang = angular + width_rad;

    let inner = ring_dirs(center, inner_ang, SEGMENTS);
    let outer = ring_dirs(center, outer_ang, SEGMENTS);
    if inner.len() != SEGMENTS as usize || outer.len() != SEGMENTS as usize {
        return;
    }

    let to_vertex = |dir: Vec3| CursorVertex {
        pos: field.surface_point(dir, planet_radius_m).to_array(),
        color,
    };

    for i in 0..SEGMENTS as usize {
        let j = (i + 1) % SEGMENTS as usize;
        let a = to_vertex(inner[i]);
        let b = to_vertex(inner[j]);
        let c = to_vertex(outer[i]);
        let d = to_vertex(outer[j]);
        // 两个三角形拼成一段梯形
        out.extend_from_slice(&[a, b, c, b, d, c]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::height::HeightField;

    #[test]
    fn vertex_layout_is_compact() {
        assert_eq!(std::mem::size_of::<CursorVertex>(), 28);
        assert_eq!(std::mem::align_of::<CursorVertex>(), 4);
    }

    #[test]
    fn ribbon_vertices_sit_on_the_surface() {
        let res = 64;
        let mut field = HeightField::new(res, 0);
        // 让高度随方向变化，验证顶点确实逐点贴地
        let mut face = crate::planet::height::FaceHeight::new(res, 0);
        for y in 0..res as i32 {
            for x in 0..res as i32 {
                face.set(x, y, (x as u16) * 400 + (y as u16) * 100);
            }
        }
        field.set_face_meters(
            crate::planet::cube::Face::Pz,
            &(0..res as usize * res as usize)
                .map(|i| {
                    let x = (i % res as usize) as f32;
                    let y = (i / res as usize) as f32;
                    -2000.0 + x * 40.0 + y * 15.0
                })
                .collect::<Vec<f32>>(),
        );

        let radius = 1000.0;
        let center = Vec3::Z;
        let mut out = Vec::new();
        add_ribbon(&mut out, &field, radius, center, 0.2, 0.01, [1.0; 4]);

        assert_eq!(out.len(), SEGMENTS as usize * 6);
        for v in &out {
            let p = Vec3::from_array(v.pos);
            let dir = p.normalize();
            let expect = radius + field.height_m(dir);
            assert!(
                (p.length() - expect).abs() < 1e-2,
                "顶点没贴地：{} vs {}",
                p.length(),
                expect
            );
        }
    }
}
