//! 星球渲染器。
//!
//! 一次 draw call 画完六个面：
//!  - 顶点缓冲为 0 字节：顶点位置由 `vertex_index` 还原的网格坐标 + `instance_index`
//!    对应的面号在着色器里算出来；
//!  - 六个面共用一个索引缓冲，靠 `instance_index` 区分；
//!  - 高度图以 `texture_2d_array<f32>` 传入，六层对应六个面。

use crate::planet::cube::Face;
use crate::planet::height::{DirtyRect, HeightRange};
use crate::render::camera::OrbitCamera;

/// 深度缓冲格式。
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// 每面默认网格四边形数（单边）。真正的值由 `grid_quads_for(display_res)` 决定，
/// 显示分辨率变化时会重建索引缓冲。
pub const DEFAULT_GRID_QUADS: u32 = 256;

/// 高度纹理格式。`R32Float` 需要 `FLOAT32_FILTERABLE` 特性才能线性过滤。
const HEIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// 与 `assets/shaders/planet.wgsl` 中的 `Uniforms` 严格对应。
///
/// `palette` 是分层设色的 256 级查找表（线性 RGB，`a` 固定 1），
/// 片元按海拔位置直接查表；方案改动只需每帧重写这段 uniform，不重建管线。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    /// `x`: 星球半径(米), `y`: 海平面(米), `z`: 备用, `w`: 高度图分辨率
    planet: [f32; 4],
    /// `x`: 网格四边形数
    grid: [f32; 4],
    /// `x`: 视图模式（0 = 星球，1 = 蒙版），其余备用
    flags: [f32; 4],
    palette: [[f32; 4]; crate::planet::palette::LUT_SIZE],
}

/// 星球渲染器持有的全部 GPU 资源。
pub struct PlanetRenderer {
    pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    height_tex: wgpu::Texture,
    height_view: wgpu::TextureView,
    mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    depth_view: wgpu::TextureView,
    height_res: u32,
    mask_res: u32,
    grid_quads: u32,
}

impl PlanetRenderer {
    /// 创建渲染器。`format` 是交换链颜色格式，`width/height` 用于深度缓冲。
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planet-shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../assets/shaders/planet.wgsl").into(),
            ),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("planet-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("planet-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("planet-height-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            ..Default::default()
        });

        // 先建一张 1×1×6 的占位高度图/蒙版图，真正的数据由 `upload` 替换。
        let height_tex = create_height_texture(device, 1);
        let height_view = height_tex.create_view(&array_view_descriptor());
        let mask_tex = create_mask_texture(device, 1);
        let mask_view = mask_tex.create_view(&array_view_descriptor());

        let bind_group = make_bind_group(
            device,
            &bind_group_layout,
            &uniform_buf,
            &height_view,
            &mask_view,
            &sampler,
        );

        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("planet-indices"),
            size: (index_count(DEFAULT_GRID_QUADS) * 4) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        // 直接用映射内存写索引，避免再拷贝一次。
        write_indices(&index_buf, DEFAULT_GRID_QUADS);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planet-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // 地形：不透明，写深度。
        let pipeline = create_pipeline(
            device,
            &shader,
            &pipeline_layout,
            format,
            "planet-pipeline",
            ("vs_main", "fs_main"),
            false,
            Some(wgpu::BlendState::REPLACE),
        );

        // 水面：半透明球壳，不写深度（只挡在海底前面做混色）。
        let water_pipeline = create_pipeline(
            device,
            &shader,
            &pipeline_layout,
            format,
            "water-pipeline",
            ("vs_water", "fs_water"),
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        let depth_view = create_depth_view(device, width, height);

        Self {
            pipeline,
            water_pipeline,
            bind_group_layout,
            bind_group,
            uniform_buf,
            index_buf,
            index_count: index_count(DEFAULT_GRID_QUADS),
            height_tex,
            height_view,
            mask_tex,
            mask_view,
            sampler,
            depth_view,
            height_res: 1,
            mask_res: 1,
            grid_quads: DEFAULT_GRID_QUADS,
        }
    }

    /// 深度缓冲视图，渲染时作为 depth attachment。
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    /// 交换链尺寸变化时重建深度缓冲。
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.depth_view = create_depth_view(device, width, height);
    }

    /// 保证高度纹理与该分辨率匹配（必要时重建纹理、bind group、索引缓冲）。
    ///
    /// GPU 生成路径在 dispatch 之前调用；CPU 路径由 `upload` 间接调用。
    pub fn ensure_height(&mut self, device: &wgpu::Device, res: u32) {
        if res == self.height_res {
            return;
        }

        self.height_tex = create_height_texture(device, res);
        self.height_view = self.height_tex.create_view(&array_view_descriptor());
        self.bind_group = make_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buf,
            &self.height_view,
            &self.mask_view,
            &self.sampler,
        );
        self.height_res = res;

        // 网格密度跟着高度图分辨率走：分辨率升高时山脊才不会被抹平。
        let quads = crate::planet::mesh::grid_quads_for(res);
        if quads != self.grid_quads {
            self.index_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("planet-indices"),
                size: (index_count(quads) * 4) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            write_indices(&self.index_buf, quads);
            self.index_count = index_count(quads);
            self.grid_quads = quads;
        }
    }

    /// 高度纹理本身（GPU 生成的目标）。调用前应先 `ensure_height`。
    pub fn height_texture(&self) -> &wgpu::Texture {
        &self.height_tex
    }

    /// 当前高度图分辨率。
    pub fn height_res(&self) -> u32 {
        self.height_res
    }

    /// 上传六张高度图（米，已相对海平面）。分辨率变化时会重建纹理。
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        res: u32,
        faces: &[Vec<f32>],
    ) {
        assert_eq!(faces.len(), 6, "必须正好六个面");
        assert!(res > 0);

        self.ensure_height(device, res);

        // `write_texture` 要求每行字节数 256 对齐，所以按需填充行尾。
        let row_bytes = res as usize * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut scratch = vec![0u8; padded_row * res as usize];

        for (layer, face) in faces.iter().enumerate() {
            assert_eq!(
                face.len(),
                (res as usize) * (res as usize),
                "面数据尺寸不符"
            );
            for (row, chunk) in face.chunks_exact(res as usize).enumerate() {
                let dst = &mut scratch[row * padded_row..row * padded_row + row_bytes];
                dst.copy_from_slice(bytemuck::cast_slice(chunk));
            }

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.height_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &scratch,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(res),
                },
                wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// 只更新一张高度图里的一个矩形区域（笔刷的热路径）。
    ///
    /// `data` 是与 `rect` 同尺寸的行优先量化值；`range` 用来还原成米。
    /// 行跨度仍按 256 字节对齐填充（`write_texture` 的要求），但只写目标矩形，
    /// 所以一次 64×64 的笔画更新只有 32 KB 的数据量，与总分辨率无关。
    pub fn upload_region(
        &self,
        queue: &wgpu::Queue,
        face: Face,
        rect: DirtyRect,
        data: &[u16],
        range: HeightRange,
    ) {
        let rect = rect.clamp_to(self.height_res);
        if rect.is_empty() {
            return;
        }
        let width = rect.width();
        let height = rect.height();
        assert_eq!(
            data.len(),
            rect.area() as usize,
            "区域数据长度与矩形不符"
        );

        let row_bytes = width as usize * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut scratch = vec![0u8; padded_row * height as usize];
        for row in 0..height as usize {
            let src = &data[row * width as usize..(row + 1) * width as usize];
            let meters: Vec<f32> = src.iter().map(|&q| range.to_meters(q)).collect();
            let dst = &mut scratch[row * padded_row..row * padded_row + row_bytes];
            dst.copy_from_slice(bytemuck::cast_slice(&meters));
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.height_tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: rect.x0,
                    y: rect.y0,
                    z: face as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &scratch,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// 上传六张蒙版权重图（f32，0..1，行优先）。分辨率变化时重建纹理。
    pub fn upload_mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        res: u32,
        faces: &[Vec<f32>],
    ) {
        assert_eq!(faces.len(), 6, "必须正好六个面");
        assert!(res > 0);
        self.ensure_mask(device, res);
        let row_bytes = res as usize * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut scratch = vec![0u8; padded_row * res as usize];
        for (layer, face) in faces.iter().enumerate() {
            assert_eq!(face.len(), (res as usize) * (res as usize), "蒙版面数据尺寸不符");
            for (row, chunk) in face.chunks_exact(res as usize).enumerate() {
                let dst = &mut scratch[row * padded_row..row * padded_row + row_bytes];
                dst.copy_from_slice(bytemuck::cast_slice(chunk));
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &scratch,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(res),
                },
                wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            );
        }
    }

    /// 保证蒙版纹理与该分辨率匹配（必要时重建纹理与 bind group）。
    pub fn ensure_mask(&mut self, device: &wgpu::Device, res: u32) {
        if res == self.mask_res {
            return;
        }
        self.mask_tex = create_mask_texture(device, res);
        self.mask_view = self.mask_tex.create_view(&array_view_descriptor());
        self.bind_group = make_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buf,
            &self.height_view,
            &self.mask_view,
            &self.sampler,
        );
        self.mask_res = res;
    }

    /// 写入每帧的相机/星球/色带参数。必须在 `begin_render_pass` 之前调用。
    pub fn prepare(
        &self,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        planet_radius_m: f32,
        sea_level_m: f32,
        aspect: f32,
        palette: &crate::planet::palette::HypsometricScheme,
        view_mode: f32,
    ) {
        let eye = camera.eye();
        let lut = palette.lut();
        let uniforms = Uniforms {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [0.55, 0.42, 0.72, 0.0],
            planet: [planet_radius_m, sea_level_m, 0.0, self.height_res as f32],
            grid: [self.grid_quads as f32, 0.0, 0.0, 0.0],
            flags: [view_mode, 0.0, 0.0, 0.0],
            palette: *lut.linear_rgba(),
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// 在已有的渲染通道里画星球（六面实例化，一次 draw）+ 水面。
    ///
    /// 蒙版模式下不画水面球壳，否则海洋上的蒙版权重会被半透明水色盖住。
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, show_water: bool) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

        pass.set_pipeline(&self.pipeline);
        pass.draw_indexed(0..self.index_count, 0, 0..6);

        if show_water {
            pass.set_pipeline(&self.water_pipeline);
            pass.draw_indexed(0..self.index_count, 0, 0..6);
        }
    }
}

#[inline]
fn index_count(n: u32) -> u32 {
    n * n * 6
}

/// 把 `n × n` 网格的索引写进一个 `mapped_at_creation` 的缓冲，然后解除映射。
fn write_indices(buffer: &wgpu::Buffer, n: u32) {
    let indices = crate::planet::mesh::grid_indices(n);
    let mut view = buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("索引缓冲映射失败");
    view.copy_from_slice(bytemuck::cast_slice(&indices));
    drop(view);
    buffer.unmap();
}

/// 建一条星球/水面管线：两者只有入口点、混合与写深度不同。
fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    label: &str,
    entries: (&str, &str),
    depth_write: bool,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(entries.0),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            // 六个面绕序一致（u × v = 外法线），所以可以全局开启背面剔除。
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entries.1),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn array_view_descriptor() -> wgpu::TextureViewDescriptor<'static> {
    wgpu::TextureViewDescriptor {
        label: Some("planet-height-view"),
        format: None,
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: None,
        aspect: wgpu::TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: None,
        base_array_layer: 0,
        array_layer_count: Some(6),
    }
}

fn create_height_texture(device: &wgpu::Device, res: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planet-height"),
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HEIGHT_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn create_mask_texture(device: &wgpu::Device, res: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planet-mask"),
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HEIGHT_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planet-depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    height: &wgpu::TextureView,
    mask: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("planet-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(height),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(mask),
            },
        ],
    })
}
