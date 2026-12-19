//! GPU 地形生成器。
//!
//! 每个面一次 compute dispatch，把高度写进一个**行尾已按 256 字节对齐**的
//! storage buffer，再 `copy_buffer_to_texture` 进 `PlanetRenderer` 持有的
//! R32Float 数组纹理。这样：
//!  - 不需要 R32Float 作为 storage texture（部分后端不支持）；
//!  - 生成结果直接落到渲染所用的纹理，零 CPU 往返。
//!
//! 噪声与合成公式与 CPU 版（`gen::terrain`）逐函数对应，见
//! `assets/shaders/terrain_gen.wgsl`。

use crate::gen::terrain::TerrainParams;

/// 与 `terrain_gen.wgsl` 的 `GenParams` 严格对应。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GenParams {
    seed: u32,
    face: u32,
    res: u32,
    row_stride: u32,
    sea_level: f32,
    continent_scale: f32,
    mountain_amount: f32,
    /// 陆地比例分位数阈值（与 `terrain::calibrate_land_threshold` 同值）。
    threshold: f32,
    /// 0 = 大陆形，1 = 群岛形，2 = 盘古大陆。
    planet_kind: u32,
    /// 大陆形的大陆块数（1–8）。
    continent_count: u32,
}

/// uniform 动态偏移必须按 `min_uniform_buffer_offset_alignment`（通常 256）对齐。
const OFFSET_ALIGN: u64 = 256;

pub struct TerrainGen {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    /// 当前 `out_buf` 对应的每面分辨率；0 表示尚未分配。
    res: u32,
    /// 单次绑定允许的最大 storage 缓冲字节数（来自设备限制）。
    max_storage_bytes: u64,
}

impl TerrainGen {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain-gen-shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../assets/shaders/terrain_gen.wgsl").into(),
            ),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain-gen-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: wgpu::BufferSize::new(
                                std::mem::size_of::<GenParams>() as u64,
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain-gen-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain-gen-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_generate"),
            compilation_options: Default::default(),
            cache: None,
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-params"),
            size: OFFSET_ALIGN * 6,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 先用 1×1 的占位缓冲建好 bind group，真正分辨率在第一次 generate 时分配。
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-output"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = make_bind_group(device, &bind_group_layout, &params_buf, &out_buf);

        let max_storage_bytes = device.limits().max_storage_buffer_binding_size as u64;

        Self {
            pipeline,
            bind_group_layout,
            bind_group,
            params_buf,
            out_buf,
            res: 0,
            max_storage_bytes,
        }
    }

    /// 当前设备能否在 GPU 上生成该分辨率（受 storage 绑定上限约束）。
    pub fn supports(&self, res: u32) -> bool {
        let padded_row = padded_row_bytes(res) as u64;
        res > 0 && padded_row * res as u64 <= self.max_storage_bytes
    }

    /// 每行字节数（256 对齐），`copy_buffer_to_texture` 与 storage 布局共用。
    fn row_layout(res: u32) -> (u32, u32) {
        let padded = padded_row_bytes(res);
        (padded, padded / 4)
    }

    /// 生成六个面并写进 `target`（必须是 6 层 R32Float 纹理）。
    ///
    /// 需要在提交 `encoder` 之前调用；调用方负责 `submit` 与等待完成。
    pub fn generate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Texture,
        res: u32,
        params: &TerrainParams,
    ) {
        assert!(res > 0);
        assert!(params.sea_level.is_finite());

        if res != self.res {
            let (padded_row, _) = Self::row_layout(res);
            let size = padded_row as u64 * res as u64;
            assert!(
                size <= self.max_storage_bytes,
                "GPU 生成 {res}² 需要 {size} 字节 storage，超出设备上限 {}",
                self.max_storage_bytes
            );
            self.out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain-gen-output"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.bind_group =
                make_bind_group(device, &self.bind_group_layout, &self.params_buf, &self.out_buf);
            self.res = res;
        }

        let (padded_row, row_stride) = Self::row_layout(res);
        let threshold = crate::gen::terrain::calibrate_land_threshold(params);

        for face in 0..6u32 {
            let p = GenParams {
                seed: params.seed,
                face,
                res,
                row_stride,
                sea_level: params.sea_level,
                continent_scale: params.continent_scale,
                mountain_amount: params.mountain_amount,
                threshold,
                planet_kind: params.planet_kind.to_u32(),
                continent_count: params.continent_count,
            };
            queue.write_buffer(
                &self.params_buf,
                face as u64 * OFFSET_ALIGN,
                bytemuck::bytes_of(&p),
            );

            // 逐面「算完就拷」：六面共用一块输出缓冲，先全算完再拷贝的话
            // 六个面都会得到最后一个面的数据（M2 实际踩过）。
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("terrain-gen-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[face * OFFSET_ALIGN as u32]);
                let groups = res.div_ceil(8);
                pass.dispatch_workgroups(groups, groups, 1);
            }

            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.out_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: Some(res),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: face,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

fn padded_row_bytes(res: u32) -> u32 {
    (res * 4).div_ceil(256) * 256
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    out: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain-gen-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: params,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<GenParams>() as u64),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    })
}
