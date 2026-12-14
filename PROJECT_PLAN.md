# Fantasy Planet Editor — 项目计划

> 球面地形生成与编辑工具。技术上采用 **Rust + wgpu + egui**，主数据是"立方球高度图"，
> 编辑方式为"直接在球面上刷地形"，最终交付为位图贴图。

- 状态：**M3 已完成（拾取 + 贴地笔刷光标），M4 待开始**
- 最后更新：2026-12-14
- 目标平台：Windows 10/11 x64（预留 Linux/macOS 交叉编译能力）
- 开发机：RTX 4070 Ti / VS 2022 Community（MSVC 就绪）

## 已确认的产品决策

| 决策项 | 结果 |
|---|---|
| 第一版范围 | **M0–M6 全覆盖**（刷地形 + 自动生成 + 导出） |
| 全球层分辨率 | **8192²/面**（即全星球 402M texel） |
| 星球半径 | **可配置，默认 6371 km** |
| 导出格式 | **2:1 经纬图**（8192×4096 起，可 16384×8192） |
| 界面语言 | **双语架构，先只挂中文语言包**（预留 `i18n` 接口与外部 JSON 语言包） |

---

## 1. 产品目标

做一个**能在球体上直接雕刻地形、并导出贴图**的桌面工具，操作手感对标 Cities: Skylines 的地形工具。

核心要求（来自需求）：

1. 自动生成丘陵、山脉、峡谷、河流、海洋；
2. 生成多种贴图（高度、颜色、法线、粗糙度、水体、生物群系遮罩等）；
3. 提供多种工具微调地形（抬升、降低、平滑、压平、坡度、开凿峡谷、画河流……）；
4. **地图必须在球体上编辑**，不存在平面展开；
5. 最终导出位图。

### 非目标（至少 v1 不做）

- 不做城市建造 / 建筑放置 / 道路；
- 不做实时流体或水体物理模拟（海平面为静态高度阈值）；
- 不做多人协作 / 服务端；
- 不做 caves / 悬垂地形（高度场是单值的；SDF 层留作 v2 可选扩展）；
- 不做 LOD 流式加载（v2 再加局部高精度瓦片）。

---

## 2. 核心设计决策

| 项目 | 决策 | 理由 |
|---|---|---|
| 空间表示 | **立方球（Cube-Sphere，6 面）** | 6 张位图即球面本身，编辑/导出零重采样；无极点奇点 |
| 面内网格 | **tan 扭曲** `p' = tan(p·π/4)` | 均匀化面内密度，避免中心过密、边缘过疏 |
| 主数据 | **高度图纹理**（R32Float，每面 N×N） | GPU 可直接读写，所见即所得 |
| 笔刷数学 | **3D 球面角度衰减** `acos(dot(d, n))` | 接缝处数学连续，彻底消除跨面断裂 |
| 接缝处理 | 每面 **4px halo**（从邻面复制） | 平滑/法线/卷积跨面正确 |
| 渲染 | 分面网格 + **vertex displacement** + 实时法线 | 几何与贴图同源，编辑即时可见 |
| UI | **egui** 侧栏 + 顶部工具条 | 纯 Rust，无 C++ 依赖 |
| 工程存储 | 自定义 `.fpe`（zip 容器） | 高度图 + 遮罩 + 元数据 + 河流矢量 |

### 为什么不用二十面体

二十面体适合"网格导出"和"球面物理模拟"，但它**没有天然 UV**，导出位图必须重投影。
本项目的交付物是位图，因此立方球是更短、更直接、零损失的路径。

---

## 3. 技术栈

| 用途 | 选择 | 备注 |
|---|---|---|
| 语言 | Rust (stable) | edition 2021 |
| 窗口/输入 | `winit` | |
| 图形 API | `wgpu` | 后端 Vulkan（Windows 上优先 DX12） |
| 着色器 | WGSL | 支持 compute，统一一套语言 |
| UI | `egui` + `egui-wgpu` + `egui-winit` | |
| 数学 | `glam` | |
| GPU 内存布局 | `bytemuck` | |
| 并行 | `rayon` | 侵蚀、烘焙、导出 |
| 图像 IO | `image` + `png` | 16-bit PNG 支持 |
| 网格导出 | `gltf` | 可选 |
| 日志 | `tracing` + `tracing-subscriber` | |
| 序列化 | `serde` + `serde_json` | 工程元数据 |
| 压缩 | `zip` | `.fpe` 容器 |

**版本策略**：`wgpu` 与 `egui-wgpu` 的版本必须匹配，最终以能编译通过的组合为准，
并**提交 `Cargo.lock` 锁定版本**，不主动升级。

---

## 4. 数据模型

### 4.1 星球参数

```rust
struct Planet {
    radius_m: f32,        // 球体半径，可配置，默认 6371_000.0
    sea_level_m: f32,     // 默认 0.0
    max_elevation_m: f32, // 高度图归一化上限，默认 9000.0
    face_res: u32,        // 每面分辨率，默认 8192
    faces: [FaceData; 6],
}
```

- 高度以 **米** 存储（内部用 `f32`），导出时量化到 16-bit。
- 笔刷尺寸以 **米** 定义，内部换算角度 `θ = r / radius_m`。
- `radius_m` 可改，但**生成参数必须随之缩放**（山脉宽度、河流长度、侵蚀强度都按米计算，
  不能写死为地球常数），因此所有生成器都从 `Planet` 取参数，不读全局常量。

### 4.2 8192² 的驻留策略（关键）

8192² × 6 = **402,653,184 texel**。若把高度、材质、法线、反照率全部常驻，显存会爆。因此：

| 数据 | 存储 | 大小 | 说明 |
|---|---|---|---|
| 高度图 | **GPU R32Float，常驻** | 1.61 GB | 唯一的主数据 |
| 高度图 CPU 副本 | `Vec<u16>`，常驻 | 805 MB | 用于保存/导出/CPU 工具；编辑时双向同步脏矩形 |
| 法线 | **不存储**，片元着色器实时求导 | 0 | 省 1.6 GB |
| 反照率 / 生物群系 | **不常驻**，导出时逐面烘焙 | 0（峰值一张面） | 省 1.6 GB |
| 遮罩（森林/雪线/岩石） | 可选，0 或 `R8` | 0~400 MB | v1 默认由高度+坡度+气候推导，不单独存 |
| mipmap | 高度图生成链 | +33% | 渲染用；编辑后只重建脏矩形的 mip 区域 |

**结论**：常驻显存约 **2.1 GB**，4070 Ti（12 GB）余量充足，也给撤销栈留了空间。

### 4.3 生成分辨率与显示分辨率分离

8192² 上直接跑粒子侵蚀代价过高（402M 采样，分钟级且要反复迭代）。因此：

```
生成阶段：2048²/面 跑板块 / 侵蚀 / 水文 / 气候
          ↓ 双线性升采样
          ↓ 叠加 3D 高频噪声（按方向采样，无缝）
显示阶段：8192²/面 作为编辑与渲染主数据
```

升采样只发生在"生成一次"的时候，不影响后续手刷。手动编辑永远在 8192² 上做。

### 4.4 面数据

```rust
struct FaceData {
    height: Vec<u16>,       // 归一化高度，res × res，另有 4px halo 独立缓冲
    // 材质/遮罩在 v1 由高度、坡度、气候推导，不作为主数据持久化
}
```

- `u16` 归一化到 `[0, 65535]` 映射 `[-max_depth_m, max_elevation_m]`；
- 编辑时 CPU 侧用 `f32` 临时缓冲计算，落盘/上传时量化；
- halo 不参与 mipmap，只在卷积与法线时读取。

### 4.5 坐标约定

- 世界坐标：单位球上方向 `dir = (x, y, z)`，`|dir| = 1`。
- 面索引：`+X, -X, +Y, -Y, +Z, -Z`。
- `dir_to_face_uv(dir) -> (face, u, v)`：先选主轴，再做 tan 反扭曲。
- `face_uv_to_dir(face, u, v) -> dir`：逆变换 + 归一化。

**这两个函数是全项目最关键的基础函数，必须有单元测试覆盖（往返一致性、边界、角点）。**

### 4.6 河流

河流**不画进高度图**，独立存为矢量：

```json
{ "nodes": [[x,y,z], ...], "edges": [[i,j], ...], "width_m": [...] }
```

理由：河道需要被拖动微调，光栅化后无法再编辑。导出时再烧进贴图。

---

## 5. 架构与目录

采用**洋葱架构**：依赖只能向内。领域层是纯逻辑，无 IO / GPU / 窗口 / 界面，
因此可以脱离 GPU 跑测试；外层只是"把领域能力接到某个具体技术栈上"的适配器。

| 层 | 模块 | 职责 | 允许依赖 |
|---|---|---|---|
| 领域层 | `planet/`, `gen/`, `edit/` | 坐标映射、高度场、噪声、地形合成、笔刷数学 | 仅 `glam` / `rayon` |
| 应用层 | `app/editor.rs` | 编辑器状态（工具、笔刷、分辨率、种子）+ 由状态派生生成参数 | 领域层 |
| 适配层 | `render/`, `ui/`, `i18n`, `app/session.rs` | wgpu 渲染、egui 界面、语言包、GPU 会话 | 领域层 + 应用层 |
| 组装根 | `main.rs`, `app/App` | 窗口与事件循环，把事件翻译成状态变化 | 全部 |

```
src/
├── main.rs              仅 8 行：启动事件循环
├── lib.rs               分层说明 + 全局常量
├── app/
│   ├── mod.rs           App：ApplicationHandler，事件 → 意图
│   ├── editor.rs        Editor / Tool：纯状态与用例（无 GPU/UI）
│   └── session.rs       Session：窗口 + 交换链 + 渲染循环（wgpu/egui）
├── ui/mod.rs            egui 界面（只读写 Editor 字段）+ 中文字体加载
├── i18n.rs              语言包（编译期嵌入 + 运行时 JSON）
├── planet/
│   ├── cube.rs          方向 ↔ 面 UV 映射（全项目地基，11 个测试）
│   ├── height.rs        高度场量化、halo、脏矩形、CPU 权威 HeightField
│   ├── mesh.rs          分面网格索引
│   ├── pick.rs          射线 ↔ 位移球面求交、贴地圆环方向
│   └── noise.rs         3D Perlin / fBm / ridged / domain warp
├── gen/terrain.rs       CPU 地形合成（rayon 并行）
├── edit/brush.rs        球面衰减、slerp、dab 补间
└── render/
    ├── camera.rs        轨道相机（含 NDC → 世界射线）
    ├── cursor.rs        贴地笔刷圆环（逐顶点贴地）
    ├── terrain_gen.rs   compute 地形生成 + 回读
    └── planet_renderer.rs  星球管线（位移 + 逐像素法线 + 地球配色）
assets/shaders/
├── planet.wgsl          渲染着色器（地形 + 水面）
├── terrain_gen.wgsl     compute：地形生成
├── cursor.wgsl          笔刷光标
├── brush.wgsl           compute：笔刷算子（M4）
└── export.wgsl          compute：经纬图/贴图烘焙（M5）
tests/architecture.rs    分层守门员：领域层反向依赖、main.rs 变胖、WGSL↔Rust 基向量
```

**这些规则由测试强制**，不靠自觉：

1. `domain_layer_has_no_outward_dependencies`：`planet/gen/edit` 里出现 `wgpu`/`winit`/`egui`/`crate::render` 直接失败；
2. `adapters_do_not_cross_depend`：`render` 不许碰界面，`ui` 不许碰 GPU/窗口；
3. `main_stays_thin`：`main.rs` 有效代码超过 20 行就报错，防止逻辑回流；
4. `shader_face_bases_match_rust`：解析 `planet.wgsl` 里的 18 个基向量，逐个比对 `Face::basis()`。

> 第 4 条不是形式主义：M1 的"球体缺一块"就是 GPU 与 CPU 的面基向量不同步导致的，
> 人眼盯了半小时没发现，机器 1 毫秒就能定位。

---

## 6. 里程碑

### M0 — 环境与骨架（0.5 天）✅ 已完成
- [x] 安装 rustup（`winget install Rustlang.Rustup`，rustc 1.100.1 / MSVC）
- [x] `cargo new`，锁定 wgpu 30.0.2 + egui 0.38 + winit 0.30.13
- [x] winit 窗口 + wgpu surface + 清屏 + egui 叠加层
- [x] 中文字体加载（系统 TTF 回退，否则界面全是方块）
- **验收结果**：窗口稳定、GPU 走 Vulkan、面板中文正常、可直接关窗退出

> 已踩坑并记录（后续里程碑别重复踩）：
> - `egui::SidePanel/TopBottomPanel` 在 0.38 已合并为 `egui::Panel::left/top/...`，
>   且 `Panel::show(ui, ..)` 接收根 `Ui` 而不是 `Context`；入口是 `ctx.run_ui(input, |ui| ..)`。
> - `wgpu::Surface::get_current_texture()` 返回 `CurrentSurfaceTexture` 枚举而非 `Result`；
>   呈现改为 `queue.present(frame)`。
> - egui 要求显式 `textures_delta.clear()`，否则 drop 时 panic。

### 已锁定版本（`Cargo.lock` 已提交）

| crate | 版本 | 备注 |
|---|---|---|
| rustc | 1.100.1 | MSVC toolchain |
| wgpu | 30.0.2 | **由 egui-wgpu 决定**，不能用最新的 31 |
| egui / egui-wgpu / egui-winit | 0.38.0 | |
| winit | 0.30.13 | 0.31 还是 beta，不用 |
| glam | 0.34 | |

### M1 — 球体渲染（1 天）✅ 已完成
- [x] `cube.rs`：方向 ↔ UV 双向映射 + 11 个单元测试（往返、边界、密度、跨面连续）
- [x] 6 面网格：单份索引 + 6 次实例化，**一次 draw call**；零顶点缓冲，
      顶点位置由 `vertex_index` + `instance_index` 在着色器里还原
- [x] 轨道相机（右键拖拽旋转、滚轮缩放、重置视角）
- [x] 高度纹理 `texture_2d_array<f32>`（R32Float × 6 层，`FLOAT32_FILTERABLE`）
- [x] 顶点位移 + **片元逐像素法线**（与高度图分辨率解耦）
- [x] 写实地球配色：深浅海 / 沙滩 / 草地 / 干草原 / 岩石 / 雪线 / 极冰 / 海面高光 / 大气边缘光
- [x] 显示分辨率可切换 256/384/512/768/1024²（512² 生成约 105 ms）
- **验收结果**：球体完整、无裂缝、无极点异常、光照与配色自然

> **M1 踩坑记录（重要，后续别再踩）：**
> 1. **`switch` 的 `default` 会兜住面 0**。WGSL 里只写了 `case 1u..4u` + `default`，
>    面 0（+X）于是用了 -Z 面的基向量 → 右侧缺一大块、剩余部分发暗。
>    现在基向量改成 6×3 数组，并由 `tests/architecture.rs` 与 Rust 侧逐项比对。
> 2. **面基必须是右手系**（`u × v = main`），否则三角形绕序反、被背面剔除。
>    原始 `+X/-X` 两面是左手系；`every_triangle_faces_outward` 直接算三角形法线守住这一点。
> 3. **wgpu 30 要求渲染管线的深度状态与 render pass 完全一致**：egui 管线没有深度，
>    所以必须拆成"星球 pass（有深度）"+"egui pass（无深度）"两个 pass。
> 4. `glam 0.34` 移除了 `Mat4::look_at_rh` / `perspective_rh`，改用
>    `glam::camera::rh::{view::look_at_mat4, proj::directx::perspective}`（DX 约定 Z∈[0,1]）。
> 5. 工具链踩坑：**不要**用 `Get-Content -Raw | Set-Content` 改 Rust 源码
>    （PowerShell 5.1 按 ANSI 解码会吞掉中文注释后的引号与换行，产生语法错误）。

### M2 — 更高分辨率与 GPU 生成（1.5 天）✅ 已完成
- [x] ~~高度图纹理（R32Float，`FLOAT32_FILTERABLE`）~~（M1 已提前完成）
- [x] ~~顶点着色器采样位移~~（M1 已完成）
- [x] ~~片元实时法线~~（M1 已完成）
- [x] ~~3D 噪声生成初始地形（fBm + ridged）~~（M1 的 CPU 版）
- [x] 地形生成迁移到 GPU compute，CPU 版保留为回退（UI 上可切换）
- [x] 半透明水面（海平面以下的水体着色 + 深度色 + 菲涅耳 + 极地海冰）
- [x] 网格分辨率随显示分辨率自适应（`grid_quads_for`，2 texel/quad，上限 512）
- [x] 帧时间统计（状态栏显示 ms / fps）
- **验收结果**：
  - 2048²×6 GPU 生成 **~16 ms**，1024²×6 **~8.4 ms**；同一分辨率 CPU 回退 2048² 约 5.5 s
  - 旋转时 143 fps（7.0 ms/帧，2048² 显示分辨率，含水面 pass）
  - 水面有可见深度分层（大陆架浅青 / 深海藏青），海面无面边界接缝

> **M2 踩坑记录（重要，后续别再踩）：**
> 1. **六面 dispatch 不能共用一块输出缓冲**：先算完 6 面再统一
>    `copy_buffer_to_texture`，会让 6 个 layer 全是最后一面。
>    必须「每面 dispatch → 立刻 copy 到该层 → 下一面」。
> 2. **R32Float 不能当 storage texture**（`STORAGE_BINDING` 格式支持面窄）。
>    改为 compute 写入行对齐的 storage buffer，再 `copy_buffer_to_texture`
>    进 `texture_2d_array<f32>`。行对齐 = `row_bytes` 按 256 向上取整。
> 3. **storage buffer 绑定上限来自 `max_storage_buffer_binding_size`**（默认 128 MiB，
>    单面约到 5792²）。`TerrainGen::supports(res)` 先判定，超限自动回退 CPU；
>    8192² 需要分块 dispatch 或申请提升 limit（M6 处理）。
> 4. **截图工具会把状态栏裁掉**：`PrintWindow` 从窗口左上角开始画「整窗（含标题栏）」，
>    而 `scripts/cap32.cs` 原来按客户区尺寸建位图 → 内容整体下移一整个标题栏
>    （31px）、底部被裁。现在按整窗尺寸建位图再用 `ClientToScreen` 裁出客户区。
>    排查界面“控件不显示”时先确认截图坐标，别改 UI。
> 5. **`egui::Panel` 的声明顺序 = 切空间的顺序**：底部状态栏要放在左/右面板之前，
>    否则宽度只剩中间那块。

### M3 — 拾取与笔刷光标（0.5 天）✅ 已完成
- [x] 屏幕射线 → 球面求交（解析解 `Ray::sphere_interval`）
- [x] 射线 → 位移表面精化（壳体定界 + 128 段步进 + 24 次二分）
- [x] 贴地圆环光标（外圈 = 笔刷半径，内圈 = 半径×硬度，逐个顶点按高度场贴地）
- [x] CPU 权威高度场 `HeightField`（6 面 × u16 + halo），GPU 生成结果回读进它
- **验收结果**：
  - 光标在山脊/斜坡上严格贴合起伏（单元测试断言每个顶点都在 `半径 + h(dir)` 球面上）
  - 状态栏实时显示光标海拔（`海拔: -19 m`），说明整条拾取链路可用
  - 光标被地形正确遮挡（画在星球 pass 内，深度测试 `LessEqual` + 负 depth bias）
  - 12 个新单测：射线-球解析、台阶地形不穿透、掠射不命中、环的角度/闭合/极点稳定性

> **M3 踩坑记录：**
> 1. **光标必须是几何体，不能是屏幕空间圆**。屏幕圆在山坡上会“飘”，
>    只有逐顶点按高度场贴地才会真正贴合起伏。
> 2. **拾取要先定界再步进**：直接用包围球整条弦去步进，128 段也才 78 km/段，
>    细山脊会被穿透。先与「半径+最低海拔」的内球求交，把搜索区间压到约 20 km 的壳厚，
>    同样段数下精度提高三个数量级。
> 3. **GPU 生成后要回读成 CPU 高度场**：拾取/后续笔刷都读 CPU，
>    不然每帧都要和 GPU 同步。2048² 回读 100 MB + 量化，按面并行后约 70 ms。
> 4. `wgpu 30` 的 `VertexState.buffers` 是 `&[Option<VertexBufferLayout>]`、
>    `get_mapped_range()` 返回 `Result`，别照旧版写法抄。
> 5. 自动化截图时真人手会挪走鼠标 → 加 `FPE_CURSOR="x,y"`（仅 debug）钉住虚拟光标，
>    并把 `PrintWindow` 改成「整窗位图 + `ClientToScreen` 裁剪」，否则底部 31px 会被裁掉。

### M4 — 编辑工具（3 天，核心）
- [ ] `brush.rs`：球面衰减、dab 间距插值、脏矩形
- [ ] Raise / Lower（Shift 反向）
- [ ] Smooth（局部可分离卷积，跨 halo）
- [ ] Flatten（首点锁定目标高度 + 目标面指示）
- [ ] Slope（大圆路径线性插值）
- [ ] Canyon（沿笔画下切，带边缘锐化）
- [ ] 脏矩形局部上传（`write_texture` 子区域）+ 增量法线
- [ ] 笔画级撤销 / 重做（64×64 tile 快照，环形缓冲）
- [ ] UI：笔刷半径（米）、强度、硬度、工具选择
- **验收**：快速拖动不出断点；跨接缝连续；连续刷 5 分钟不崩、不掉帧

### M5 — 导出（1 天）
- [ ] 16-bit PNG（6 面独立）
- [ ] 2:1 经纬图（GPU 逐像素按方向采样，8192×4096 默认）
- [ ] 法线图 / 材质图 / 水体遮罩烘焙
- [ ] 导出预设：高度图 / PBR 组 / 全量
- **验收**：导出的经纬图在 Blender 里贴到球上无明显接缝

### M6 — 自动生成管线（4 天）
- [ ] `terrain.rs`：大陆 + 山脉 + 盆地合成，参数化（种子、海陆比、山脉强度）
- [ ] `tectonics.rs`：球面 Voronoi 板块 + 汇聚边界造山
- [ ] `erosion.rs`：粒子水力侵蚀（rayon 并行，带 halo）
- [ ] `hydrology.rs`：Priority-Flood 填洼 → D8 流向 → 汇流累积 → 河网矢量
- [ ] 河流光栅化（按流量设宽度，U 形下切）
- [ ] `climate.rs`：纬度温度 + 海拔递减 + 雨影效应 → 生物群系
- **验收**：一键生成一个"看起来像真的"的星球，山脉成带、河流汇入海

### M7 — 打磨（2 天）
- [ ] `.fpe` 工程保存/加载
- [ ] 撤销历史可视、快捷键
- [ ] 预设（地球型 / 沙漠型 / 冰封型 / 群岛型）
- [ ] 性能面板（帧时间、脏矩形大小、显存）

### v2 候选
- 局部高精度瓦片（虚拟纹理，支持 C:S 级城市尺度雕刻）
- SDF 叠层（洞穴、悬垂崖壁）
- 材质绘制（手工刷森林/岩石/沙地）
- 大气散射、云层、夜景灯光

---

## 7. 关键算法备忘

### 7.1 球面笔刷

```
p = ray_sphere_hit(ray, planet.radius)
n = normalize(p)
θ_max = radius_m / planet.radius_m

for face in affected_faces(n, θ_max):
    for texel in dirty_rect(face, n, θ_max):
        d = face_uv_to_dir(face, u, v)
        ang = acos(clamp(dot(d, n), -1, 1))
        w = falloff(ang / θ_max, hardness)   // smoothstep / pow
        h[texel] += strength * w * dt
```

要点：
- 衰减基于**真实球面角**，跨接缝天然连续；
- 笔刷沿移动路径按 `dab_spacing = radius_m / 4` 补间；
- 只遍历泥脏矩形，不遍历整面。

### 7.2 坡度工具

1. 第一次点击：记录 `A`（方向 + 高度 `hA`）；
2. 移动/第二次点击：`B`；
3. 对笔刷内每个 texel：把 `d` 投影到大圆 `A→B` 上得到参数 `t`，
   `target = lerp(hA, hB, t)`，然后向 `target` 收敛。

### 7.3 压平工具

点击瞬间在线性高度图上读一次中心高度作为 `target`，整个拖拽周期内保持不变。
UI 上显示一个半透明圆盘或高度线标出 `target`。

### 7.4 导出经纬图

compute shader：每个输出像素反算 `dir`，采样 6 面高度/材质纹理（手工选面 + 双线性），
输出 RGBA16。极点用方向采样自然处理，不需要特殊分支。

---

## 8. 性能预算

| 项 | 目标 | 备注 |
|---|---|---|
| 帧率 | 60 fps @ 2560×1440 | 4070 Ti 余量充足 |
| 单次笔刷 dab | < 2 ms（CPU）/ < 0.5 ms（GPU compute） | 半径 300m @ 8192²/面 |
| 脏矩形上传 | < 1 MB / dab | 子区域 `write_texture` |
| 全球噪声生成（8192²×6） | < 20 s | rayon 并行，含升采样与细节叠加 |
| 侵蚀（2048²×6 生成阶段） | < 40 s | 可接受，离线跑 |
| 常驻显存 | **< 2.5 GB** | 高度图 + CPU 镜像 + mip，见 4.2 |
| 经纬图导出 16384×8192 | < 8 s | GPU compute，逐面烘焙 |

---

## 8.5 国际化（i18n）

- 界面文案**不硬编码**，全部走 `t("key")`；
- 语言包为外部 JSON：`assets/i18n/zh-CN.json`、`assets/i18n/en-US.json`；
- 启动时按系统语言选择，找不到就回退 `zh-CN`；
- v1 只提供中文包，但代码路径与英文包完全一致（英文包可后续补，不需要改代码）；
- 缺失 key 时显示 key 本身并在日志里 warn，方便补翻译。

---

## 9. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| wgpu 版本损坏性升级 | 编译失败 | 锁死版本 + 提交 Cargo.lock |
| R32Float 作为 storage + filterable | 平台差异 | 启动时探测 feature，缺失则回退 RGBA16Float |
| 跨面采样误差 | 接缝可见 | 4px halo + 单元测试（接缝处一致性断言） |
| 8192² 常驻导致显存吃紧 | OOM / 掉帧 | 严格遵守 4.2：法线与反照率不常驻；提供 2048/4096 降档 |
| 8192² 上跑侵蚀太慢 | 迭代慢 | 生成在 2048² 做，再升采样到 8192²（见 4.3） |
| 网格密度不足导致山脊棱角 | 视觉发钝 | 法线贴图补细节 + 后续自适应细分 |
| 单人开发范围膨胀 | 做不完 | 严格按里程碑验收，v2 清单不提前动 |

---

## 10. 决策记录

已确认（2026-12-14）：

- [x] 第一版包含自动生成管线（M0–M6）
- [x] 全球层默认 8192²/面
- [x] 星球半径可配置，默认 6371 km
- [x] 导出格式：2:1 经纬图（主交付）
- [x] UI 双语架构，先挂中文语言包
- [x] 使用 winget 安装 rustup（MSVC 工具链）

待后续决定（不阻塞 M0–M2）：

- [ ] 是否额外导出立方图 6 面（当前计划只做经纬图）
- [ ] 撤销历史深度上限（默认 50 笔）
- [ ] 是否保存自动生成的随机种子到工程文件（默认保存）

