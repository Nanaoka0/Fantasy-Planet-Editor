//! 分面网格生成。
//!
//! 六个面共用同一份顶点布局：顶点不存位置，只由索引隐含 `(x, y)` 网格坐标，
//! 实际位置在顶点着色器里根据 `instance_index`（面号）和高度图算出来。
//!
//! 这样做的收益：
//!  - 顶点缓冲为 0 字节，只有索引缓冲（1024² 网格约 25 MB）；
//!  - 修改高度图不需要重建网格；
//!  - 六个面用一次 instanced draw 画完。

/// 生成 `n × n` 四边形网格的索引缓冲（三角形列表）。
///
/// 顶点排布为 `(n+1) × (n+1)`，行优先，索引 `y * (n+1) + x`。
/// 每个四边形拆成两个三角形。
pub fn grid_indices(n: u32) -> Vec<u32> {
    let w = n + 1;
    let mut idx = Vec::with_capacity((n as usize) * (n as usize) * 6);
    for y in 0..n {
        for x in 0..n {
            let i = y * w + x;
            idx.extend_from_slice(&[i, i + 1, i + w]);
            idx.extend_from_slice(&[i + 1, i + w + 1, i + w]);
        }
    }
    idx
}

/// 网格顶点数（单面）。
pub fn vertex_count(n: u32) -> u32 {
    (n + 1) * (n + 1)
}

/// 根据高度图分辨率选择网格四边形数（单面）。
///
/// 高度图每个 texel 对应 `res` 分之一的面积，网格太粗会把山脊抹平成"团块"，
/// 太细则顶点着色器采样与索引缓冲都浪费。经验值是 **2 texel / quad**，
/// 也就是 `quads = res / 2`；上限 512（8192² 时顶点已足够，细节靠法线补）。
/// 结果对齐到 8 的倍数，便于后续分块处理。
pub fn grid_quads_for(face_res: u32) -> u32 {
    let q = (face_res / 2).clamp(64, 512);
    (q / 8) * 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_count_matches_quads() {
        for n in [1u32, 2, 4, 16] {
            let idx = grid_indices(n);
            assert_eq!(idx.len(), (n * n * 6) as usize);
        }
    }

    #[test]
    fn all_indices_in_range() {
        let n = 8;
        let idx = grid_indices(n);
        let max = vertex_count(n);
        assert!(idx.iter().all(|&i| i < max), "index out of range");
    }

    #[test]
    fn every_triangle_is_non_degenerate() {
        let n = 4;
        let idx = grid_indices(n);
        for tri in idx.chunks(3) {
            assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]);
        }
    }

    /// 每个三角形的几何朝向必须与外法线同向。
    ///
    /// 这条测试用「真实索引顺序 + 真实方向映射」直接算出三角形法线，
    /// 不依赖相机与投影约定。只要六个面都通过，背面剔除就不可能删掉面。
    #[test]
    fn every_triangle_faces_outward() {
        use crate::planet::cube::{dir_from_face_st, Face};

        let n = 4u32;
        let w = n + 1;
        let idx = grid_indices(n);

        for face in Face::ALL {
            let dir_at = |i: u32| {
                let gx = (i % w) as f32;
                let gy = (i / w) as f32;
                let s = gx / n as f32 * 2.0 - 1.0;
                let t = gy / n as f32 * 2.0 - 1.0;
                dir_from_face_st(face, s, t)
            };

            for (k, tri) in idx.chunks(3).enumerate() {
                let a = dir_at(tri[0]);
                let b = dir_at(tri[1]);
                let c = dir_at(tri[2]);
                let normal = (b - a).cross(c - a);
                let area = normal.length();
                assert!(area > 1e-9, "{face:?} 第 {k} 个三角形退化");
                // 与面中心方向比较：必然同向，否则整面会被剔除
                let outward = normal.dot(face.normal());
                assert!(
                    outward > 0.0,
                    "{face:?} 第 {k} 个三角形朝内（outward={outward}），会被背面剔除"
                );
            }
        }
    }

    #[test]
    fn grid_quads_follow_texture_resolution() {
        // 2 texel / quad
        assert_eq!(grid_quads_for(512), 256);
        assert_eq!(grid_quads_for(1024), 512);
        // 上下限
        assert_eq!(grid_quads_for(16), 64);
        assert_eq!(grid_quads_for(8192), 512);
        // 始终 8 的倍数且不超过 512
        for res in [256u32, 384, 512, 768, 1024, 2048] {
            let q = grid_quads_for(res);
            assert_eq!(q % 8, 0, "res={res} quads={q}");
            assert!((64..=512).contains(&q));
        }
    }

    #[test]
    fn grid_covers_all_cells() {
        // 每个格子必须恰好被 6 个索引覆盖（两个三角形）
        let n = 4;
        let idx = grid_indices(n);
        let w = n + 1;
        let mut seen = vec![0u32; vertex_count(n) as usize];
        for &i in &idx {
            seen[i as usize] += 1;
        }
        // 所有顶点都必须被至少一个三角形引用（没有孤立顶点）
        assert!(seen.iter().all(|&c| c > 0));
        // 索引总数 = 引用总数
        assert_eq!(
            seen.iter().map(|&c| c as usize).sum::<usize>(),
            idx.len()
        );
        // 左下角只出现在第一个格子的第一个三角形里
        assert_eq!(seen[0], 1);
        // 右上角 (x=n, y=n) 只属于最后一个格子的第二个三角形
        assert_eq!(seen[vertex_count(n) as usize - 1], 1);
        // 右下角 (x=n, y=0) 属于最后一个格子的两个三角形
        assert_eq!(seen[w as usize - 1], 2);
    }
}
