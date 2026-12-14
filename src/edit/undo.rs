//! 笔画级撤销 / 重做。
//!
//! 粒度是 **64×64 tile**：一次拖动（stroke）开始时按需快照被碰到的 tile，
//! 松手后整笔作为一个撤销单元入栈。这样：
//!
//!  - 内存只跟「笔刷扫过的面积」有关，与星球总分辨率无关；
//!  - 撤销是精确的（不做「反向施加笔刷」这种近似，重刷也回不到原值）；
//!  - 一次撤销 = 一次区域上传，不需要重建整张高度图。

use std::collections::HashSet;

use crate::planet::cube::Face;
use crate::planet::height::{DirtyRect, HeightField};

/// 撤销粒度（像素）。64 的平方 × 2 字节 = 8 KB/tile。
pub const TILE: u32 = 64;

/// 撤销栈默认内存上限。够几十~几百笔，8192² 下也不会失控。
pub const DEFAULT_LIMIT_BYTES: usize = 256 * 1024 * 1024;

/// 一块 tile 的快照。
#[derive(Clone, Debug)]
pub struct TileSnapshot {
    pub face: Face,
    pub rect: DirtyRect,
    pub data: Vec<u16>,
}

impl TileSnapshot {
    fn bytes(&self) -> usize {
        std::mem::size_of::<DirtyRect>() + self.data.len() * 2 + 8
    }
}

/// 一次拖动产生的全部快照。
#[derive(Clone, Debug, Default)]
pub struct Stroke {
    pub tiles: Vec<TileSnapshot>,
}

impl Stroke {
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.tiles.iter().map(TileSnapshot::bytes).sum()
    }
}

/// 拖动过程中的快照收集器：同一 tile 只存一次（存的是**第一次被碰到之前**的数据）。
#[derive(Default)]
pub struct StrokeRecorder {
    seen: HashSet<(u8, u32, u32)>,
    stroke: Stroke,
}

impl StrokeRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// 在修改 `rect` 之前调用。`rect` 是本次 dab 在该面上的脏矩形。
    pub fn capture(&mut self, field: &HeightField, face: Face, rect: DirtyRect) {
        if rect.is_empty() {
            return;
        }
        let res = field.res();
        for tile in rect.clamp_to(res).tiles(TILE) {
            let key = (face as u8, tile.x0 / TILE, tile.y0 / TILE);
            if !self.seen.insert(key) {
                continue;
            }
            let data = field.face(face).read_region(tile);
            self.stroke.tiles.push(TileSnapshot {
                face,
                rect: tile,
                data,
            });
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stroke.is_empty()
    }

    pub fn finish(self) -> Stroke {
        self.stroke
    }
}

/// 撤销/重做栈。
#[derive(Debug)]
pub struct UndoStack {
    undo: Vec<Stroke>,
    redo: Vec<Stroke>,
    limit_bytes: usize,
    bytes: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(DEFAULT_LIMIT_BYTES)
    }
}

impl UndoStack {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            limit_bytes,
            bytes: 0,
        }
    }

    /// 一次拖动结束后入栈（同时清空重做分支）。
    pub fn record(&mut self, stroke: Stroke) {
        if stroke.is_empty() {
            return;
        }
        self.bytes += stroke.bytes();
        self.undo.push(stroke);
        self.clear_redo();
        self.trim();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// 当前可撤销的笔画数。
    pub fn len(&self) -> usize {
        self.undo.len()
    }

    pub fn is_empty(&self) -> bool {
        self.undo.is_empty()
    }

    /// 丢弃全部历史。重新生成地形时必须调用：旧快照对新地形没有意义，
    /// 撤销回去会得到一张「拼了一半」的图。
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.bytes = 0;
    }

    /// 撤销一步，返回需要重新上传的矩形列表。
    pub fn undo(&mut self, field: &mut HeightField) -> Option<Vec<(Face, DirtyRect)>> {
        let stroke = self.undo.pop()?;
        // 先把「撤销前」的状态存下来，供重做用
        let inverse = snapshot_of(field, &stroke);
        restore(field, &stroke);

        self.bytes = self.bytes.saturating_sub(stroke.bytes());
        let dirty = dirty_of(&stroke);
        self.bytes += inverse.bytes();
        self.redo.push(inverse);
        Some(dirty)
    }

    /// 重做一步，返回需要重新上传的矩形列表。
    pub fn redo(&mut self, field: &mut HeightField) -> Option<Vec<(Face, DirtyRect)>> {
        let stroke = self.redo.pop()?;
        let inverse = snapshot_of(field, &stroke);
        restore(field, &stroke);

        self.bytes = self.bytes.saturating_sub(stroke.bytes());
        let dirty = dirty_of(&stroke);
        self.bytes += inverse.bytes();
        self.undo.push(inverse);
        Some(dirty)
    }

    fn clear_redo(&mut self) {
        for s in self.redo.drain(..) {
            self.bytes = self.bytes.saturating_sub(s.bytes());
        }
    }

    /// 超预算时丢掉最老的撤销步（重做分支不受影响）。
    fn trim(&mut self) {
        while self.bytes > self.limit_bytes && self.undo.len() > 1 {
            if let Some(old) = self.undo.first() {
                self.bytes = self.bytes.saturating_sub(old.bytes());
            }
            self.undo.remove(0);
        }
    }
}

/// 以 `stroke` 的 tile 布局，快照当前场里的数据（即「相反方向」的一步）。
fn snapshot_of(field: &HeightField, stroke: &Stroke) -> Stroke {
    Stroke {
        tiles: stroke
            .tiles
            .iter()
            .map(|t| TileSnapshot {
                face: t.face,
                rect: t.rect,
                data: field.face(t.face).read_region(t.rect),
            })
            .collect(),
    }
}

fn restore(field: &mut HeightField, stroke: &Stroke) {
    for tile in &stroke.tiles {
        field
            .face_mut(tile.face)
            .write_region(tile.rect, &tile.data);
    }
}

fn dirty_of(stroke: &Stroke) -> Vec<(Face, DirtyRect)> {
    stroke
        .tiles
        .iter()
        .map(|t| (t.face, t.rect))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::apply::{apply_dab_recorded, DabStrength, StrokeCtx};
    use crate::edit::brush::Brush;
    use crate::edit::tool::Tool;
    use crate::planet::height::HeightRange;
    use glam::Vec3;

    const R: f32 = 6_371_000.0;

    fn paint(field: &mut HeightField, rec: &mut StrokeRecorder, center: Vec3, meters: f32) {
        let brush = Brush {
            radius_m: 400_000.0,
            strength: 200.0,
            hardness: 0.4,
        };
        let ctx = StrokeCtx::start(center, field.height_m(center));
        // 快照在 `apply_dab_recorded` 内部、写入之前完成
        apply_dab_recorded(
            field,
            Tool::Raise,
            &brush,
            R,
            center,
            DabStrength { meters, mix: 0.0 },
            &ctx,
            Some(rec),
        );
    }

    fn snapshot_all(field: &HeightField) -> Vec<Vec<u16>> {
        Face::ALL
            .iter()
            .map(|f| field.face(*f).read_region(DirtyRect { x0: 0, y0: 0, x1: field.res(), y1: field.res() }))
            .collect()
    }

    #[test]
    fn undo_restores_exact_bytes() {
        let mut field = HeightField::new(128, 4);
        let before = snapshot_all(&field);

        let mut rec = StrokeRecorder::new();
        paint(&mut field, &mut rec, Vec3::Z, 80.0);
        paint(&mut field, &mut rec, Vec3::Z, 80.0);
        assert_ne!(snapshot_all(&field), before, "笔刷没生效？");

        let stroke = rec.finish();
        assert!(!stroke.is_empty());

        let mut stack = UndoStack::default();
        stack.record(stroke);
        assert!(stack.can_undo());

        let dirty = stack.undo(&mut field).expect("应当能撤销");
        assert!(!dirty.is_empty());
        assert_eq!(snapshot_all(&field), before, "撤销没有精确还原");
        assert!(stack.can_redo());
    }

    #[test]
    fn redo_reapplies_the_stroke() {
        let mut field = HeightField::new(128, 4);
        let before = snapshot_all(&field);

        let mut rec = StrokeRecorder::new();
        paint(&mut field, &mut rec, Vec3::new(1.0, 0.5, 0.2).normalize(), 60.0);
        let after = snapshot_all(&field);
        let mut stack = UndoStack::default();
        stack.record(rec.finish());

        stack.undo(&mut field).unwrap();
        assert_eq!(snapshot_all(&field), before);

        stack.redo(&mut field).unwrap();
        assert_eq!(snapshot_all(&field), after, "重做没有还原笔刷结果");
    }

    #[test]
    fn new_stroke_clears_redo_branch() {
        let mut field = HeightField::new(64, 4);
        let mut rec = StrokeRecorder::new();
        paint(&mut field, &mut rec, Vec3::Z, 30.0);
        let mut stack = UndoStack::default();
        stack.record(rec.finish());
        stack.undo(&mut field).unwrap();
        assert!(stack.can_redo());

        let mut rec = StrokeRecorder::new();
        paint(&mut field, &mut rec, Vec3::X, 30.0);
        stack.record(rec.finish());
        assert!(!stack.can_redo(), "新笔画应清空重做分支");
    }

    #[test]
    fn recorder_does_not_duplicate_tiles() {
        let mut field = HeightField::new(128, 4);
        let mut rec = StrokeRecorder::new();
        // 同一位置刷 30 次，tile 只应快照一次
        for _ in 0..30 {
            paint(&mut field, &mut rec, Vec3::Z, 5.0);
        }
        let stroke = rec.finish();
        let mut keys = HashSet::new();
        for t in &stroke.tiles {
            assert!(
                keys.insert((t.face as u8, t.rect.x0, t.rect.y0)),
                "tile 被重复快照"
            );
        }
    }

    #[test]
    fn stack_respects_memory_limit() {
        let mut field = HeightField::new(64, 4);
        let mut stack = UndoStack::new(64 * 64 * 2 * 2); // 只够两三个 tile
        for i in 0..20 {
            let mut rec = StrokeRecorder::new();
            let dir = Vec3::new(i as f32, 1.0, 0.3).normalize();
            paint(&mut field, &mut rec, dir, 10.0);
            stack.record(rec.finish());
        }
        assert!(stack.bytes() <= 64 * 64 * 2 * 2 + 4096, "超出预算");
        assert!(stack.can_undo(), "至少保留一步");
    }

    #[test]
    fn undo_keeps_heights_quantized_in_range() {
        let mut field = HeightField::new(64, 4);
        let mut rec = StrokeRecorder::new();
        paint(&mut field, &mut rec, Vec3::Z, 50.0);
        let mut stack = UndoStack::default();
        stack.record(rec.finish());
        stack.undo(&mut field).unwrap();
        // 全部还原成 0（HeightRange::DEFAULT 的最低值）
        assert!(field.height_m(Vec3::Z) < -10_000.0);
        assert_eq!(
            field.range().to_meters(0),
            HeightRange::DEFAULT.to_meters(0)
        );
    }
}
