use std::cmp::Ordering;
use std::collections::HashMap;

use crate::core::types::{BoundingBox, DetectedLanguage, OcrBubble, ReadingDirection};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedLine {
    pub bbox: BoundingBox,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedBlock {
    pub bbox: BoundingBox,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupedBubble {
    pub id: usize,
    pub bbox: BoundingBox,
    pub is_vertical: bool,
    pub line_boxes: Vec<BoundingBox>,
    pub confidence: f32,
}

pub trait HasBboxMut {
    fn bbox(&self) -> &BoundingBox;
    fn set_id(&mut self, id: usize);
}

impl HasBboxMut for GroupedBubble {
    fn bbox(&self) -> &BoundingBox {
        &self.bbox
    }

    fn set_id(&mut self, id: usize) {
        self.id = id;
    }
}

impl HasBboxMut for OcrBubble {
    fn bbox(&self) -> &BoundingBox {
        &self.bbox
    }

    fn set_id(&mut self, id: usize) {
        self.id = id;
    }
}

pub fn group_lines_into_bubbles(
    blocks: &[DetectedBlock],
    lines: &[DetectedLine],
    image_width: u32,
    image_height: u32,
) -> Vec<GroupedBubble> {
    if image_width == 0 || image_height == 0 {
        return Vec::new();
    }

    let img_w = image_width as f32;
    let img_h = image_height as f32;

    let clean_blocks = deduplicate_blocks(
        blocks
            .iter()
            .filter_map(|b| {
                clamp_valid_box(&b.bbox, img_w, img_h).map(|bbox| DetectedBlock {
                    bbox,
                    score: sanitize_score(b.score),
                })
            })
            .collect(),
        0.70,
    );

    let clean_lines = deduplicate_lines(
        lines
            .iter()
            .filter_map(|l| {
                clamp_valid_box(&l.bbox, img_w, img_h).map(|bbox| DetectedLine {
                    bbox,
                    score: sanitize_score(l.score),
                })
            })
            .collect(),
        0.75,
    );

    if clean_lines.is_empty() {
        return Vec::new();
    }

    let mut assigned_lines: Vec<Vec<DetectedLine>> = vec![Vec::new(); clean_blocks.len()];
    let mut orphan_lines: Vec<DetectedLine> = Vec::new();

    for line in &clean_lines {
        let mut best_idx: Option<usize> = None;
        let mut best_ioa = 0.0f32;
        let mut best_score = -1.0f32;
        let mut best_dist = f32::INFINITY;

        let lcx = line.bbox.x + line.bbox.width * 0.5;
        let lcy = line.bbox.y + line.bbox.height * 0.5;

        for (b_idx, blk) in clean_blocks.iter().enumerate() {
            let ioa = bbox_ioa(&line.bbox, &blk.bbox);
            let pad = (0.12 * blk.bbox.width.min(blk.bbox.height)).clamp(4.0, 16.0);
            let center_in_expanded = lcx >= (blk.bbox.x - pad)
                && lcx <= (blk.bbox.x + blk.bbox.width + pad)
                && lcy >= (blk.bbox.y - pad)
                && lcy <= (blk.bbox.y + blk.bbox.height + pad);

            let eligible = ioa >= 0.45 || (center_in_expanded && ioa >= 0.25);
            if !eligible {
                continue;
            }

            let bcx = blk.bbox.x + blk.bbox.width * 0.5;
            let bcy = blk.bbox.y + blk.bbox.height * 0.5;
            let dist = (lcx - bcx).hypot(lcy - bcy);

            let better = match best_idx {
                None => true,
                Some(_) => {
                    if (ioa - best_ioa).abs() > 1e-4 {
                        ioa > best_ioa
                    } else if (blk.score - best_score).abs() > 1e-4 {
                        blk.score > best_score
                    } else {
                        dist < best_dist
                    }
                }
            };

            if better {
                best_idx = Some(b_idx);
                best_ioa = ioa;
                best_score = blk.score;
                best_dist = dist;
            }
        }

        if let Some(idx) = best_idx {
            assigned_lines[idx].push(*line);
        } else {
            orphan_lines.push(*line);
        }
    }

    let mut bubbles: Vec<GroupedBubble> = Vec::new();

    for (blk, lines_in_blk) in clean_blocks.iter().zip(assigned_lines.into_iter()) {
        if lines_in_blk.is_empty() {
            continue;
        }
        let mut bbox = blk.bbox;
        let mut line_boxes: Vec<BoundingBox> = Vec::with_capacity(lines_in_blk.len());
        let mut score_sum = 0.0f32;
        for l in &lines_in_blk {
            bbox = union_bbox(&bbox, &l.bbox);
            line_boxes.push(l.bbox);
            score_sum += l.score;
        }
        bbox = clamp_box_to_bounds(&bbox, img_w, img_h);
        let is_vertical = classify_is_vertical(&bbox, &line_boxes);
        sort_line_boxes(&mut line_boxes, is_vertical);
        let mean_line_score = score_sum / lines_in_blk.len() as f32;
        let confidence = (0.65 * blk.score + 0.35 * mean_line_score).clamp(0.0, 1.0);

        bubbles.push(GroupedBubble {
            id: 0,
            bbox,
            is_vertical,
            line_boxes,
            confidence,
        });
    }

    if !orphan_lines.is_empty() {
        let orphan_clusters = cluster_orphan_lines(&orphan_lines, img_w, img_h);
        bubbles.extend(orphan_clusters);
    }

    // Default initial ordering before language-specific ReadingDirection is finalized
    sort_bubbles_in_reading_order(&mut bubbles, ReadingDirection::ComicLtr);
    bubbles
}

pub fn classify_is_vertical(bubble_bbox: &BoundingBox, line_boxes: &[BoundingBox]) -> bool {
    let mut vert_weight = 0.0f32;
    let mut horiz_weight = 0.0f32;

    for line in line_boxes {
        let w = line.width.max(0.0);
        let h = line.height.max(0.0);
        let area = w * h;
        if area <= 0.0 {
            continue;
        }
        if h > 1.35 * w {
            vert_weight += area;
        } else if w > 1.35 * h {
            horiz_weight += area;
        }
    }

    if vert_weight > horiz_weight * 1.1 {
        true
    } else if horiz_weight > vert_weight * 1.1 {
        false
    } else {
        bubble_bbox.height > 1.35 * bubble_bbox.width
    }
}

pub fn sort_line_boxes(line_boxes: &mut [BoundingBox], is_vertical: bool) {
    if line_boxes.len() <= 1 {
        return;
    }

    if is_vertical {
        let mut widths: Vec<f32> = line_boxes.iter().map(|b| b.width.max(1.0)).collect();
        let tol = 0.45 * median_f32(&mut widths);

        // Sort right-to-left by center_x descending first, then cluster into columns.
        let mut sorted = line_boxes.to_vec();
        sorted.sort_by(|a, b| {
            let acx = a.x + a.width * 0.5;
            let bcx = b.x + b.width * 0.5;
            bcx.partial_cmp(&acx)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(Ordering::Equal))
        });

        let mut bands: Vec<(f32, Vec<BoundingBox>)> = Vec::new();
        for b in sorted {
            let cx = b.x + b.width * 0.5;
            if let Some((band_cx, items)) = bands.last_mut()
                && (*band_cx - cx).abs() <= tol
            {
                let n = items.len() as f32;
                *band_cx = (*band_cx * n + cx) / (n + 1.0);
                items.push(b);
                continue;
            }
            bands.push((cx, vec![b]));
        }

        let mut out_idx = 0;
        for (_, mut col) in bands {
            col.sort_by(|a, b| {
                let acy = a.y + a.height * 0.5;
                let bcy = b.y + b.height * 0.5;
                acy.partial_cmp(&bcy).unwrap_or(Ordering::Equal)
            });
            for b in col {
                line_boxes[out_idx] = b;
                out_idx += 1;
            }
        }
    } else {
        let mut heights: Vec<f32> = line_boxes.iter().map(|b| b.height.max(1.0)).collect();
        let tol = 0.45 * median_f32(&mut heights);

        let mut sorted = line_boxes.to_vec();
        sorted.sort_by(|a, b| {
            let acy = a.y + a.height * 0.5;
            let bcy = b.y + b.height * 0.5;
            acy.partial_cmp(&bcy)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(Ordering::Equal))
        });

        let mut bands: Vec<(f32, Vec<BoundingBox>)> = Vec::new();
        for b in sorted {
            let cy = b.y + b.height * 0.5;
            if let Some((band_cy, items)) = bands.last_mut()
                && (cy - *band_cy).abs() <= tol
            {
                let n = items.len() as f32;
                *band_cy = (*band_cy * n + cy) / (n + 1.0);
                items.push(b);
                continue;
            }
            bands.push((cy, vec![b]));
        }

        let mut out_idx = 0;
        for (_, mut row) in bands {
            row.sort_by(|a, b| {
                let acx = a.x + a.width * 0.5;
                let bcx = b.x + b.width * 0.5;
                acx.partial_cmp(&bcx).unwrap_or(Ordering::Equal)
            });
            for b in row {
                line_boxes[out_idx] = b;
                out_idx += 1;
            }
        }
    }
}

pub fn determine_reading_direction(
    dominant_lang: &DetectedLanguage,
    bubbles: &[OcrBubble],
) -> ReadingDirection {
    match dominant_lang {
        DetectedLanguage::Japanese => ReadingDirection::MangaRtl,
        DetectedLanguage::English
        | DetectedLanguage::Korean
        | DetectedLanguage::Russian
        | DetectedLanguage::Other(_) => ReadingDirection::ComicLtr,
        DetectedLanguage::Chinese => {
            let mut vert_count = 0usize;
            let mut horiz_count = 0usize;
            for b in bubbles {
                if b.is_vertical {
                    vert_count += 1;
                } else {
                    horiz_count += 1;
                }
            }
            if vert_count > horiz_count {
                ReadingDirection::MangaRtl
            } else {
                ReadingDirection::ComicLtr
            }
        }
        DetectedLanguage::Auto => {
            let mut vert_area = 0.0f32;
            let mut horiz_area = 0.0f32;
            for b in bubbles {
                let area = (b.bbox.width * b.bbox.height).max(0.0);
                if b.is_vertical {
                    vert_area += area;
                } else {
                    horiz_area += area;
                }
            }
            if vert_area > horiz_area {
                ReadingDirection::MangaRtl
            } else {
                ReadingDirection::ComicLtr
            }
        }
    }
}

pub fn sort_bubbles_in_reading_order<T: HasBboxMut + Clone>(
    items: &mut [T],
    direction: ReadingDirection,
) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        items[0].set_id(0);
        return;
    }

    let mut heights: Vec<f32> = items.iter().map(|i| i.bbox().height.max(1.0)).collect();
    let median_h = median_f32(&mut heights);

    let mut indexed: Vec<(usize, BoundingBox)> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (idx, *item.bbox()))
        .collect();
    indexed.sort_by(|(_, a), (_, b)| {
        a.y.partial_cmp(&b.y)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(Ordering::Equal))
    });

    struct Band {
        y_min: f32,
        y_max: f32,
        cy_sum: f32,
        entries: Vec<(usize, BoundingBox)>,
    }

    let mut bands: Vec<Band> = Vec::new();
    for (idx, bbox) in indexed {
        let b_y1 = bbox.y;
        let b_y2 = bbox.y + bbox.height;
        let b_cy = bbox.y + bbox.height * 0.5;

        let joins_last = if let Some(band) = bands.last() {
            let band_h = (band.y_max - band.y_min).max(1.0);
            let min_h = bbox.height.max(1.0).min(band_h);
            let y_ov = (band.y_max.min(b_y2) - band.y_min.max(b_y1)).max(0.0);
            let band_cy = band.cy_sum / band.entries.len() as f32;
            y_ov >= 0.35 * min_h || (b_cy - band_cy).abs() <= 0.5 * median_h
        } else {
            false
        };

        if joins_last {
            let band = bands.last_mut().expect("checked last");
            band.y_min = band.y_min.min(b_y1);
            band.y_max = band.y_max.max(b_y2);
            band.cy_sum += b_cy;
            band.entries.push((idx, bbox));
        } else {
            bands.push(Band {
                y_min: b_y1,
                y_max: b_y2,
                cy_sum: b_cy,
                entries: vec![(idx, bbox)],
            });
        }
    }

    let mut ordered_indices = Vec::with_capacity(items.len());
    for mut band in bands {
        band.entries.sort_by(|(_, a), (_, b)| {
            let acx = a.x + a.width * 0.5;
            let bcx = b.x + b.width * 0.5;
            let acy = a.y + a.height * 0.5;
            let bcy = b.y + b.height * 0.5;
            let x_ord = match direction {
                ReadingDirection::MangaRtl => bcx.partial_cmp(&acx).unwrap_or(Ordering::Equal),
                ReadingDirection::ComicLtr => acx.partial_cmp(&bcx).unwrap_or(Ordering::Equal),
            };
            x_ord.then_with(|| acy.partial_cmp(&bcy).unwrap_or(Ordering::Equal))
        });
        for (idx, _) in band.entries {
            ordered_indices.push(idx);
        }
    }

    let snapshot = items.to_vec();
    for (new_id, orig_idx) in ordered_indices.into_iter().enumerate() {
        items[new_id] = snapshot[orig_idx].clone();
        items[new_id].set_id(new_id);
    }
}

const ORPHAN_LINE_MIN_SCORE: f32 = 0.65;

fn cluster_orphan_lines(lines: &[DetectedLine], img_w: f32, img_h: f32) -> Vec<GroupedBubble> {
    let lines: Vec<DetectedLine> = lines
        .iter()
        .copied()
        .filter(|l| l.score >= ORPHAN_LINE_MIN_SCORE)
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let n = lines.len();
    let mut parent: Vec<usize> = (0..n).collect();

    for i in 0..n {
        for j in (i + 1)..n {
            if orphan_lines_compatible(&lines[i].bbox, &lines[j].bbox) {
                uf_union(&mut parent, i, j);
            }
        }
    }

    let mut groups: HashMap<usize, Vec<DetectedLine>> = HashMap::new();
    for (idx, line) in lines.iter().enumerate() {
        let root = uf_find(&mut parent, idx);
        groups.entry(root).or_default().push(*line);
    }

    let mut bubbles = Vec::with_capacity(groups.len());
    for (_, group) in groups {
        let mut union = group[0].bbox;
        let mut score_sum = 0.0f32;
        let mut line_boxes = Vec::with_capacity(group.len());
        for l in &group {
            union = union_bbox(&union, &l.bbox);
            score_sum += l.score;
            line_boxes.push(l.bbox);
        }
        let padded = BoundingBox {
            x: (union.x - 2.0).max(0.0),
            y: (union.y - 2.0).max(0.0),
            width: ((union.x + union.width + 2.0).min(img_w) - (union.x - 2.0).max(0.0)).max(1.0),
            height: ((union.y + union.height + 2.0).min(img_h) - (union.y - 2.0).max(0.0))
                .max(1.0),
        };
        let is_vertical = classify_is_vertical(&padded, &line_boxes);
        sort_line_boxes(&mut line_boxes, is_vertical);
        let confidence = (score_sum / group.len() as f32).clamp(0.0, 1.0);
        bubbles.push(GroupedBubble {
            id: 0,
            bbox: padded,
            is_vertical,
            line_boxes,
            confidence,
        });
    }
    bubbles
}

fn orphan_lines_compatible(a: &BoundingBox, b: &BoundingBox) -> bool {
    let a_vert = a.height > 1.35 * a.width;
    let b_vert = b.height > 1.35 * b.width;
    let a_horiz = a.width > 1.35 * a.height;
    let b_horiz = b.width > 1.35 * b.height;

    if (a_vert && b_horiz) || (a_horiz && b_vert) {
        return false;
    }

    let x_gap = interval_gap(a.x, a.x + a.width, b.x, b.x + b.width);
    let y_gap = interval_gap(a.y, a.y + a.height, b.y, b.y + b.height);
    let x_ov = interval_overlap(a.x, a.x + a.width, b.x, b.x + b.width);
    let y_ov = interval_overlap(a.y, a.y + a.height, b.y, b.y + b.height);

    if a_vert || b_vert {
        let max_w = a.width.max(b.width);
        let min_h = a.height.min(b.height);
        let min_w = a.width.min(b.width);
        (x_gap <= 1.25 * max_w && y_ov >= 0.35 * min_h)
            || (y_gap <= 0.50 * min_h && x_ov >= 0.35 * min_w)
    } else if a_horiz || b_horiz {
        let max_h = a.height.max(b.height);
        let min_w = a.width.min(b.width);
        y_gap <= 1.10 * max_h && x_ov >= 0.30 * min_w
    } else {
        // Two near-square fragments (e.g. two small adjacent kana glyphs)
        let max_dim = a.width.max(a.height).max(b.width).max(b.height);
        (x_gap <= 0.9 * max_dim && y_ov > 0.0) || (y_gap <= 0.9 * max_dim && x_ov > 0.0)
    }
}

fn deduplicate_blocks(mut blocks: Vec<DetectedBlock>, iou_thresh: f32) -> Vec<DetectedBlock> {
    blocks.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
    });
    let mut keep: Vec<DetectedBlock> = Vec::with_capacity(blocks.len());
    for cand in blocks {
        if keep
            .iter()
            .all(|k| bbox_iou(&cand.bbox, &k.bbox) < iou_thresh)
        {
            keep.push(cand);
        }
    }
    keep
}

fn deduplicate_lines(mut lines: Vec<DetectedLine>, iou_thresh: f32) -> Vec<DetectedLine> {
    lines.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
    });
    let mut keep: Vec<DetectedLine> = Vec::with_capacity(lines.len());
    for cand in lines {
        if keep
            .iter()
            .all(|k| bbox_iou(&cand.bbox, &k.bbox) < iou_thresh)
        {
            keep.push(cand);
        }
    }
    keep
}

fn clamp_valid_box(b: &BoundingBox, img_w: f32, img_h: f32) -> Option<BoundingBox> {
    if !b.x.is_finite() || !b.y.is_finite() || !b.width.is_finite() || !b.height.is_finite() {
        return None;
    }
    let x1 = b.x.clamp(0.0, img_w);
    let y1 = b.y.clamp(0.0, img_h);
    let x2 = (b.x + b.width).clamp(0.0, img_w);
    let y2 = (b.y + b.height).clamp(0.0, img_h);
    let w = x2 - x1;
    let h = y2 - y1;
    if w < 2.0 || h < 2.0 || (w * h) < 16.0 {
        return None;
    }
    Some(BoundingBox {
        x: x1,
        y: y1,
        width: w,
        height: h,
    })
}

fn clamp_box_to_bounds(b: &BoundingBox, img_w: f32, img_h: f32) -> BoundingBox {
    let x1 = b.x.clamp(0.0, img_w);
    let y1 = b.y.clamp(0.0, img_h);
    let x2 = (b.x + b.width).clamp(0.0, img_w);
    let y2 = (b.y + b.height).clamp(0.0, img_h);
    BoundingBox {
        x: x1,
        y: y1,
        width: (x2 - x1).max(1.0),
        height: (y2 - y1).max(1.0),
    }
}

fn union_bbox(a: &BoundingBox, b: &BoundingBox) -> BoundingBox {
    let x1 = a.x.min(b.x);
    let y1 = a.y.min(b.y);
    let x2 = (a.x + a.width).max(b.x + b.width);
    let y2 = (a.y + a.height).max(b.y + b.height);
    BoundingBox {
        x: x1,
        y: y1,
        width: (x2 - x1).max(0.0),
        height: (y2 - y1).max(0.0),
    }
}

fn sanitize_score(score: f32) -> f32 {
    if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn bbox_intersection_area(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = (a.x + a.width).min(b.x + b.width);
    let y2 = (a.y + a.height).min(b.y + b.height);
    (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
}

fn bbox_iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let inter = bbox_intersection_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width * a.height).max(0.0);
    let area_b = (b.width * b.height).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn bbox_ioa(inner: &BoundingBox, outer: &BoundingBox) -> f32 {
    let area = (inner.width * inner.height).max(0.0);
    if area <= 0.0 {
        return 0.0;
    }
    bbox_intersection_area(inner, outer) / area
}

fn interval_overlap(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

fn interval_gap(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    if a1 < b0 {
        b0 - a1
    } else if b1 < a0 {
        a0 - b1
    } else {
        0.0
    }
}

fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 1.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bb(x: f32, y: f32, width: f32, height: f32) -> BoundingBox {
        BoundingBox {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn groups_vertical_columns_rtl_and_drops_empty_blk() {
        let blocks = vec![
            DetectedBlock {
                bbox: bb(600.0, 120.0, 220.0, 280.0),
                score: 0.95,
            },
            DetectedBlock {
                bbox: bb(90.0, 200.0, 220.0, 280.0),
                score: 0.94,
            },
            DetectedBlock {
                bbox: bb(400.0, 600.0, 180.0, 180.0),
                score: 0.80,
            }, // empty art false-positive
        ];
        let lines = vec![
            DetectedLine {
                bbox: bb(630.0, 150.0, 36.0, 210.0),
                score: 0.9,
            },
            DetectedLine {
                bbox: bb(690.0, 150.0, 36.0, 210.0),
                score: 0.9,
            },
            DetectedLine {
                bbox: bb(750.0, 150.0, 36.0, 210.0),
                score: 0.9,
            },
            DetectedLine {
                bbox: bb(120.0, 230.0, 36.0, 210.0),
                score: 0.9,
            },
            DetectedLine {
                bbox: bb(180.0, 230.0, 36.0, 210.0),
                score: 0.9,
            },
            DetectedLine {
                bbox: bb(240.0, 230.0, 36.0, 210.0),
                score: 0.9,
            },
        ];

        let mut grouped = group_lines_into_bubbles(&blocks, &lines, 1000, 1400);
        assert_eq!(grouped.len(), 2);
        sort_bubbles_in_reading_order(&mut grouped, ReadingDirection::MangaRtl);
        assert!(grouped[0].bbox.x > grouped[1].bbox.x);
        assert!(grouped[0].is_vertical);
        assert_eq!(grouped[0].line_boxes.len(), 3);
        // Rightmost column first inside bubble
        assert!(grouped[0].line_boxes[0].x > grouped[0].line_boxes[1].x);
        assert!(grouped[0].line_boxes[1].x > grouped[0].line_boxes[2].x);
    }

    #[test]
    fn mixed_en_tall_horizontal_bubble_classified_horizontal() {
        let bubble = bb(670.0, 95.0, 210.0, 410.0);
        let lines = vec![
            bb(685.0, 120.0, 180.0, 34.0),
            bb(685.0, 175.0, 140.0, 34.0),
            bb(685.0, 230.0, 170.0, 34.0),
            bb(685.0, 285.0, 130.0, 34.0),
        ];
        assert!(!classify_is_vertical(&bubble, &lines));
    }

    #[test]
    fn reading_direction_ja_horiz_is_rtl_and_zh_depends_on_orientation() {
        let horiz_bubble = OcrBubble {
            id: 0,
            bbox: bb(100.0, 100.0, 200.0, 80.0),
            is_vertical: false,
            raw_text: String::new(),
            detected_language: DetectedLanguage::Auto,
            confidence: 0.9,
            line_boxes: vec![],
        };
        let vert_bubble = OcrBubble {
            is_vertical: true,
            bbox: bb(100.0, 100.0, 80.0, 200.0),
            ..horiz_bubble.clone()
        };

        assert_eq!(
            determine_reading_direction(&DetectedLanguage::Japanese, &[horiz_bubble.clone()]),
            ReadingDirection::MangaRtl
        );
        assert_eq!(
            determine_reading_direction(&DetectedLanguage::English, &[vert_bubble.clone()]),
            ReadingDirection::ComicLtr
        );
        assert_eq!(
            determine_reading_direction(&DetectedLanguage::Chinese, &[vert_bubble.clone()]),
            ReadingDirection::MangaRtl
        );
        assert_eq!(
            determine_reading_direction(&DetectedLanguage::Chinese, &[horiz_bubble.clone()]),
            ReadingDirection::ComicLtr
        );
        // Tie-break (1 vertical + 1 horizontal, even with larger vertical area) -> ComicLtr
        let larger_vert = OcrBubble {
            bbox: bb(660.0, 100.0, 230.0, 370.0),
            ..vert_bubble
        };
        assert_eq!(
            determine_reading_direction(&DetectedLanguage::Chinese, &[larger_vert, horiz_bubble]),
            ReadingDirection::ComicLtr
        );
    }

    #[test]
    fn orphan_lines_below_threshold_are_filtered_out() {
        let lines = vec![
            DetectedLine {
                bbox: bb(478.0, 921.0, 77.0, 123.0),
                score: 0.539,
            },
            DetectedLine {
                bbox: bb(100.0, 100.0, 220.0, 32.0),
                score: 0.85,
            },
        ];
        let grouped = group_lines_into_bubbles(&[], &lines, 900, 1200);
        assert_eq!(grouped.len(), 1);
        assert!((grouped[0].bbox.x - 98.0).abs() < 1e-3);
    }
}
