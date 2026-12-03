use std::path::Path;

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, RgbImage};
use ndarray::Array4;
use ort::value::TensorRef;

use crate::core::{
    error::{AppError, OcrError},
    types::BoundingBox,
};
use crate::ocr::ort_session::OrtSessionHandle;

const INPUT_SIZE: usize = 1024;
const PAD_VALUE: f32 = 114.0 / 255.0;
const TILE_ASPECT_THRESHOLD: f32 = 5.5;
const BLK_OBJ_CONF_THRESH: f32 = 0.25;
const BLK_SCORE_THRESH: f32 = 0.25;
const DET_PIXEL_THRESH: f32 = 0.30;
const DET_MIN_PIXELS: usize = 10;
const DET_BOX_MEAN_THRESH: f32 = 0.50;
const DET_FALLBACK_MEAN_THRESH: f32 = 0.70;
const NMS_IOU_THRESH: f32 = 0.45;
const MIN_BOX_DIM: f32 = 4.0;

#[derive(Debug, Clone, PartialEq)]
pub struct RawBlockBox {
    pub bbox: BoundingBox,
    pub confidence: f32,
    pub is_vertical_hint: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawLineBox {
    pub bbox: BoundingBox,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct DetectorOutput {
    pub block_boxes: Vec<RawBlockBox>,
    pub line_boxes: Vec<RawLineBox>,
    pub text_mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LetterboxTransform {
    pub scale: f32,
    pub resized_w: u32,
    pub resized_h: u32,
}

pub struct TextDetector {
    session: OrtSessionHandle,
}

impl TextDetector {
    pub fn load(
        env: &ort::environment::Environment,
        model_path: &Path,
        prefer_gpu: bool,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        let session = OrtSessionHandle::load(env, model_path, prefer_gpu, intra_threads)?;
        Ok(Self { session })
    }

    pub fn from_session(session: OrtSessionHandle) -> Self {
        Self { session }
    }

    pub fn session(&self) -> &OrtSessionHandle {
        &self.session
    }

    pub fn detect_bytes(&self, image_bytes: &[u8]) -> Result<DetectorOutput, AppError> {
        let dyn_img = image::load_from_memory(image_bytes).map_err(|e| {
            AppError::Ocr(OcrError::ImageDecode(format!(
                "Failed to decode image bytes: {e}"
            )))
        })?;
        self.detect_image(&dyn_img)
    }

    pub fn detect_image(&self, image: &DynamicImage) -> Result<DetectorOutput, AppError> {
        let rgb = image.to_rgb8();
        let width = rgb.width();
        let height = rgb.height();
        if width == 0 || height == 0 {
            return Err(AppError::Ocr(OcrError::ImageDecode(
                "Image has zero width or height".to_string(),
            )));
        }

        let tiles = compute_tiles(width, height);
        let mut raw_blocks: Vec<RawBlockBox> = Vec::new();
        let mut raw_lines: Vec<RawLineBox> = Vec::new();
        let mut text_mask = vec![0u8; (width as usize) * (height as usize)];

        for tile in tiles {
            let sub =
                image::imageops::crop_imm(&rgb, tile.x, tile.y, tile.width, tile.height).to_image();
            let (input_tensor, lb) = preprocess_tile_rgb(&sub);

            let (blk_data, blk_rows, blk_cols, det_map, seg_map) =
                self.session.with_session(|sess| {
                    let input_ref = TensorRef::from_array_view(&input_tensor)?;
                    let outputs = sess.run(ort::inputs!["images" => input_ref])?;

                    let blk_val = outputs.get("blk").ok_or_else(|| {
                        ort::Error::new("comic-text-detector missing 'blk' output")
                    })?;
                    let (blk_shape, blk_slice) = blk_val.try_extract_tensor::<f32>()?;
                    let blk_dims: &[i64] = blk_shape;
                    if blk_dims.len() != 3 || blk_dims[0] < 1 || blk_dims[1] < 0 || blk_dims[2] < 7
                    {
                        return Err(ort::Error::new(format!(
                            "Unexpected 'blk' shape: {blk_dims:?}"
                        )));
                    }
                    let rows = blk_dims[1] as usize;
                    let cols = blk_dims[2] as usize;
                    let blk_len = rows
                        .checked_mul(cols)
                        .ok_or_else(|| ort::Error::new("comic-text-detector 'blk' size overflow"))?;
                    if blk_slice.len() < blk_len {
                        return Err(ort::Error::new(format!(
                            "Truncated 'blk' tensor: len {} < expected {blk_len}",
                            blk_slice.len()
                        )));
                    }

                    let det_val = outputs.get("det").ok_or_else(|| {
                        ort::Error::new("comic-text-detector missing 'det' output")
                    })?;
                    let (det_shape, det_slice) = det_val.try_extract_tensor::<f32>()?;
                    let det_dims: &[i64] = det_shape;
                    if det_dims.len() != 4
                        || det_dims[0] < 1
                        || det_dims[1] < 1
                        || det_dims[2] < 1024
                        || det_dims[3] < 1024
                    {
                        return Err(ort::Error::new(format!(
                            "Unexpected 'det' shape: {det_dims:?}"
                        )));
                    }

                    let seg_val = outputs.get("seg").ok_or_else(|| {
                        ort::Error::new("comic-text-detector missing 'seg' output")
                    })?;
                    let (seg_shape, seg_slice) = seg_val.try_extract_tensor::<f32>()?;
                    let seg_dims: &[i64] = seg_shape;
                    if seg_dims.len() != 4
                        || seg_dims[0] < 1
                        || seg_dims[1] < 1
                        || seg_dims[2] < 1024
                        || seg_dims[3] < 1024
                    {
                        return Err(ort::Error::new(format!(
                            "Unexpected 'seg' shape: {seg_dims:?}"
                        )));
                    }

                    let plane_len = INPUT_SIZE * INPUT_SIZE;
                    if det_slice.len() < plane_len || seg_slice.len() < plane_len {
                        return Err(ort::Error::new(format!(
                            "Truncated 'det'/'seg' tensor: det={} seg={} expected={plane_len}",
                            det_slice.len(),
                            seg_slice.len()
                        )));
                    }
                    Ok((
                        blk_slice[..blk_len].to_vec(),
                        rows,
                        cols,
                        det_slice[..plane_len].to_vec(),
                        seg_slice[..plane_len].to_vec(),
                    ))
                })?;

            let mut tile_blocks = decode_blk_predictions(
                &blk_data,
                blk_rows,
                blk_cols,
                lb,
                tile.width,
                tile.height,
                tile.x as f32,
                tile.y as f32,
            );
            raw_blocks.append(&mut tile_blocks);

            let mut tile_lines = decode_det_probability_map(
                &det_map,
                INPUT_SIZE,
                INPUT_SIZE,
                lb,
                tile.width,
                tile.height,
                tile.x as f32,
                tile.y as f32,
            );
            raw_lines.append(&mut tile_lines);

            let tile_mask = decode_seg_mask(&seg_map, INPUT_SIZE, lb, tile.width, tile.height);
            composite_tile_mask(&mut text_mask, width, &tile_mask, tile);
        }

        let mut block_boxes = nms_blocks(raw_blocks, NMS_IOU_THRESH);
        let line_boxes = nms_lines(raw_lines, NMS_IOU_THRESH);

        let fallback_blocks = build_dbnet_fallback_blocks(&block_boxes, &line_boxes);
        if !fallback_blocks.is_empty() {
            block_boxes.extend(fallback_blocks);
            block_boxes = nms_blocks(block_boxes, NMS_IOU_THRESH);
        }

        Ok(DetectorOutput {
            block_boxes,
            line_boxes,
            text_mask,
            width,
            height,
        })
    }
}

pub(crate) fn compute_tiles(width: u32, height: u32) -> Vec<TileRegion> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let w = width as f32;
    let h = height as f32;
    let aspect = (h / w).max(w / h);
    if aspect <= TILE_ASPECT_THRESHOLD {
        return vec![TileRegion {
            x: 0,
            y: 0,
            width,
            height,
        }];
    }

    let mut tiles = Vec::new();
    if h > w {
        let tile_h = (width.saturating_mul(4)).min(height).max(1);
        let stride = ((tile_h as f32 * 0.75).round() as u32).max(1);
        let mut y = 0u32;
        loop {
            let clamped_y = y.min(height.saturating_sub(tile_h));
            tiles.push(TileRegion {
                x: 0,
                y: clamped_y,
                width,
                height: tile_h,
            });
            if clamped_y + tile_h >= height {
                break;
            }
            y = clamped_y.saturating_add(stride);
        }
    } else {
        let tile_w = (height.saturating_mul(4)).min(width).max(1);
        let stride = ((tile_w as f32 * 0.75).round() as u32).max(1);
        let mut x = 0u32;
        loop {
            let clamped_x = x.min(width.saturating_sub(tile_w));
            tiles.push(TileRegion {
                x: clamped_x,
                y: 0,
                width: tile_w,
                height,
            });
            if clamped_x + tile_w >= width {
                break;
            }
            x = clamped_x.saturating_add(stride);
        }
    }
    tiles
}

pub(crate) fn preprocess_tile_rgb(tile: &RgbImage) -> (Array4<f32>, LetterboxTransform) {
    let tw = tile.width().max(1);
    let th = tile.height().max(1);
    let scale = (INPUT_SIZE as f32 / tw as f32).min(INPUT_SIZE as f32 / th as f32);
    let resized_w = (tw as f32 * scale).round().clamp(1.0, INPUT_SIZE as f32) as u32;
    let resized_h = (th as f32 * scale).round().clamp(1.0, INPUT_SIZE as f32) as u32;

    let resized = if resized_w == tw && resized_h == th {
        tile.clone()
    } else {
        image::imageops::resize(tile, resized_w, resized_h, FilterType::Triangle)
    };

    let mut tensor = Array4::<f32>::from_elem((1, 3, INPUT_SIZE, INPUT_SIZE), PAD_VALUE);
    let plane = INPUT_SIZE * INPUT_SIZE;
    let raw_data = tensor
        .as_slice_mut()
        .expect("newly allocated Array4 is contiguous");
    let (ch0, rest) = raw_data.split_at_mut(plane);
    let (ch1, ch2) = rest.split_at_mut(plane);

    let inv_255 = 1.0f32 / 255.0f32;
    let src = resized.as_raw();
    let rw = resized_w as usize;
    let rh = resized_h as usize;
    for y in 0..rh {
        let src_row = &src[y * rw * 3..(y + 1) * rw * 3];
        let dst_row_start = y * INPUT_SIZE;
        for x in 0..rw {
            let p = x * 3;
            let dst_idx = dst_row_start + x;
            ch0[dst_idx] = src_row[p] as f32 * inv_255;
            ch1[dst_idx] = src_row[p + 1] as f32 * inv_255;
            ch2[dst_idx] = src_row[p + 2] as f32 * inv_255;
        }
    }

    (
        tensor,
        LetterboxTransform {
            scale,
            resized_w,
            resized_h,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_blk_predictions(
    blk_data: &[f32],
    rows: usize,
    cols: usize,
    lb: LetterboxTransform,
    tile_w: u32,
    tile_h: u32,
    offset_x: f32,
    offset_y: f32,
) -> Vec<RawBlockBox> {
    if cols < 7 || lb.scale <= 0.0 {
        return Vec::new();
    }
    let tw = tile_w as f32;
    let th = tile_h as f32;
    let mut out = Vec::new();
    for r_idx in 0..rows {
        let base = r_idx * cols;
        if base + 6 >= blk_data.len() {
            break;
        }
        let obj_conf = blk_data[base + 4];
        if !obj_conf.is_finite() || obj_conf < BLK_OBJ_CONF_THRESH {
            continue;
        }
        let cls0 = blk_data[base + 5];
        let cls1 = blk_data[base + 6];
        let score = obj_conf * cls0.max(cls1);
        if !score.is_finite() || score < BLK_SCORE_THRESH {
            continue;
        }

        let cx = blk_data[base];
        let cy = blk_data[base + 1];
        let bw = blk_data[base + 2];
        let bh = blk_data[base + 3];
        if !cx.is_finite() || !cy.is_finite() || !bw.is_finite() || !bh.is_finite() {
            continue;
        }

        let x1 = ((cx - bw * 0.5) / lb.scale).clamp(0.0, tw);
        let y1 = ((cy - bh * 0.5) / lb.scale).clamp(0.0, th);
        let x2 = ((cx + bw * 0.5) / lb.scale).clamp(0.0, tw);
        let y2 = ((cy + bh * 0.5) / lb.scale).clamp(0.0, th);
        let w = x2 - x1;
        let h = y2 - y1;
        if w < MIN_BOX_DIM || h < MIN_BOX_DIM {
            continue;
        }

        out.push(RawBlockBox {
            bbox: BoundingBox {
                x: x1 + offset_x,
                y: y1 + offset_y,
                width: w,
                height: h,
            },
            confidence: score.clamp(0.0, 1.0),
            is_vertical_hint: h > w,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_det_probability_map(
    det_map: &[f32],
    map_w: usize,
    map_h: usize,
    lb: LetterboxTransform,
    tile_w: u32,
    tile_h: u32,
    offset_x: f32,
    offset_y: f32,
) -> Vec<RawLineBox> {
    let rw = (lb.resized_w as usize).min(map_w);
    let rh = (lb.resized_h as usize).min(map_h);
    if rw == 0 || rh == 0 || lb.scale <= 0.0 || det_map.len() < map_w * map_h {
        return Vec::new();
    }

    let tw = tile_w as f32;
    let th = tile_h as f32;
    let mut visited = vec![false; rw * rh];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(256);
    let mut out = Vec::new();

    for sy in 0..rh {
        for sx in 0..rw {
            let v_idx = sy * rw + sx;
            if visited[v_idx] {
                continue;
            }
            let p0 = det_map[sy * map_w + sx];
            if !p0.is_finite() || p0 < DET_PIXEL_THRESH {
                continue;
            }

            visited[v_idx] = true;
            stack.push((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut count = 0usize;
            let mut prob_sum = 0.0f64;

            while let Some((cx, cy)) = stack.pop() {
                let p = det_map[cy * map_w + cx];
                count += 1;
                prob_sum += p as f64;
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(rh - 1);
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(rw - 1);
                for ny in y_lo..=y_hi {
                    for nx in x_lo..=x_hi {
                        let nv = ny * rw + nx;
                        if !visited[nv] {
                            let np = det_map[ny * map_w + nx];
                            if np.is_finite() && np >= DET_PIXEL_THRESH {
                                visited[nv] = true;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }
            }

            if count < DET_MIN_PIXELS {
                continue;
            }
            let mean_prob = (prob_sum / count as f64) as f32;
            if mean_prob < DET_BOX_MEAN_THRESH {
                continue;
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            let unclip_dist = (bw * bh) * 0.5 / (2.0 * (bw + bh)).max(1.0);

            let x1 = (((min_x as f32) - unclip_dist) / lb.scale).clamp(0.0, tw);
            let y1 = (((min_y as f32) - unclip_dist) / lb.scale).clamp(0.0, th);
            let x2 = ((((max_x + 1) as f32) + unclip_dist) / lb.scale).clamp(0.0, tw);
            let y2 = ((((max_y + 1) as f32) + unclip_dist) / lb.scale).clamp(0.0, th);
            let w = x2 - x1;
            let h = y2 - y1;
            if w < MIN_BOX_DIM || h < MIN_BOX_DIM {
                continue;
            }

            out.push(RawLineBox {
                bbox: BoundingBox {
                    x: x1 + offset_x,
                    y: y1 + offset_y,
                    width: w,
                    height: h,
                },
                confidence: mean_prob.clamp(0.0, 1.0),
            });
        }
    }

    out
}

pub(crate) fn decode_seg_mask(
    seg_map: &[f32],
    map_stride: usize,
    lb: LetterboxTransform,
    tile_w: u32,
    tile_h: u32,
) -> Vec<u8> {
    let rw = (lb.resized_w as usize).min(map_stride);
    let rh = (lb.resized_h as usize).min(map_stride);
    if rw == 0 || rh == 0 || tile_w == 0 || tile_h == 0 || seg_map.len() < map_stride * rh {
        return vec![0u8; (tile_w as usize) * (tile_h as usize)];
    }

    let mut small = GrayImage::new(rw as u32, rh as u32);
    let raw = small.as_mut();
    for y in 0..rh {
        let src_row = &seg_map[y * map_stride..y * map_stride + rw];
        let dst_row = &mut raw[y * rw..(y + 1) * rw];
        for x in 0..rw {
            let p = src_row[x];
            let v = if p.is_finite() {
                (p.clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                0
            };
            dst_row[x] = v;
        }
    }

    if rw as u32 == tile_w && rh as u32 == tile_h {
        small.into_raw()
    } else {
        image::imageops::resize(&small, tile_w, tile_h, FilterType::Triangle).into_raw()
    }
}

pub(crate) fn composite_tile_mask(
    full_mask: &mut [u8],
    full_width: u32,
    tile_mask: &[u8],
    tile: TileRegion,
) {
    let fw = full_width as usize;
    let tw = tile.width as usize;
    let th = tile.height as usize;
    if tile_mask.len() < tw * th {
        return;
    }
    for dy in 0..th {
        let dst_y = tile.y as usize + dy;
        let dst_start = dst_y * fw + tile.x as usize;
        let src_start = dy * tw;
        for dx in 0..tw {
            let idx = dst_start + dx;
            if idx < full_mask.len() {
                full_mask[idx] = full_mask[idx].max(tile_mask[src_start + dx]);
            }
        }
    }
}

pub(crate) fn build_dbnet_fallback_blocks(
    blocks: &[RawBlockBox],
    lines: &[RawLineBox],
) -> Vec<RawBlockBox> {
    let uncovered: Vec<&RawLineBox> = lines
        .iter()
        .filter(|line| {
            line.confidence >= DET_FALLBACK_MEAN_THRESH
                && blocks
                    .iter()
                    .all(|blk| bbox_ioa(&line.bbox, &blk.bbox) < 0.10)
        })
        .collect();

    if uncovered.is_empty() {
        return Vec::new();
    }

    // Cluster adjacent uncovered high-confidence lines conservatively so multi-line
    // missed bubbles stay grouped while separate distant lines stay distinct.
    let n = uncovered.len();
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            if fallback_lines_belong_together(&uncovered[i].bbox, &uncovered[j].bbox) {
                uf_union(&mut parent, i, j);
            }
        }
    }

    let mut groups: std::collections::HashMap<usize, Vec<&RawLineBox>> =
        std::collections::HashMap::new();
    for (idx, line) in uncovered.into_iter().enumerate() {
        let root = uf_find(&mut parent, idx);
        groups.entry(root).or_default().push(line);
    }

    let mut fallback = Vec::with_capacity(groups.len());
    for (_, group) in groups {
        let mut x1 = f32::INFINITY;
        let mut y1 = f32::INFINITY;
        let mut x2 = f32::NEG_INFINITY;
        let mut y2 = f32::NEG_INFINITY;
        let mut max_conf = 0.0f32;
        for line in &group {
            x1 = x1.min(line.bbox.x);
            y1 = y1.min(line.bbox.y);
            x2 = x2.max(line.bbox.x + line.bbox.width);
            y2 = y2.max(line.bbox.y + line.bbox.height);
            max_conf = max_conf.max(line.confidence);
        }
        let bbox = BoundingBox {
            x: x1,
            y: y1,
            width: (x2 - x1).max(1.0),
            height: (y2 - y1).max(1.0),
        };
        fallback.push(RawBlockBox {
            bbox,
            confidence: max_conf,
            is_vertical_hint: bbox.height > bbox.width,
        });
    }
    fallback
}

fn fallback_lines_belong_together(a: &BoundingBox, b: &BoundingBox) -> bool {
    let a_vert = a.height > 1.35 * a.width;
    let b_vert = b.height > 1.35 * b.width;
    let a_horiz = a.width > 1.35 * a.height;
    let b_horiz = b.width > 1.35 * b.height;
    if (a_vert && b_horiz) || (a_horiz && b_vert) {
        return false;
    }

    let x_gap = interval_gap(a.x, a.x + a.width, b.x, b.x + b.width);
    let y_gap = interval_gap(a.y, a.y + a.height, b.y, b.y + b.height);
    let x_overlap = interval_overlap(a.x, a.x + a.width, b.x, b.x + b.width);
    let y_overlap = interval_overlap(a.y, a.y + a.height, b.y, b.y + b.height);

    if a_vert || b_vert {
        let max_w = a.width.max(b.width);
        let min_h = a.height.min(b.height);
        x_gap <= 1.2 * max_w && y_overlap >= 0.35 * min_h
    } else {
        let max_h = a.height.max(b.height);
        let min_w = a.width.min(b.width);
        y_gap <= 1.0 * max_h && x_overlap >= 0.30 * min_w
    }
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

pub(crate) fn nms_blocks(mut boxes: Vec<RawBlockBox>, iou_thresh: f32) -> Vec<RawBlockBox> {
    boxes.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep: Vec<RawBlockBox> = Vec::with_capacity(boxes.len());
    for cand in boxes {
        if keep
            .iter()
            .all(|k| bbox_iou(&cand.bbox, &k.bbox) <= iou_thresh)
        {
            keep.push(cand);
        }
    }
    keep
}

pub(crate) fn nms_lines(mut boxes: Vec<RawLineBox>, iou_thresh: f32) -> Vec<RawLineBox> {
    boxes.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep: Vec<RawLineBox> = Vec::with_capacity(boxes.len());
    for cand in boxes {
        if keep
            .iter()
            .all(|k| bbox_iou(&cand.bbox, &k.bbox) <= iou_thresh)
        {
            keep.push(cand);
        }
    }
    keep
}

pub(crate) fn bbox_intersection_area(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = (a.x + a.width).min(b.x + b.width);
    let y2 = (a.y + a.height).min(b.y + b.height);
    (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
}

pub(crate) fn bbox_iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let inter = bbox_intersection_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width * a.height).max(0.0);
    let area_b = (b.width * b.height).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

pub(crate) fn bbox_ioa(inner: &BoundingBox, outer: &BoundingBox) -> f32 {
    let area = (inner.width * inner.height).max(0.0);
    if area <= 0.0 {
        return 0.0;
    }
    bbox_intersection_area(inner, outer) / area
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::config::AppConfig;
    use crate::ocr::ort_session::ensure_ort_environment;
    use crate::runtime::RuntimeManager;

    #[test]
    fn compute_tiles_single_pass_up_to_5_5_and_tiles_above() {
        let tall_ok = compute_tiles(800, 4200);
        assert_eq!(tall_ok.len(), 1);
        assert_eq!(
            tall_ok[0],
            TileRegion {
                x: 0,
                y: 0,
                width: 800,
                height: 4200
            }
        );

        let extra_tall = compute_tiles(800, 6000);
        assert!(extra_tall.len() >= 2);
        assert_eq!(extra_tall[0].y, 0);
        assert_eq!(extra_tall[0].height, 3200);
        let last = extra_tall.last().unwrap();
        assert_eq!(last.y + last.height, 6000);

        let tiny = compute_tiles(64, 64);
        assert_eq!(tiny.len(), 1);
    }

    #[test]
    fn letterbox_preprocess_and_blk_decode_roundtrip() {
        let img = RgbImage::from_pixel(512, 1024, image::Rgb([255, 0, 128]));
        let (tensor, lb) = preprocess_tile_rgb(&img);
        assert_eq!(tensor.shape(), &[1, 3, 1024, 1024]);
        assert!((lb.scale - 1.0).abs() < 1e-6);
        assert_eq!(lb.resized_w, 512);
        assert_eq!(lb.resized_h, 1024);
        assert!((tensor[[0, 0, 10, 10]] - 1.0).abs() < 1e-5);
        assert!((tensor[[0, 1, 10, 10]] - 0.0).abs() < 1e-5);
        assert!((tensor[[0, 2, 10, 10]] - 128.0 / 255.0).abs() < 1e-5);
        // Right padding region must be 114/255
        assert!((tensor[[0, 0, 10, 700]] - PAD_VALUE).abs() < 1e-5);

        // Two synthetic blk detections: one cls0, one cls1 (both accepted)
        let blk = vec![
            150.0, 220.0, 80.0, 120.0, 0.90, 0.95, 0.02, // valid cls0
            300.0, 400.0, 200.0, 40.0, 0.85, 0.01, 0.92, // valid cls1
            50.0, 50.0, 20.0, 20.0, 0.10, 0.99, 0.01, // low obj_conf -> dropped
        ];
        let decoded = decode_blk_predictions(&blk, 3, 7, lb, 512, 1024, 10.0, 20.0);
        assert_eq!(decoded.len(), 2);
        assert!((decoded[0].bbox.x - (110.0 + 10.0)).abs() < 1e-3);
        assert!((decoded[0].bbox.y - (160.0 + 20.0)).abs() < 1e-3);
        assert!((decoded[1].bbox.width - 200.0).abs() < 1e-3);
    }

    #[test]
    fn det_8connected_components_and_nms_work() {
        let mut det = vec![0.0f32; INPUT_SIZE * INPUT_SIZE];
        // Draw a 40x12 high-prob horizontal line at (100..140, 200..212)
        for y in 200..212 {
            for x in 100..140 {
                det[y * INPUT_SIZE + x] = 0.85;
            }
        }
        // Draw a tiny 2x2 noise speck (below min_pixels=10)
        det[10 * INPUT_SIZE + 10] = 0.99;
        det[10 * INPUT_SIZE + 11] = 0.99;

        let lb = LetterboxTransform {
            scale: 0.5,
            resized_w: 512,
            resized_h: 512,
        };
        let lines = decode_det_probability_map(&det, INPUT_SIZE, INPUT_SIZE, lb, 1024, 1024, 0.0, 0.0);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].confidence > 0.80);
        // Unclipped box in original coords (~200..280 x 400..424)
        assert!(lines[0].bbox.x < 200.0);
        assert!(lines[0].bbox.width > 80.0);

        let nms = nms_lines(
            vec![
                lines[0].clone(),
                RawLineBox {
                    bbox: lines[0].bbox,
                    confidence: 0.60,
                },
            ],
            0.45,
        );
        assert_eq!(nms.len(), 1);
        assert!((nms[0].confidence - lines[0].confidence).abs() < 1e-6);
    }

    #[test]
    fn seg_mask_resize_and_max_compositing() {
        let mut seg = vec![0.0f32; INPUT_SIZE * INPUT_SIZE];
        for y in 0..100 {
            for x in 0..100 {
                seg[y * INPUT_SIZE + x] = 0.8;
            }
        }
        let lb = LetterboxTransform {
            scale: 1.0,
            resized_w: 100,
            resized_h: 100,
        };
        let tile_mask = decode_seg_mask(&seg, INPUT_SIZE, lb, 200, 200);
        assert_eq!(tile_mask.len(), 200 * 200);
        let mut full = vec![10u8; 400 * 400];
        composite_tile_mask(
            &mut full,
            400,
            &tile_mask,
            TileRegion {
                x: 50,
                y: 50,
                width: 200,
                height: 200,
            },
        );
        assert!(full[60 * 400 + 60] >= 200);
        assert_eq!(full[10 * 400 + 10], 10);
    }

    #[test]
    fn conditional_live_detector_on_fixtures() {
        let Ok(cfg) = AppConfig::load_or_default() else {
            return;
        };
        let inv = RuntimeManager::new(cfg.clone()).inspect();
        let Some(det_path) = inv
            .artifacts
            .iter()
            .find(|a| a.id == "comic_text_detector")
            .and_then(|a| a.resolved_path.clone())
        else {
            return;
        };
        let Ok(env) = ensure_ort_environment(&cfg) else {
            return;
        };
        let detector = TextDetector::load(&env, &det_path, cfg.prefer_gpu, 4).unwrap();

        let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("e2e_tests/fixtures");
        if let Ok(bytes) = std::fs::read(fixtures_dir.join("ja_manga_01.png")) {
            let out = detector.detect_bytes(&bytes).unwrap();
            assert!(!out.block_boxes.is_empty());
            assert!(!out.line_boxes.is_empty());
        }
        if let Ok(bytes) = std::fs::read(fixtures_dir.join("art_only_notext.png")) {
            let out = detector.detect_bytes(&bytes).unwrap();
            assert!(out.block_boxes.is_empty());
            assert!(out.line_boxes.is_empty());
        }
        if let Ok(bytes) = std::fs::read(fixtures_dir.join("edge_tiny_64x64.png")) {
            let out = detector.detect_bytes(&bytes).unwrap();
            assert_eq!(out.width, 64);
            assert_eq!(out.height, 64);
        }
    }
}
