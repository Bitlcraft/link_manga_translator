use image::{GrayImage, Luma, Rgba, RgbaImage};
use imageproc::distance_transform::Norm;
use imageproc::morphology::dilate_mut;

use crate::core::types::{BoundingBox, OcrBubble, OcrPageResult};

pub fn clamp_bbox(bbox: BoundingBox, img_w: u32, img_h: u32) -> Option<(u32, u32, u32, u32)> {
    if img_w == 0
        || img_h == 0
        || !bbox.x.is_finite()
        || !bbox.y.is_finite()
        || !bbox.width.is_finite()
        || !bbox.height.is_finite()
        || bbox.width <= 0.0
        || bbox.height <= 0.0
    {
        return None;
    }

    let x0 = bbox.x.floor().clamp(0.0, img_w as f32) as u32;
    let y0 = bbox.y.floor().clamp(0.0, img_h as f32) as u32;
    let x1 = (bbox.x + bbox.width).ceil().clamp(0.0, img_w as f32) as u32;
    let y1 = (bbox.y + bbox.height).ceil().clamp(0.0, img_h as f32) as u32;

    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0, y0, x1, y1))
    }
}

fn compute_guard(bw: u32, bh: u32) -> (u32, u32) {
    let gx = ((bw as f32) * 0.04).clamp(2.0, 5.0).round() as u32;
    let gy = ((bh as f32) * 0.04).clamp(2.0, 5.0).round() as u32;
    (gx.min(bw / 3), gy.min(bh / 3))
}

fn zero_guard_ring(mask: &mut GrayImage, gx: u32, gy: u32) {
    let (bw, bh) = mask.dimensions();
    for y in 0..bh {
        for x in 0..bw {
            if x < gx || x >= bw.saturating_sub(gx) || y < gy || y >= bh.saturating_sub(gy) {
                mask.put_pixel(x, y, Luma([0]));
            }
        }
    }
}

fn median_from_hist(hist: &[u32; 256], count: u32) -> u8 {
    if count == 0 {
        return 255;
    }
    let target = count / 2;
    let mut acc = 0u32;
    for (val, &c) in hist.iter().enumerate() {
        acc += c;
        if acc > target {
            return val as u8;
        }
    }
    255
}

pub fn estimate_bubble_bg_color(
    orig: &RgbaImage,
    bbox: BoundingBox,
    mask_crop: Option<&GrayImage>,
) -> [u8; 4] {
    let (img_w, img_h) = orig.dimensions();
    let Some((x0, y0, x1, y1)) = clamp_bbox(bbox, img_w, img_h) else {
        return [255, 255, 255, 255];
    };
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 4 || bh < 4 {
        return [255, 255, 255, 255];
    }

    let (gx, gy) = compute_guard(bw, bh);
    let mut r_hist = [0u32; 256];
    let mut g_hist = [0u32; 256];
    let mut b_hist = [0u32; 256];
    let mut count = 0u32;

    for ly in gy..bh.saturating_sub(gy) {
        for lx in gx..bw.saturating_sub(gx) {
            let is_masked = mask_crop
                .and_then(|m| {
                    if lx < m.width() && ly < m.height() {
                        Some(m.get_pixel(lx, ly)[0] > 0)
                    } else {
                        None
                    }
                })
                .unwrap_or(false);
            if !is_masked {
                let px = orig.get_pixel(x0 + lx, y0 + ly);
                r_hist[px[0] as usize] += 1;
                g_hist[px[1] as usize] += 1;
                b_hist[px[2] as usize] += 1;
                count += 1;
            }
        }
    }

    // Fallback 1: sample interior perimeter ring [4%..14%] inset from bbox
    if count < 16 {
        r_hist = [0u32; 256];
        g_hist = [0u32; 256];
        b_hist = [0u32; 256];
        count = 0;

        let inner_x = ((bw as f32 * 0.14).round() as u32).max(gx + 1).min(bw / 2);
        let inner_y = ((bh as f32 * 0.14).round() as u32).max(gy + 1).min(bh / 2);

        for ly in gy..bh.saturating_sub(gy) {
            for lx in gx..bw.saturating_sub(gx) {
                let in_ring = lx < inner_x
                    || lx >= bw.saturating_sub(inner_x)
                    || ly < inner_y
                    || ly >= bh.saturating_sub(inner_y);
                if in_ring {
                    let px = orig.get_pixel(x0 + lx, y0 + ly);
                    r_hist[px[0] as usize] += 1;
                    g_hist[px[1] as usize] += 1;
                    b_hist[px[2] as usize] += 1;
                    count += 1;
                }
            }
        }
    }

    // Fallback 2: all pixels inside guard
    if count == 0 {
        for ly in gy..bh.saturating_sub(gy) {
            for lx in gx..bw.saturating_sub(gx) {
                let px = orig.get_pixel(x0 + lx, y0 + ly);
                r_hist[px[0] as usize] += 1;
                g_hist[px[1] as usize] += 1;
                b_hist[px[2] as usize] += 1;
                count += 1;
            }
        }
    }

    if count == 0 {
        return [255, 255, 255, 255];
    }

    [
        median_from_hist(&r_hist, count),
        median_from_hist(&g_hist, count),
        median_from_hist(&b_hist, count),
        255,
    ]
}

pub fn inpaint_bubble(
    orig: &RgbaImage,
    canvas: &mut RgbaImage,
    bbox: BoundingBox,
    ocr: &OcrPageResult,
    ocr_bubble: Option<&OcrBubble>,
) -> [u8; 4] {
    let (img_w, img_h) = orig.dimensions();
    let Some((x0, y0, x1, y1)) = clamp_bbox(bbox, img_w, img_h) else {
        return [255, 255, 255, 255];
    };
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 4 || bh < 4 {
        return [255, 255, 255, 255];
    }

    let (gx, gy) = compute_guard(bw, bh);
    let mut crop_mask = GrayImage::new(bw, bh);
    let mut mask_built = false;

    // Case A: Use OcrPageResult.text_mask when valid and non-empty inside this bubble
    let valid_mask = ocr.text_mask.as_deref().filter(|m| {
        ocr.mask_width > 0
            && ocr.mask_height > 0
            && (ocr.mask_width as usize)
                .checked_mul(ocr.mask_height as usize)
                .map(|expected| expected == m.len())
                .unwrap_or(false)
    });

    if let Some(mask) = valid_mask {
        let mut active_px = 0usize;
        let same_dims = ocr.mask_width == img_w && ocr.mask_height == img_h;

        for ly in gy..bh.saturating_sub(gy) {
            let iy = y0 + ly;
            let my = if same_dims {
                iy
            } else {
                (((iy as f32 + 0.5) * ocr.mask_height as f32 / img_h as f32)
                    .floor()
                    .clamp(0.0, (ocr.mask_height - 1) as f32)) as u32
            };
            let row_offset = (my as usize) * (ocr.mask_width as usize);

            for lx in gx..bw.saturating_sub(gx) {
                let ix = x0 + lx;
                let mx = if same_dims {
                    ix
                } else {
                    (((ix as f32 + 0.5) * ocr.mask_width as f32 / img_w as f32)
                        .floor()
                        .clamp(0.0, (ocr.mask_width - 1) as f32)) as u32
                };
                if mask[row_offset + mx as usize] >= 64 {
                    crop_mask.put_pixel(lx, ly, Luma([255]));
                    active_px += 1;
                }
            }
        }

        if active_px >= 4 {
            let dilate_r = (bw.min(bh) / 36).clamp(2, 4) as u8;
            dilate_mut(&mut crop_mask, Norm::LInf, dilate_r);
            zero_guard_ring(&mut crop_mask, gx, gy);
            mask_built = true;
        }
    }

    // Case B: Fall back to OcrBubble.line_boxes if text_mask was missing or empty inside bbox
    if !mask_built
        && let Some(ob) = ocr_bubble
        && !ob.line_boxes.is_empty()
    {
        let mut active_px = 0usize;
        for lb in &ob.line_boxes {
            if let Some((lx0, ly0, lx1, ly1)) = clamp_bbox(*lb, img_w, img_h) {
                let ix0 = lx0.max(x0 + gx);
                let iy0 = ly0.max(y0 + gy);
                let ix1 = lx1.min(x1.saturating_sub(gx));
                let iy1 = ly1.min(y1.saturating_sub(gy));
                if ix1 > ix0 && iy1 > iy0 {
                    for py in iy0..iy1 {
                        for px in ix0..ix1 {
                            crop_mask.put_pixel(px - x0, py - y0, Luma([255]));
                            active_px += 1;
                        }
                    }
                }
            }
        }
        if active_px >= 4 {
            dilate_mut(&mut crop_mask, Norm::LInf, 2);
            zero_guard_ring(&mut crop_mask, gx, gy);
            mask_built = true;
        }
    }

    // Case C: Inscribed inset ellipse covering text core while staying inside speech-bubble outline
    if !mask_built {
        let cx = (bw as f32) * 0.5;
        let cy = (bh as f32) * 0.5;
        let rx = (0.42 * (bw as f32)).max(1.0);
        let ry = (0.42 * (bh as f32)).max(1.0);

        for ly in gy..bh.saturating_sub(gy) {
            let dy = (ly as f32 + 0.5 - cy) / ry;
            for lx in gx..bw.saturating_sub(gx) {
                let dx = (lx as f32 + 0.5 - cx) / rx;
                if dx * dx + dy * dy <= 1.0 {
                    crop_mask.put_pixel(lx, ly, Luma([255]));
                }
            }
        }
    }

    let bg_color = estimate_bubble_bg_color(orig, bbox, Some(&crop_mask));

    for ly in 0..bh {
        for lx in 0..bw {
            if crop_mask.get_pixel(lx, ly)[0] > 0 {
                canvas.put_pixel(x0 + lx, y0 + ly, Rgba(bg_color));
            }
        }
    }

    bg_color
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{DetectedLanguage, ReadingDirection};

    fn empty_ocr(w: u32, h: u32) -> OcrPageResult {
        OcrPageResult {
            page_index: 0,
            dominant_language: DetectedLanguage::Japanese,
            reading_direction: ReadingDirection::MangaRtl,
            bubbles: Vec::new(),
            text_mask: None,
            mask_width: w,
            mask_height: h,
        }
    }

    fn make_bubble_image(w: u32, h: u32, bg: [u8; 4], border: [u8; 4], ink: [u8; 4]) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(w, h, Rgba([120, 140, 160, 255]));
        let (bx0, by0, bx1, by1) = (40u32, 40u32, w - 40, h - 40);
        for y in by0..by1 {
            for x in bx0..bx1 {
                let on_border = x < bx0 + 3 || x >= bx1 - 3 || y < by0 + 3 || y >= by1 - 3;
                img.put_pixel(x, y, Rgba(if on_border { border } else { bg }));
            }
        }
        // Paint synthetic text strokes inside the bubble center
        for y in (h / 2 - 20)..(h / 2 + 20) {
            for x in (w / 2 - 30)..(w / 2 + 30) {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, Rgba(ink));
                }
            }
        }
        img
    }

    #[test]
    fn inpaint_with_exact_and_rescaled_text_mask_preserves_border_and_outside() {
        let orig = make_bubble_image(
            240,
            240,
            [235, 235, 238, 255],
            [10, 10, 10, 255],
            [20, 20, 20, 255],
        );
        let bbox = BoundingBox {
            x: 40.0,
            y: 40.0,
            width: 160.0,
            height: 160.0,
        };

        // 1. Exact resolution mask
        let mut mask_exact = vec![0u8; 240 * 240];
        for y in 100..140 {
            for x in 90..150 {
                mask_exact[y * 240 + x] = 255;
            }
        }
        let mut ocr = empty_ocr(240, 240);
        ocr.text_mask = Some(mask_exact);

        let mut canvas = orig.clone();
        let bg = inpaint_bubble(&orig, &mut canvas, bbox, &ocr, None);
        assert_eq!(bg, [235, 235, 238, 255]);

        // Border and outside must be bit-identical
        assert_eq!(*canvas.get_pixel(10, 10), *orig.get_pixel(10, 10));
        assert_eq!(*canvas.get_pixel(40, 40), Rgba([10, 10, 10, 255]));
        // Center text must be erased to screentone bg
        assert_eq!(*canvas.get_pixel(120, 120), Rgba([235, 235, 238, 255]));

        // 2. Rescaled 120x120 mask on 240x240 image
        let mut mask_half = vec![0u8; 120 * 120];
        for y in 50..70 {
            for x in 45..75 {
                mask_half[y * 120 + x] = 200;
            }
        }
        let mut ocr_scaled = empty_ocr(120, 120);
        ocr_scaled.text_mask = Some(mask_half);
        let mut canvas_scaled = orig.clone();
        let bg2 = inpaint_bubble(&orig, &mut canvas_scaled, bbox, &ocr_scaled, None);
        assert_eq!(bg2, [235, 235, 238, 255]);
        assert_eq!(*canvas_scaled.get_pixel(120, 120), Rgba([235, 235, 238, 255]));
        assert_eq!(*canvas_scaled.get_pixel(40, 40), Rgba([10, 10, 10, 255]));
    }

    #[test]
    fn inpaint_handles_dark_bubble_missing_or_corrupt_mask_and_nan_bbox() {
        let dark_orig = make_bubble_image(
            200,
            200,
            [24, 24, 28, 255],
            [250, 250, 250, 255],
            [240, 240, 240, 255],
        );
        let bbox = BoundingBox {
            x: 40.0,
            y: 40.0,
            width: 120.0,
            height: 120.0,
        };

        // Corrupt/mismatched buffer length falls back safely to ellipse
        let mut ocr_bad = empty_ocr(100, 100);
        ocr_bad.text_mask = Some(vec![255; 17]);
        let mut canvas = dark_orig.clone();
        let bg = inpaint_bubble(&dark_orig, &mut canvas, bbox, &ocr_bad, None);
        assert_eq!(bg, [24, 24, 28, 255]);
        assert_eq!(*canvas.get_pixel(100, 100), Rgba([24, 24, 28, 255]));
        assert_eq!(*canvas.get_pixel(41, 41), Rgba([250, 250, 250, 255]));
        assert_eq!(*canvas.get_pixel(5, 5), *dark_orig.get_pixel(5, 5));

        // NaN / zero / negative bbox does not panic
        let bad_bbox = BoundingBox {
            x: f32::NAN,
            y: -10.0,
            width: 50.0,
            height: 50.0,
        };
        let mut canvas_noop = dark_orig.clone();
        let bg_noop = inpaint_bubble(&dark_orig, &mut canvas_noop, bad_bbox, &ocr_bad, None);
        assert_eq!(bg_noop, [255, 255, 255, 255]);
        assert_eq!(canvas_noop.as_raw(), dark_orig.as_raw());
    }
}
