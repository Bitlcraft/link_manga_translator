pub mod inpaint;
pub mod typeset;

use std::io::Cursor;

use ab_glyph::FontRef;
use image::{DynamicImage, ImageFormat};

use crate::core::{
    error::{AppError, RenderError},
    types::{BoundingBox, OcrBubble, OcrPageResult, TranslatedBubble},
};

pub const NOTO_SANS_REGULAR_TTF: &[u8] = include_bytes!("../../assets/fonts/NotoSans-Regular.ttf");

pub fn load_embedded_font() -> Result<FontRef<'static>, AppError> {
    FontRef::try_from_slice(NOTO_SANS_REGULAR_TTF)
        .map_err(|e| RenderError::Font(format!("Failed to load embedded NotoSans-Regular.ttf: {e}")).into())
}

fn bbox_iou(a: BoundingBox, b: BoundingBox) -> f32 {
    if !a.x.is_finite()
        || !a.y.is_finite()
        || !a.width.is_finite()
        || !a.height.is_finite()
        || !b.x.is_finite()
        || !b.y.is_finite()
        || !b.width.is_finite()
        || !b.height.is_finite()
        || a.width <= 0.0
        || a.height <= 0.0
        || b.width <= 0.0
        || b.height <= 0.0
    {
        return 0.0;
    }
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = (x1 - x0) * (y1 - y0);
    let union = a.width * a.height + b.width * b.height - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn find_matching_ocr_bubble<'a>(
    tb: &TranslatedBubble,
    ocr: &'a OcrPageResult,
) -> Option<&'a OcrBubble> {
    if let Some(exact) = ocr.bubbles.iter().find(|ob| ob.id == tb.id) {
        return Some(exact);
    }
    ocr.bubbles
        .iter()
        .map(|ob| (ob, bbox_iou(tb.bbox, ob.bbox)))
        .filter(|(_, iou)| *iou > 0.3)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(ob, _)| ob)
}

pub fn render_translated_page(
    original_bytes: &[u8],
    ocr: &OcrPageResult,
    bubbles: &[TranslatedBubble],
) -> Result<Vec<u8>, AppError> {
    render_translated_page_with_scale(original_bytes, ocr, bubbles, 1.0)
}

pub fn render_translated_page_with_scale(
    original_bytes: &[u8],
    ocr: &OcrPageResult,
    bubbles: &[TranslatedBubble],
    font_scale: f32,
) -> Result<Vec<u8>, AppError> {
    if original_bytes.is_empty() {
        return Err(RenderError::Image("Empty input image buffer".to_string()).into());
    }
    let font = load_embedded_font()?;

    let dyn_img = image::load_from_memory(original_bytes)
        .map_err(|e| RenderError::Image(format!("Failed to decode image bytes: {e}")))?;
    let orig = dyn_img.to_rgba8();

    let active_bubbles: Vec<&TranslatedBubble> = bubbles
        .iter()
        .filter(|b| {
            !b.translated_ru.trim().is_empty()
                && b.bbox.width.is_finite()
                && b.bbox.height.is_finite()
                && b.bbox.width >= 4.0
                && b.bbox.height >= 4.0
        })
        .collect();

    let out_rgba = if active_bubbles.is_empty() {
        orig
    } else {
        let mut canvas = orig.clone();
        let mut bg_colors = Vec::with_capacity(active_bubbles.len());

        // Pass 1: Sample background from unmodified original and inpaint all active bubbles
        for tb in &active_bubbles {
            let matched_ocr = find_matching_ocr_bubble(tb, ocr);
            let bg = inpaint::inpaint_bubble(&orig, &mut canvas, tb.bbox, ocr, matched_ocr);
            bg_colors.push(bg);
        }

        // Pass 2: Typeset Cyrillic dialogue cleanly inside each inpainted bubble
        for (tb, bg_color) in active_bubbles.into_iter().zip(bg_colors.into_iter()) {
            typeset::draw_translated_bubble_scaled(
                &mut canvas,
                &font,
                tb.bbox,
                &tb.translated_ru,
                bg_color,
                font_scale,
            );
        }

        canvas
    };

    let mut png_bytes = Vec::new();
    DynamicImage::ImageRgba8(out_rgba)
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .map_err(|e| RenderError::Image(format!("Failed to encode rendered PNG: {e}")))?;
    Ok(png_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{DetectedLanguage, ReadingDirection};
    use ab_glyph::Font;
    use image::{GrayImage, Luma, Rgba, RgbaImage};

    fn blank_ocr(w: u32, h: u32) -> OcrPageResult {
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

    fn encode_rgba_as(img: RgbaImage, fmt: ImageFormat) -> Vec<u8> {
        let mut buf = Vec::new();
        let dyn_img = match fmt {
            ImageFormat::Jpeg => DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(img).to_rgb8()),
            _ => DynamicImage::ImageRgba8(img),
        };
        dyn_img.write_to(&mut Cursor::new(&mut buf), fmt).unwrap();
        buf
    }

    #[test]
    fn embedded_noto_sans_covers_cyrillic_and_latin() {
        assert_eq!(NOTO_SANS_REGULAR_TTF.len(), 621_572);
        let font = load_embedded_font().expect("embedded font must parse cleanly");

        let required_chars = concat!(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "abcdefghijklmnopqrstuvwxyz",
            "0123456789",
            "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            "«»—№.,!?:;-()"
        );

        let mut missing = Vec::new();
        for ch in required_chars.chars() {
            if font.glyph_id(ch).0 == 0 {
                missing.push(ch);
            }
        }
        assert!(
            missing.is_empty(),
            "Embedded NotoSans-Regular.ttf is missing glyphs: {missing:?}"
        );
    }

    #[test]
    fn empty_or_corrupt_bytes_return_render_image_error() {
        let ocr = blank_ocr(100, 100);
        assert!(matches!(
            render_translated_page(&[], &ocr, &[]),
            Err(AppError::Render(RenderError::Image(_)))
        ));
        assert!(matches!(
            render_translated_page(b"not an image", &ocr, &[]),
            Err(AppError::Render(RenderError::Image(_)))
        ));
    }

    #[test]
    fn zero_bubbles_preserves_pixels_and_decodes_png_jpeg_webp_and_grayscale() {
        let mut img = RgbaImage::from_pixel(120, 80, Rgba([210, 180, 140, 255]));
        img.put_pixel(10, 10, Rgba([30, 60, 90, 255]));
        let ocr = blank_ocr(120, 80);

        let png_in = encode_rgba_as(img.clone(), ImageFormat::Png);
        let png_out = render_translated_page(&png_in, &ocr, &[]).unwrap();
        assert!(png_out.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded_png = image::load_from_memory(&png_out).unwrap().to_rgba8();
        assert_eq!(decoded_png.dimensions(), (120, 80));
        assert_eq!(decoded_png.as_raw(), img.as_raw());

        for fmt in [ImageFormat::Jpeg, ImageFormat::WebP] {
            let encoded = encode_rgba_as(img.clone(), fmt);
            let out = render_translated_page(&encoded, &ocr, &[]).unwrap();
            assert!(out.starts_with(b"\x89PNG\r\n\x1a\n"));
            let dec = image::load_from_memory(&out).unwrap();
            assert_eq!((dec.width(), dec.height()), (120, 80));
        }

        let gray = GrayImage::from_pixel(90, 70, Luma([180]));
        let mut gray_bytes = Vec::new();
        DynamicImage::ImageLuma8(gray)
            .write_to(&mut Cursor::new(&mut gray_bytes), ImageFormat::Png)
            .unwrap();
        let gray_out = render_translated_page(&gray_bytes, &blank_ocr(90, 70), &[]).unwrap();
        let dec_gray = image::load_from_memory(&gray_out).unwrap();
        assert_eq!((dec_gray.width(), dec_gray.height()), (90, 70));
    }

    #[test]
    fn render_translated_page_erases_old_text_renders_cyrillic_and_preserves_outside() {
        let mut orig = RgbaImage::from_pixel(320, 320, Rgba([100, 130, 160, 255]));
        // White speech bubble with 3px black border at (60, 60, 200, 180)
        for y in 60..240u32 {
            for x in 60..260u32 {
                let on_border = x < 63 || x >= 257 || y < 63 || y >= 237;
                orig.put_pixel(
                    x,
                    y,
                    Rgba(if on_border {
                        [10, 10, 10, 255]
                    } else {
                        [255, 255, 255, 255]
                    }),
                );
            }
        }
        // Synthetic source text block inside center
        for y in 125..175u32 {
            for x in 120..200u32 {
                if (x + y) % 2 == 0 {
                    orig.put_pixel(x, y, Rgba([15, 15, 15, 255]));
                }
            }
        }

        let png_bytes = encode_rgba_as(orig.clone(), ImageFormat::Png);
        let ocr = blank_ocr(320, 320); // Empty ocr.bubbles -> fallback ID/IoU + inset ellipse
        let bubbles = vec![TranslatedBubble {
            id: 42,
            bbox: BoundingBox {
                x: 60.0,
                y: 60.0,
                width: 200.0,
                height: 180.0,
            },
            source_text: "お待たせ！".to_string(),
            detected_language: DetectedLanguage::Japanese,
            translated_ru: "Извини за ожидание, мой друг!".to_string(),
        }];

        let out_bytes = render_translated_page(&png_bytes, &ocr, &bubbles).unwrap();
        assert!(out_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let out_img = image::load_from_memory(&out_bytes).unwrap().to_rgba8();
        assert_eq!(out_img.dimensions(), (320, 320));

        // Outside bbox must be byte-identical
        let mut changed_inside = 0usize;
        let mut new_ink = 0usize;
        for y in 0..320u32 {
            for x in 0..320u32 {
                let o = orig.get_pixel(x, y);
                let p = out_img.get_pixel(x, y);
                let inside = x >= 60 && x < 260 && y >= 60 && y < 240;
                if !inside {
                    assert_eq!(p, o, "outside pixel ({x},{y}) modified");
                } else {
                    if p != o {
                        changed_inside += 1;
                    }
                    let is_dark = p[0] < 120 && p[1] < 120 && p[2] < 120;
                    let was_dark = o[0] < 120 && o[1] < 120 && o[2] < 120;
                    if is_dark && !was_dark {
                        new_ink += 1;
                    }
                }
            }
        }
        assert!(changed_inside > 100, "expected erased source text + rendered text");
        assert!(new_ink >= 30, "expected newly rendered Cyrillic ink >= 30, got {new_ink}");
        assert_eq!(*out_img.get_pixel(60, 60), Rgba([10, 10, 10, 255]));
    }
}
