use ab_glyph::{Font, PxScale, ScaleFont, point};
use image::{Rgba, RgbaImage};

use crate::core::types::BoundingBox;
use crate::render::inpaint::clamp_bbox;

pub fn contrast_ink_for_bg(bg: [u8; 4]) -> [u8; 4] {
    let lum = 0.299 * (bg[0] as f32) + 0.587 * (bg[1] as f32) + 0.114 * (bg[2] as f32);
    if lum >= 128.0 {
        [15, 15, 18, 255]
    } else {
        [245, 245, 248, 255]
    }
}

pub fn sanitize_for_font(font: &impl Font, raw: &str) -> String {
    let normalized_nl = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized_nl.len());

    for ch in normalized_nl.chars() {
        let mapped = match ch {
            '！' => '!',
            '？' => '?',
            '：' => ':',
            '；' => ';',
            '，' | '、' => ',',
            '。' => '.',
            '（' => '(',
            '）' => ')',
            '「' | '『' => '«',
            '」' | '』' => '»',
            '〜' | '～' => '~',
            '　' => ' ',
            '・' => '·',
            '―' => '—',
            other => other,
        };

        if mapped == '\n' {
            out.push('\n');
        } else if mapped.is_whitespace() {
            out.push(' ');
        } else if font.glyph_id(mapped).0 != 0 {
            out.push(mapped);
        } else {
            out.push('?');
        }
    }

    out.trim().to_string()
}

fn measure_width<F: Font, SF: ScaleFont<F>>(scaled: &SF, text: &str) -> f32 {
    let mut width = 0.0f32;
    let mut prev = None;
    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        if let Some(prev_gid) = prev {
            width += scaled.kern(prev_gid, gid);
        }
        width += scaled.h_advance(gid);
        prev = Some(gid);
    }
    width
}

fn push_char_broken_segments<F: Font, SF: ScaleFont<F>>(
    scaled: &SF,
    segment: &str,
    max_w: f32,
    lines: &mut Vec<String>,
) {
    let hyphen_w = measure_width(scaled, "-");
    let chars: Vec<char> = segment.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let mut buf = String::new();
        while i < chars.len() {
            let ch = chars[i];
            let mut next = buf.clone();
            next.push(ch);
            let remaining_after = chars.len() - (i + 1);
            let need_w = if remaining_after > 0 && buf.len() >= 2 {
                measure_width(scaled, &next) + hyphen_w
            } else {
                measure_width(scaled, &next)
            };
            if !buf.is_empty() && need_w > max_w {
                break;
            }
            buf.push(ch);
            i += 1;
        }
        if i < chars.len() && buf.chars().count() >= 2 && !buf.ends_with('-') {
            let mut with_hyphen = buf.clone();
            with_hyphen.push('-');
            if measure_width(scaled, &with_hyphen) <= max_w {
                buf = with_hyphen;
            }
        }
        if !buf.is_empty() {
            lines.push(buf);
        }
    }
}

fn break_overlong_word<F: Font, SF: ScaleFont<F>>(
    scaled: &SF,
    word: &str,
    max_w: f32,
    lines: &mut Vec<String>,
    used_forced_char_break: &mut bool,
) {
    if word.contains('-') {
        let parts: Vec<&str> = word.split('-').collect();
        let mut current = String::new();
        for (idx, part) in parts.iter().enumerate() {
            let piece = if idx + 1 < parts.len() {
                format!("{part}-")
            } else {
                (*part).to_string()
            };
            if piece.is_empty() {
                continue;
            }
            let cand = format!("{current}{piece}");
            if !current.is_empty() && measure_width(scaled, &cand) > max_w {
                lines.push(current);
                current = String::new();
            }
            if measure_width(scaled, &piece) > max_w {
                if !current.is_empty() {
                    lines.push(current);
                    current = String::new();
                }
                *used_forced_char_break = true;
                push_char_broken_segments(scaled, &piece, max_w, lines);
            } else {
                current.push_str(&piece);
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    } else {
        *used_forced_char_break = true;
        push_char_broken_segments(scaled, word, max_w, lines);
    }
}

pub fn wrap_lines<F: Font, SF: ScaleFont<F>>(
    scaled: &SF,
    text: &str,
    max_w: f32,
) -> (Vec<String>, bool) {
    let max_w = max_w.max(1.0);
    let mut lines = Vec::new();
    let mut used_forced_char_break = false;

    for para in text.split('\n') {
        let words: Vec<&str> = para.split_whitespace().collect();
        if words.is_empty() {
            if !lines.is_empty() {
                lines.push(String::new());
            }
            continue;
        }

        let mut current = String::new();
        for word in words {
            if current.is_empty() {
                if measure_width(scaled, word) <= max_w {
                    current.push_str(word);
                } else {
                    break_overlong_word(
                        scaled,
                        word,
                        max_w,
                        &mut lines,
                        &mut used_forced_char_break,
                    );
                }
            } else {
                let cand = format!("{current} {word}");
                if measure_width(scaled, &cand) <= max_w {
                    current = cand;
                } else {
                    lines.push(current);
                    current = String::new();
                    if measure_width(scaled, word) <= max_w {
                        current.push_str(word);
                    } else {
                        break_overlong_word(
                            scaled,
                            word,
                            max_w,
                            &mut lines,
                            &mut used_forced_char_break,
                        );
                    }
                }
            }
        }

        if !current.is_empty() {
            lines.push(current);
        }
    }

    (lines, used_forced_char_break)
}

struct ChosenLayout {
    font_size: f32,
    lines: Vec<String>,
    top_ascent: f32,
    line_step: f32,
    total_h: f32,
}

fn line_metrics<F: Font, SF: ScaleFont<F>>(scaled: &SF, size: f32) -> (f32, f32, f32) {
    // NotoSans ascent (~1.07*size) includes generous empty internal leading above capitals.
    // Using 0.90*ascent preserves Cyrillic diacritics (Ё/Й) while avoiding pushing text down into the bottom clip edge.
    let top_ascent = (scaled.ascent() * 0.92).max(size * 0.78);
    let bottom_descent = (-scaled.descent()).max(size * 0.24);
    let line_step = (size * 1.06).max(top_ascent + bottom_descent * 0.45);
    (top_ascent, bottom_descent, line_step)
}

fn build_candidate_sizes(max_size: f32, min_size: f32) -> Vec<f32> {
    let mut sizes = Vec::new();
    let mut s = max_size;
    while s > min_size + 0.01 {
        sizes.push(s);
        let step = if s > 24.0 {
            2.0
        } else if s > 14.0 {
            1.0
        } else {
            0.5
        };
        s -= step;
    }
    sizes.push(min_size);
    sizes
}

fn choose_layout(
    font: &impl Font,
    text: &str,
    avail_w: f32,
    avail_h: f32,
    font_scale: f32,
) -> ChosenLayout {
    let scale_mul = font_scale.clamp(0.6, 2.5);
    // Use generous upper bound so short 1-2 line bubbles match original comic lettering size
    let base_max = (avail_h * 0.95).min(avail_w * 0.85).clamp(18.0, 110.0);
    let max_size = (base_max * scale_mul.min(1.35)).clamp(18.0, 130.0);
    // Allow shrinking down to 5.5px on small low-res bubbles so translated words are never cut off
    let min_size = (5.5 * scale_mul.min(1.2)).clamp(5.5, 9.0);
    let readable_threshold = (14.0 * scale_mul.min(1.3)).clamp(10.0, 26.0);
    let max_w = (avail_w - 2.0).max(1.0);
    let sizes = build_candidate_sizes(max_size, min_size);

    // Pass 1: fit cleanly without mid-word forced breaks
    let mut pass1_best: Option<ChosenLayout> = None;
    for &size in &sizes {
        let scaled = font.as_scaled(PxScale::from(size));
        let (lines, forced_break) = wrap_lines(&scaled, text, max_w);
        if forced_break || lines.is_empty() {
            continue;
        }
        let (top_ascent, bottom_descent, line_step) = line_metrics(&scaled, size);
        let total_h = (lines.len() - 1) as f32 * line_step + top_ascent + bottom_descent;
        let all_fit_w = lines.iter().all(|l| measure_width(&scaled, l) <= avail_w);
        if all_fit_w && total_h <= avail_h {
            pass1_best = Some(ChosenLayout {
                font_size: size,
                lines,
                top_ascent,
                line_step,
                total_h,
            });
            break;
        }
    }

    if let Some(ref p1) = pass1_best {
        if p1.font_size >= readable_threshold {
            return ChosenLayout {
                font_size: p1.font_size,
                lines: p1.lines.clone(),
                top_ascent: p1.top_ascent,
                line_step: p1.line_step,
                total_h: p1.total_h,
            };
        }
    }

    // Pass 2: allow clean hyphenated word breaks (crucial for narrow vertical manga bubbles with Russian words)
    for &size in &sizes {
        let scaled = font.as_scaled(PxScale::from(size));
        let (lines, _) = wrap_lines(&scaled, text, max_w);
        if lines.is_empty() {
            continue;
        }
        let (top_ascent, bottom_descent, line_step) = line_metrics(&scaled, size);
        let total_h = (lines.len() - 1) as f32 * line_step + top_ascent + bottom_descent;
        let all_fit_w = lines.iter().all(|l| measure_width(&scaled, l) <= avail_w);
        if all_fit_w && total_h <= avail_h {
            if let Some(p1) = pass1_best {
                if p1.font_size >= size * 0.88 {
                    return p1;
                }
            }
            return ChosenLayout {
                font_size: size,
                lines,
                top_ascent,
                line_step,
                total_h,
            };
        }
    }

    if let Some(p1) = pass1_best {
        return p1;
    }

    // Pass 3: absolute last resort for tiny degenerate boxes — floor at 5.5px and fit maximum possible lines
    let floor_size = min_size.min(avail_h.max(5.5));
    let scaled = font.as_scaled(PxScale::from(floor_size));
    let (mut lines, _) = wrap_lines(&scaled, text, max_w);
    let (top_ascent, bottom_descent, line_step) = line_metrics(&scaled, floor_size);
    let max_lines = if avail_h >= top_ascent + bottom_descent {
        (((avail_h - (top_ascent + bottom_descent)) / line_step).floor() as usize) + 1
    } else {
        1
    };
    if lines.len() > max_lines {
        lines.truncate(max_lines);
    }
    let total_h = if lines.is_empty() {
        0.0
    } else {
        (lines.len() - 1) as f32 * line_step + top_ascent + bottom_descent
    };

    ChosenLayout {
        font_size: floor_size,
        lines,
        top_ascent,
        line_step,
        total_h,
    }
}

pub fn draw_translated_bubble(
    canvas: &mut RgbaImage,
    font: &impl Font,
    bbox: BoundingBox,
    text: &str,
    bg_color: [u8; 4],
) {
    draw_translated_bubble_scaled(canvas, font, bbox, text, bg_color, 1.0);
}

pub fn draw_translated_bubble_scaled(
    canvas: &mut RgbaImage,
    font: &impl Font,
    bbox: BoundingBox,
    text: &str,
    bg_color: [u8; 4],
    font_scale: f32,
) {
    let (img_w, img_h) = canvas.dimensions();
    let scale_mul = font_scale.clamp(0.6, 2.5);

    // When user explicitly scales font > 1.0x, expand the layout & clip box around the bubble center
    // so tight text-line bboxes don't cap the enlarged font back down to the old size.
    let effective_bbox = if scale_mul > 1.01 {
        let expand = 1.0 + (scale_mul - 1.0) * 0.55;
        let cx = bbox.x + bbox.width * 0.5;
        let cy = bbox.y + bbox.height * 0.5;
        let nw = bbox.width * expand;
        let nh = bbox.height * expand;
        BoundingBox {
            x: cx - nw * 0.5,
            y: cy - nh * 0.5,
            width: nw,
            height: nh,
        }
    } else {
        bbox
    };

    let Some((x0, y0, x1, y1)) = clamp_bbox(effective_bbox, img_w, img_h) else {
        return;
    };
    let bw = (x1 - x0) as f32;
    let bh = (y1 - y0) as f32;
    if bw < 4.0 || bh < 4.0 {
        return;
    }

    let clean_text = sanitize_for_font(font, text);
    if clean_text.is_empty() {
        return;
    }

    let pad_x = (bw * 0.025).clamp(1.0, 6.0).min(bw * 0.12);
    let pad_y = (bh * 0.025).clamp(1.0, 6.0).min(bh * 0.12);
    let inner_x = (x0 as f32) + pad_x;
    let inner_y = (y0 as f32) + pad_y;
    let avail_w = (bw - 2.0 * pad_x).max(4.0);
    let avail_h = (bh - 2.0 * pad_y).max(4.0);

    let clip_x0 = (x0 + 1).min(x1);
    let clip_x1 = x1.saturating_sub(1).max(clip_x0);
    let clip_y0 = (y0 + 1).min(y1);
    let clip_y1 = y1.saturating_sub(1).max(clip_y0);
    if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
        return;
    }

    let layout = choose_layout(font, &clean_text, avail_w, avail_h, scale_mul);
    if layout.lines.is_empty() {
        return;
    }

    let ink = contrast_ink_for_bg(bg_color);
    let scale = PxScale::from(layout.font_size);
    let scaled = font.as_scaled(scale);
    let start_top_y = inner_y + ((avail_h - layout.total_h) * 0.5).max(0.0);

    for (line_idx, line) in layout.lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        let line_w = measure_width(&scaled, line);
        let mut pen_x = inner_x + ((avail_w - line_w) * 0.5).max(0.0);
        let baseline_y = start_top_y + layout.top_ascent + (line_idx as f32) * layout.line_step;

        let mut prev_gid = None;
        for ch in line.chars() {
            let gid = scaled.glyph_id(ch);
            if let Some(prev) = prev_gid {
                pen_x += scaled.kern(prev, gid);
            }
            let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let min_x = bounds.min.x.round() as i32;
                let min_y = bounds.min.y.round() as i32;
                outlined.draw(|gx, gy, coverage| {
                    let alpha = coverage.clamp(0.0, 1.0);
                    if alpha <= 0.01 {
                        return;
                    }
                    let px = min_x + gx as i32;
                    let py = min_y + gy as i32;
                    if px >= clip_x0 as i32
                        && px < clip_x1 as i32
                        && py >= clip_y0 as i32
                        && py < clip_y1 as i32
                    {
                        let ux = px as u32;
                        let uy = py as u32;
                        let dst = canvas.get_pixel(ux, uy);
                        let inv = 1.0 - alpha;
                        let r = (dst[0] as f32 * inv + ink[0] as f32 * alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        let g = (dst[1] as f32 * inv + ink[1] as f32 * alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        let b = (dst[2] as f32 * inv + ink[2] as f32 * alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        canvas.put_pixel(ux, uy, Rgba([r, g, b, 255]));
                    }
                });
            }
            pen_x += scaled.h_advance(gid);
            prev_gid = Some(gid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::load_embedded_font;

    #[test]
    fn contrast_ink_selects_dark_on_light_and_light_on_dark() {
        let dark = contrast_ink_for_bg([235, 235, 238, 255]);
        assert!(dark[0] < 120 && dark[1] < 120 && dark[2] < 120);

        let light = contrast_ink_for_bg([24, 24, 28, 255]);
        assert!(light[0] > 200 && light[1] > 200 && light[2] > 200);
    }

    #[test]
    fn sanitize_replaces_fullwidth_cjk_punctuation() {
        let font = load_embedded_font().unwrap();
        let cleaned = sanitize_for_font(&font, "「Привет！？\u{FF0C}ёжик」");
        assert_eq!(cleaned, "«Привет!?,ёжик»");
    }

    #[test]
    fn narrow_vertical_bubble_breaks_overlong_cyrillic_word_inside_bounds() {
        let font = load_embedded_font().unwrap();
        let mut canvas = RgbaImage::from_pixel(500, 500, Rgba([255, 255, 255, 255]));
        let bbox = BoundingBox {
            x: 340.0,
            y: 120.0,
            width: 90.0,
            height: 350.0,
        };
        let long_ru = "Невероятная достопримечательность и длиннейший русский диалог для узкого облака Ёжик и Щука!";
        draw_translated_bubble(&mut canvas, &font, bbox, long_ru, [255, 255, 255, 255]);

        let mut ink_inside = 0usize;
        let mut changed_outside = 0usize;
        for y in 0..500u32 {
            for x in 0..500u32 {
                let p = canvas.get_pixel(x, y);
                let inside = x >= 340 && x < 430 && y >= 120 && y < 470;
                if inside {
                    if p[0] < 120 && p[1] < 120 && p[2] < 120 {
                        ink_inside += 1;
                    }
                } else if *p != Rgba([255, 255, 255, 255]) {
                    changed_outside += 1;
                }
            }
        }
        assert!(
            ink_inside >= 40,
            "expected substantial Cyrillic ink inside narrow bubble, got {ink_inside}"
        );
        assert_eq!(
            changed_outside, 0,
            "expected zero pixels modified outside bbox"
        );
    }

    #[test]
    fn dark_bubble_renders_light_ink_and_degenerate_boxes_never_panic() {
        let font = load_embedded_font().unwrap();
        let mut canvas = RgbaImage::from_pixel(220, 220, Rgba([20, 20, 24, 255]));
        let bbox = BoundingBox {
            x: 20.0,
            y: 20.0,
            width: 180.0,
            height: 120.0,
        };
        draw_translated_bubble(
            &mut canvas,
            &font,
            bbox,
            "Привет, мир! «Как дела?» — №1, ёжик!",
            [20, 20, 24, 255],
        );

        let light_ink_count = canvas
            .pixels()
            .filter(|p| p[0] > 200 && p[1] > 200 && p[2] > 200)
            .count();
        assert!(light_ink_count >= 40);

        for bad in [
            BoundingBox {
                x: -5.0,
                y: -5.0,
                width: 10.0,
                height: 10.0,
            },
            BoundingBox {
                x: f32::NAN,
                y: 0.0,
                width: 50.0,
                height: 50.0,
            },
            BoundingBox {
                x: 10.0,
                y: 10.0,
                width: 0.0,
                height: 0.0,
            },
        ] {
            draw_translated_bubble(&mut canvas, &font, bad, "Тест", [255, 255, 255, 255]);
        }
    }

    #[test]
    fn compact_bubble_never_clips_or_drops_last_line_at_default_scale() {
        let font = load_embedded_font().unwrap();
        let text = "ЭТО СЛОЖНЕЕ, ЧЕМ Я ДУМАЛ.";
        for (avail_w, avail_h) in [(90.0_f32, 62.0_f32), (72.0, 50.0), (60.0, 44.0)] {
            let layout = choose_layout(&font, text, avail_w, avail_h, 1.0);
            let joined = layout.lines.join(" ");
            assert!(
                joined.contains("ДУМАЛ."),
                "last word was truncated in {avail_w}x{avail_h}: lines={:?}",
                layout.lines
            );
            assert!(
                layout.total_h <= avail_h + 0.01,
                "layout height {} exceeded avail_h {} for {avail_w}x{avail_h} (font_size={})",
                layout.total_h,
                avail_h,
                layout.font_size
            );
        }
    }
}
