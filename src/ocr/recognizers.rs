use std::path::Path;

use image::imageops::FilterType;
use image::RgbImage;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::SessionInputValue;
use ort::value::{DynValue, Tensor, TensorRef};

use crate::core::{
    config::AppConfig,
    error::{AppError, OcrError},
    types::{BoundingBox, DetectedLanguage},
};
use crate::ocr::ort_session::OrtSessionHandle;
use crate::runtime::{RuntimeInventory, RuntimeManager};

const BABERU_SIZE: u32 = 224;
const BABERU_MAX_ASPECT: f32 = 4.0;
const BABERU_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const BABERU_STD: [f32; 3] = [0.229, 0.224, 0.225];
const BABERU_BOS: i64 = 1;
const BABERU_EOS: usize = 2;
const BABERU_MAX_NEW_TOKENS: usize = 256;
const BABERU_REP_PENALTY: f32 = 1.2;
const BABERU_NUM_LAYERS: usize = 6;

const PPOCR_TARGET_HEIGHT: u32 = 48;

#[derive(Debug, Clone, PartialEq)]
pub struct RecognitionOutput {
    pub text: String,
    pub confidence: f32,
}

pub struct BaberuRecognizer {
    vision: OrtSessionHandle,
    prefill: OrtSessionHandle,
    step: OrtSessionHandle,
    charset: Vec<String>,
    is_content: Vec<bool>,
}

impl BaberuRecognizer {
    pub fn load(
        env: &Environment,
        vision_path: &Path,
        prefill_path: &Path,
        step_path: &Path,
        vocab_path: &Path,
        prefer_gpu: bool,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        if !vocab_path.is_file() {
            return Err(AppError::Ocr(OcrError::ModelMissing(format!(
                "baberu vocab.json not found: {}",
                vocab_path.display()
            ))));
        }
        let raw_vocab = std::fs::read_to_string(vocab_path).map_err(|e| {
            AppError::Ocr(OcrError::ModelMissing(format!(
                "Failed to read {}: {e}",
                vocab_path.display()
            )))
        })?;
        let charset: Vec<String> = serde_json::from_str(&raw_vocab).map_err(|e| {
            AppError::Ocr(OcrError::Ort(format!(
                "Failed to parse baberu vocab.json: {e}"
            )))
        })?;

        let mut is_content = vec![false; charset.len() + 4];
        for (idx, tok) in charset.iter().enumerate() {
            let mut chars = tok.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                is_content[idx + 4] =
                    !matches!(ch, 'ー' | 'ｰ' | '〜' | '~') && ch.is_alphanumeric();
            }
        }

        let vision = OrtSessionHandle::load(env, vision_path, prefer_gpu, intra_threads)?;
        let prefill = OrtSessionHandle::load(env, prefill_path, prefer_gpu, intra_threads)?;
        let step = OrtSessionHandle::load(env, step_path, prefer_gpu, intra_threads)?;

        Ok(Self {
            vision,
            prefill,
            step,
            charset,
            is_content,
        })
    }

    pub fn recognize_crop(&self, crop: &RgbImage) -> Result<RecognitionOutput, AppError> {
        let input_tensor = preprocess_baberu_crop(crop);

        // 1. Vision encoder
        let (vis_dims, vis_data) = self.vision.with_session(|sess| {
            let input_ref = TensorRef::from_array_view(&input_tensor)?;
            let outputs = sess.run(ort::inputs!["pixel_values" => input_ref])?;
            let vis_val = outputs
                .get("vision_embeds")
                .ok_or_else(|| ort::Error::new("baberu vision missing 'vision_embeds'"))?;
            let (shape, slice) = vis_val.try_extract_tensor::<f32>()?;
            let raw_dims: &[i64] = shape;
            if raw_dims.len() != 3 || raw_dims[0] != 1 || raw_dims[1] < 1 || raw_dims[2] < 1 {
                return Err(ort::Error::new(format!(
                    "Unexpected baberu vision_embeds shape: {raw_dims:?}"
                )));
            }
            let d0 = raw_dims[0] as usize;
            let d1 = raw_dims[1] as usize;
            let d2 = raw_dims[2] as usize;
            let expected = d0
                .checked_mul(d1)
                .and_then(|n| n.checked_mul(d2))
                .ok_or_else(|| ort::Error::new("baberu vision_embeds size overflow"))?;
            if slice.len() < expected {
                return Err(ort::Error::new(format!(
                    "Truncated baberu vision_embeds tensor: len {} < expected {expected}",
                    slice.len()
                )));
            }
            Ok((vec![d0, d1, d2], slice[..expected].to_vec()))
        })?;

        let vis_seq_len = vis_dims[1];

        // 2. Decoder prefill
        let (mut cur_logits, mut kv_cache) = self.prefill.with_session(|sess| {
            let vis_tensor =
                Tensor::from_array(([vis_dims[0], vis_dims[1], vis_dims[2]], vis_data))?;
            let bos_tensor = Tensor::from_array(([1usize, 1usize], vec![BABERU_BOS]))?;
            let mut outputs = sess.run(ort::inputs![
                "vision_embeds" => vis_tensor,
                "input_ids" => bos_tensor,
            ])?;

            let logits_val = outputs
                .get("logits")
                .ok_or_else(|| ort::Error::new("baberu prefill missing 'logits'"))?;
            let (l_shape, l_slice) = logits_val.try_extract_tensor::<f32>()?;
            let l_dims: &[i64] = l_shape;
            if l_dims.len() != 3 || l_dims[0] < 1 || l_dims[1] < 1 || l_dims[2] < 4 {
                return Err(ort::Error::new(format!(
                    "Unexpected baberu prefill logits shape: {l_dims:?}"
                )));
            }
            let seq_len = l_dims[1] as usize;
            let vocab_size = l_dims[2] as usize;
            let expected = seq_len
                .checked_mul(vocab_size)
                .ok_or_else(|| ort::Error::new("baberu prefill logits size overflow"))?;
            if l_slice.len() < expected {
                return Err(ort::Error::new(format!(
                    "Truncated baberu prefill logits: len {} < expected {expected}",
                    l_slice.len()
                )));
            }
            let start = (seq_len - 1) * vocab_size;
            let last_logits = l_slice[start..start + vocab_size].to_vec();

            let mut kv: Vec<DynValue> = Vec::with_capacity(BABERU_NUM_LAYERS * 2);
            for layer in 0..BABERU_NUM_LAYERS {
                let k_name = format!("present_k{layer}");
                let k_val = outputs.remove(&k_name).ok_or_else(|| {
                    ort::Error::new(format!("baberu prefill missing '{k_name}'"))
                })?;
                kv.push(k_val);
            }
            for layer in 0..BABERU_NUM_LAYERS {
                let v_name = format!("present_v{layer}");
                let v_val = outputs.remove(&v_name).ok_or_else(|| {
                    ort::Error::new(format!("baberu prefill missing '{v_name}'"))
                })?;
                kv.push(v_val);
            }

            Ok((last_logits, kv))
        })?;

        // 3. Autoregressive decode step loop (holds step mutex for this bubble)
        let (generated, probs) = self.step.with_session(|sess| {
            let mut seq: Vec<usize> = vec![BABERU_BOS as usize];
            let mut generated: Vec<usize> = Vec::new();
            let mut probs: Vec<f32> = Vec::new();
            let base_pos = (vis_seq_len + 1) as i64;

            for step_idx in 0..BABERU_MAX_NEW_TOKENS {
                let Some((nxt, raw_prob)) =
                    select_next_baberu_token(&cur_logits, &seq, &generated, &self.is_content)
                else {
                    break;
                };

                if nxt == BABERU_EOS {
                    break;
                }

                seq.push(nxt);
                generated.push(nxt);
                probs.push(raw_prob);

                if let Some(trim_len) = detect_ngram_cycle_trim_len(&generated) {
                    generated.truncate(trim_len);
                    probs.truncate(trim_len);
                    break;
                }

                if step_idx + 1 >= BABERU_MAX_NEW_TOKENS {
                    break;
                }

                let mut inputs: Vec<(String, SessionInputValue<'_>)> =
                    Vec::with_capacity(2 + BABERU_NUM_LAYERS * 2);
                inputs.push((
                    "input_ids".to_string(),
                    Tensor::from_array(([1usize, 1usize], vec![nxt as i64]))?.into(),
                ));
                inputs.push((
                    "position_ids".to_string(),
                    Tensor::from_array(([1usize, 1usize], vec![base_pos + step_idx as i64]))?.into(),
                ));

                let mut iter_kv = kv_cache.drain(..);
                for layer in 0..BABERU_NUM_LAYERS {
                    if let Some(k) = iter_kv.next() {
                        inputs.push((format!("past_k{layer}"), k.into()));
                    }
                }
                for layer in 0..BABERU_NUM_LAYERS {
                    if let Some(v) = iter_kv.next() {
                        inputs.push((format!("past_v{layer}"), v.into()));
                    }
                }
                drop(iter_kv);

                let mut outputs = sess.run(inputs)?;
                let logits_val = outputs
                    .get("logits")
                    .ok_or_else(|| ort::Error::new("baberu step missing 'logits'"))?;
                let (l_shape, l_slice) = logits_val.try_extract_tensor::<f32>()?;
                let l_dims: &[i64] = l_shape;
                if l_dims.len() != 3 || l_dims[0] < 1 || l_dims[1] < 1 || l_dims[2] < 4 {
                    return Err(ort::Error::new(format!(
                        "Unexpected baberu step logits shape: {l_dims:?}"
                    )));
                }
                let vocab_size = l_dims[2] as usize;
                let seq_len = l_dims[1] as usize;
                let expected = seq_len
                    .checked_mul(vocab_size)
                    .ok_or_else(|| ort::Error::new("baberu step logits size overflow"))?;
                if l_slice.len() < expected {
                    return Err(ort::Error::new(format!(
                        "Truncated baberu step logits: len {} < expected {expected}",
                        l_slice.len()
                    )));
                }
                let start = (seq_len - 1) * vocab_size;
                cur_logits = l_slice[start..start + vocab_size].to_vec();

                let mut next_kv: Vec<DynValue> = Vec::with_capacity(BABERU_NUM_LAYERS * 2);
                for layer in 0..BABERU_NUM_LAYERS {
                    let k_name = format!("present_k{layer}");
                    let k_val = outputs.remove(&k_name).ok_or_else(|| {
                        ort::Error::new(format!("baberu step missing '{k_name}'"))
                    })?;
                    next_kv.push(k_val);
                }
                for layer in 0..BABERU_NUM_LAYERS {
                    let v_name = format!("present_v{layer}");
                    let v_val = outputs.remove(&v_name).ok_or_else(|| {
                        ort::Error::new(format!("baberu step missing '{v_name}'"))
                    })?;
                    next_kv.push(v_val);
                }
                kv_cache = next_kv;
            }

            Ok((generated, probs))
        })?;

        let text = decode_baberu_tokens(&generated, &self.charset);
        let confidence = if probs.is_empty() {
            0.0
        } else {
            probs.iter().sum::<f32>() / probs.len() as f32
        };

        Ok(RecognitionOutput { text, confidence })
    }
}

pub struct PpOcrRecognizer {
    session: OrtSessionHandle,
    chars: Vec<String>,
}

impl PpOcrRecognizer {
    pub fn load(
        env: &Environment,
        rec_path: &Path,
        dict_path: &Path,
        prefer_gpu: bool,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        if !dict_path.is_file() {
            return Err(AppError::Ocr(OcrError::ModelMissing(format!(
                "PP-OCRv5 dict.txt not found: {}",
                dict_path.display()
            ))));
        }
        let raw_dict = std::fs::read_to_string(dict_path).map_err(|e| {
            AppError::Ocr(OcrError::ModelMissing(format!(
                "Failed to read {}: {e}",
                dict_path.display()
            )))
        })?;
        let chars = build_ppocr_charset(&raw_dict);
        let session = OrtSessionHandle::load(env, rec_path, prefer_gpu, intra_threads)?;
        Ok(Self { session, chars })
    }

    pub fn recognize_line(
        &self,
        line_crop: &RgbImage,
        is_vertical_hint: bool,
    ) -> Result<RecognitionOutput, AppError> {
        let input_tensor = preprocess_ppocr_line(line_crop, is_vertical_hint);

        let (timesteps, num_classes, probs_data) = self.session.with_session(|sess| {
            let input_ref = TensorRef::from_array_view(&input_tensor)?;
            let outputs = sess.run(ort::inputs!["x" => input_ref])?;
            let out_val = outputs
                .get("fetch_name_0")
                .ok_or_else(|| ort::Error::new("PP-OCRv5 missing 'fetch_name_0' output"))?;
            let (shape, slice) = out_val.try_extract_tensor::<f32>()?;
            let dims: &[i64] = shape;
            if dims.len() != 3 || dims[0] < 1 || dims[1] < 1 || dims[2] < 2 {
                return Err(ort::Error::new(format!(
                    "Unexpected PP-OCRv5 output shape: {dims:?}"
                )));
            }
            let t = dims[1] as usize;
            let c = dims[2] as usize;
            let expected = t
                .checked_mul(c)
                .ok_or_else(|| ort::Error::new("PP-OCRv5 output size overflow"))?;
            if slice.len() < expected {
                return Err(ort::Error::new(format!(
                    "Truncated PP-OCRv5 output tensor: len {} < expected {expected}",
                    slice.len()
                )));
            }
            Ok((t, c, slice[..expected].to_vec()))
        })?;

        Ok(ctc_greedy_decode(
            &probs_data,
            timesteps,
            num_classes,
            &self.chars,
        ))
    }

    pub fn recognize_lines(
        &self,
        page_rgb: &RgbImage,
        bubble_bbox: &BoundingBox,
        line_boxes: &[BoundingBox],
        is_vertical: bool,
        join_sep: &str,
    ) -> Result<RecognitionOutput, AppError> {
        let crops = extract_line_crops(page_rgb, bubble_bbox, line_boxes);
        if crops.is_empty() {
            return Ok(RecognitionOutput {
                text: String::new(),
                confidence: 0.0,
            });
        }

        let mut parts: Vec<String> = Vec::with_capacity(crops.len());
        let mut conf_sum = 0.0f32;
        let mut conf_count = 0usize;

        for crop in crops {
            let res = self.recognize_line(&crop, is_vertical)?;
            if !res.text.is_empty() {
                parts.push(res.text);
                conf_sum += res.confidence;
                conf_count += 1;
            }
        }

        let text = parts.join(join_sep).trim().to_string();
        let confidence = if conf_count == 0 {
            0.0
        } else {
            conf_sum / conf_count as f32
        };
        Ok(RecognitionOutput { text, confidence })
    }
}

pub struct OcrRecognizers {
    pub baberu: BaberuRecognizer,
    pub pp_en: PpOcrRecognizer,
    pub pp_ko: PpOcrRecognizer,
    pub pp_zh: Option<PpOcrRecognizer>,
}

impl OcrRecognizers {
    pub fn load_from_inventory(
        env: &Environment,
        inv: &RuntimeInventory,
        config: &AppConfig,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        let require_path = |id: &str| -> Result<std::path::PathBuf, AppError> {
            inv.artifacts
                .iter()
                .find(|a| a.id == id)
                .and_then(|a| a.resolved_path.clone())
                .ok_or_else(|| {
                    AppError::Ocr(OcrError::ModelMissing(format!(
                        "Required OCR artifact '{id}' not found under {} (check LMT_MODELS_DIR or run --setup-models)",
                        config.base_dir.display()
                    )))
                })
        };

        let baberu = BaberuRecognizer::load(
            env,
            &require_path("baberu_vision_int4")?,
            &require_path("baberu_decoder_prefill_int8")?,
            &require_path("baberu_decoder_step_int8")?,
            &require_path("baberu_vocab")?,
            config.prefer_gpu,
            intra_threads,
        )?;

        let pp_en = PpOcrRecognizer::load(
            env,
            &require_path("ppocr_v5_en_rec")?,
            &require_path("ppocr_v5_en_dict")?,
            config.prefer_gpu,
            intra_threads,
        )?;

        let pp_ko = PpOcrRecognizer::load(
            env,
            &require_path("ppocr_v5_ko_rec")?,
            &require_path("ppocr_v5_ko_dict")?,
            config.prefer_gpu,
            intra_threads,
        )?;

        let zh_rec = inv
            .artifacts
            .iter()
            .find(|a| a.id == "ppocr_v5_zh_rec")
            .and_then(|a| a.resolved_path.as_ref());
        let zh_dict = inv
            .artifacts
            .iter()
            .find(|a| a.id == "ppocr_v5_zh_dict")
            .and_then(|a| a.resolved_path.as_ref());

        let pp_zh = match (zh_rec, zh_dict) {
            (Some(rec), Some(dict)) => Some(PpOcrRecognizer::load(
                env,
                rec,
                dict,
                config.prefer_gpu,
                intra_threads,
            )?),
            _ => None,
        };

        Ok(Self {
            baberu,
            pp_en,
            pp_ko,
            pp_zh,
        })
    }

    pub fn load(
        env: &Environment,
        config: &AppConfig,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        let inv = RuntimeManager::new(config.clone()).inspect();
        Self::load_from_inventory(env, &inv, config, intra_threads)
    }

    pub fn recognize_bubble_for_lang(
        &self,
        page_rgb: &RgbImage,
        bubble_bbox: &BoundingBox,
        line_boxes: &[BoundingBox],
        is_vertical: bool,
        lang: &DetectedLanguage,
    ) -> Result<RecognitionOutput, AppError> {
        match lang {
            DetectedLanguage::Japanese => {
                let tight = extract_tight_bubble_crop(page_rgb, bubble_bbox, line_boxes);
                let out = self.baberu.recognize_crop(&tight)?;
                if out.text.is_empty() || out.confidence < 0.35 {
                    if let Some(ref zh) = self.pp_zh {
                        let zh_out = zh.recognize_lines(
                            page_rgb,
                            bubble_bbox,
                            line_boxes,
                            is_vertical,
                            "",
                        )?;
                        if !zh_out.text.is_empty() && zh_out.confidence > out.confidence {
                            return Ok(zh_out);
                        }
                    }
                }
                Ok(out)
            }
            DetectedLanguage::Korean => {
                self.pp_ko
                    .recognize_lines(page_rgb, bubble_bbox, line_boxes, is_vertical, " ")
            }
            DetectedLanguage::Chinese => {
                if let Some(ref zh) = self.pp_zh {
                    let out =
                        zh.recognize_lines(page_rgb, bubble_bbox, line_boxes, is_vertical, "")?;
                    if !out.text.is_empty() {
                        return Ok(out);
                    }
                }
                let tight = extract_tight_bubble_crop(page_rgb, bubble_bbox, line_boxes);
                self.baberu.recognize_crop(&tight)
            }
            DetectedLanguage::English
            | DetectedLanguage::Russian
            | DetectedLanguage::Other(_)
            | DetectedLanguage::Auto => {
                if !line_boxes.is_empty() || !is_vertical {
                    let out = self.pp_en.recognize_lines(
                        page_rgb,
                        bubble_bbox,
                        line_boxes,
                        is_vertical,
                        " ",
                    )?;
                    if !out.text.is_empty()
                        && (out.confidence >= 0.50 || (!is_vertical && !line_boxes.is_empty()))
                    {
                        return Ok(out);
                    }
                }
                let tight = extract_tight_bubble_crop(page_rgb, bubble_bbox, line_boxes);
                let baberu_out = self.baberu.recognize_crop(&tight)?;
                if !baberu_out.text.is_empty() {
                    Ok(baberu_out)
                } else {
                    self.pp_en
                        .recognize_lines(page_rgb, bubble_bbox, line_boxes, is_vertical, " ")
                }
            }
        }
    }
}

pub fn extract_tight_bubble_crop(
    page_rgb: &RgbImage,
    bubble_bbox: &BoundingBox,
    line_boxes: &[BoundingBox],
) -> RgbImage {
    let img_w = page_rgb.width();
    let img_h = page_rgb.height();
    let (union, pad) = if let Some(first) = line_boxes.first() {
        let mut u = *first;
        let mut min_dims: Vec<f32> = Vec::with_capacity(line_boxes.len());
        let first_min = first.width.min(first.height);
        if first_min.is_finite() && first_min > 0.0 {
            min_dims.push(first_min);
        }
        for b in &line_boxes[1..] {
            let x1 = u.x.min(b.x);
            let y1 = u.y.min(b.y);
            let x2 = (u.x + u.width).max(b.x + b.width);
            let y2 = (u.y + u.height).max(b.y + b.height);
            u = BoundingBox {
                x: x1,
                y: y1,
                width: x2 - x1,
                height: y2 - y1,
            };
            let m = b.width.min(b.height);
            if m.is_finite() && m > 0.0 {
                min_dims.push(m);
            }
        }
        let med_min = if min_dims.is_empty() {
            u.width.min(u.height).max(1.0)
        } else {
            min_dims.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            min_dims[min_dims.len() / 2]
        };
        // DBNet `det` boxes hug the eroded text core; proportional padding prevents
        // slicing glyph ascenders/descenders on thin single-line horizontal crops.
        let dyn_pad = (med_min * 0.60).clamp(10.0, 22.0);
        (u, dyn_pad)
    } else {
        // Fallback: inset bubble_bbox by 8% on each edge to avoid oval border ink
        let inset_x = bubble_bbox.width * 0.08;
        let inset_y = bubble_bbox.height * 0.08;
        (
            BoundingBox {
                x: bubble_bbox.x + inset_x,
                y: bubble_bbox.y + inset_y,
                width: (bubble_bbox.width - 2.0 * inset_x).max(4.0),
                height: (bubble_bbox.height - 2.0 * inset_y).max(4.0),
            },
            0.0f32,
        )
    };

    let x1 = (union.x - pad).max(0.0);
    let y1 = (union.y - pad).max(0.0);
    let x2 = (union.x + union.width + pad).min(img_w as f32);
    let y2 = (union.y + union.height + pad).min(img_h as f32);
    crop_clamped(page_rgb, x1, y1, x2, y2)
}

pub fn extract_line_crops(
    page_rgb: &RgbImage,
    bubble_bbox: &BoundingBox,
    line_boxes: &[BoundingBox],
) -> Vec<RgbImage> {
    let img_w = page_rgb.width() as f32;
    let img_h = page_rgb.height() as f32;
    if line_boxes.is_empty() {
        let inset_x = (bubble_bbox.width * 0.06).min(6.0);
        let inset_y = (bubble_bbox.height * 0.06).min(6.0);
        let x1 = (bubble_bbox.x + inset_x).clamp(0.0, img_w);
        let y1 = (bubble_bbox.y + inset_y).clamp(0.0, img_h);
        let x2 = (bubble_bbox.x + bubble_bbox.width - inset_x).clamp(0.0, img_w);
        let y2 = (bubble_bbox.y + bubble_bbox.height - inset_y).clamp(0.0, img_h);
        return vec![crop_clamped(page_rgb, x1, y1, x2, y2)];
    }

    let pad = 2.0f32;
    line_boxes
        .iter()
        .map(|lb| {
            let x1 = (lb.x - pad).clamp(0.0, img_w);
            let y1 = (lb.y - pad).clamp(0.0, img_h);
            let x2 = (lb.x + lb.width + pad).clamp(0.0, img_w);
            let y2 = (lb.y + lb.height + pad).clamp(0.0, img_h);
            crop_clamped(page_rgb, x1, y1, x2, y2)
        })
        .collect()
}

fn crop_clamped(page_rgb: &RgbImage, x1: f32, y1: f32, x2: f32, y2: f32) -> RgbImage {
    let img_w = page_rgb.width().max(1);
    let img_h = page_rgb.height().max(1);
    let ix1 = (x1.floor() as u32).min(img_w - 1);
    let iy1 = (y1.floor() as u32).min(img_h - 1);
    let ix2 = (x2.ceil() as u32).clamp(ix1 + 1, img_w);
    let iy2 = (y2.ceil() as u32).clamp(iy1 + 1, img_h);
    image::imageops::crop_imm(page_rgb, ix1, iy1, ix2 - ix1, iy2 - iy1).to_image()
}

pub(crate) fn preprocess_baberu_crop(crop: &RgbImage) -> Array4<f32> {
    let balanced = pad_extreme_aspect_for_baberu(crop);
    let resized = if balanced.width() == BABERU_SIZE && balanced.height() == BABERU_SIZE {
        balanced
    } else {
        image::imageops::resize(&balanced, BABERU_SIZE, BABERU_SIZE, FilterType::CatmullRom)
    };

    let mut tensor = Array4::<f32>::zeros((1, 3, BABERU_SIZE as usize, BABERU_SIZE as usize));
    let plane = (BABERU_SIZE * BABERU_SIZE) as usize;
    let raw = tensor
        .as_slice_mut()
        .expect("newly allocated Array4 is contiguous");
    let (c0, rest) = raw.split_at_mut(plane);
    let (c1, c2) = rest.split_at_mut(plane);

    let inv_255 = 1.0f32 / 255.0f32;
    let src = resized.as_raw();
    for i in 0..plane {
        let p = i * 3;
        c0[i] = (src[p] as f32 * inv_255 - BABERU_MEAN[0]) / BABERU_STD[0];
        c1[i] = (src[p + 1] as f32 * inv_255 - BABERU_MEAN[1]) / BABERU_STD[1];
        c2[i] = (src[p + 2] as f32 * inv_255 - BABERU_MEAN[2]) / BABERU_STD[2];
    }
    tensor
}

fn pad_extreme_aspect_for_baberu(crop: &RgbImage) -> RgbImage {
    let w = crop.width().max(1);
    let h = crop.height().max(1);
    let wf = w as f32;
    let hf = h as f32;

    if wf > hf * BABERU_MAX_ASPECT {
        let target_h = ((wf / BABERU_MAX_ASPECT).round() as u32).max(h);
        if target_h > h {
            let bg = border_median_rgb(crop);
            let mut canvas = RgbImage::from_pixel(w, target_h, bg);
            let dy = ((target_h - h) / 2) as i64;
            image::imageops::replace(&mut canvas, crop, 0, dy);
            return canvas;
        }
    } else if hf > wf * BABERU_MAX_ASPECT {
        let target_w = ((hf / BABERU_MAX_ASPECT).round() as u32).max(w);
        if target_w > w {
            let bg = border_median_rgb(crop);
            let mut canvas = RgbImage::from_pixel(target_w, h, bg);
            let dx = ((target_w - w) / 2) as i64;
            image::imageops::replace(&mut canvas, crop, dx, 0);
            return canvas;
        }
    }

    crop.clone()
}

fn border_median_rgb(img: &RgbImage) -> image::Rgb<u8> {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return image::Rgb([255, 255, 255]);
    }
    let mut rs = Vec::with_capacity(((w + h) * 2) as usize);
    let mut gs = Vec::with_capacity(((w + h) * 2) as usize);
    let mut bs = Vec::with_capacity(((w + h) * 2) as usize);

    for x in 0..w {
        let top = img.get_pixel(x, 0);
        rs.push(top[0]);
        gs.push(top[1]);
        bs.push(top[2]);
        if h > 1 {
            let bot = img.get_pixel(x, h - 1);
            rs.push(bot[0]);
            gs.push(bot[1]);
            bs.push(bot[2]);
        }
    }
    for y in 1..h.saturating_sub(1) {
        let left = img.get_pixel(0, y);
        rs.push(left[0]);
        gs.push(left[1]);
        bs.push(left[2]);
        if w > 1 {
            let right = img.get_pixel(w - 1, y);
            rs.push(right[0]);
            gs.push(right[1]);
            bs.push(right[2]);
        }
    }

    if rs.is_empty() {
        return image::Rgb([255, 255, 255]);
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    image::Rgb([rs[mid], gs[mid], bs[mid]])
}

pub(crate) fn preprocess_ppocr_line(crop: &RgbImage, is_vertical_hint: bool) -> Array4<f32> {
    let w = crop.width().max(1);
    let h = crop.height().max(1);
    let should_rotate = (h as f32 > w as f32 * 1.4) || (is_vertical_hint && h > w);

    // IMPORTANT: image::imageops::rotate270 is 90 degrees counter-clockwise (matches PIL ROTATE_90).
    let oriented = if should_rotate {
        image::imageops::rotate270(crop)
    } else {
        crop.clone()
    };

    let ow = oriented.width().max(1) as f32;
    let oh = oriented.height().max(1) as f32;
    let resized_w = ((PPOCR_TARGET_HEIGHT as f32 * ow / oh).round() as u32).max(8);

    let resized = image::imageops::resize(
        &oriented,
        resized_w,
        PPOCR_TARGET_HEIGHT,
        FilterType::CatmullRom,
    );

    let rw = resized_w as usize;
    let rh = PPOCR_TARGET_HEIGHT as usize;
    let plane = rw * rh;
    let mut tensor = Array4::<f32>::zeros((1, 3, rh, rw));
    let raw = tensor
        .as_slice_mut()
        .expect("newly allocated Array4 is contiguous");
    let (c0, rest) = raw.split_at_mut(plane);
    let (c1, c2) = rest.split_at_mut(plane);

    // Standard PP-OCRv5 RecPreprocess uses BGR channel order with (x / 255.0 - 0.5) / 0.5
    let src = resized.as_raw();
    for i in 0..plane {
        let p = i * 3;
        let r = src[p] as f32 / 255.0;
        let g = src[p + 1] as f32 / 255.0;
        let b = src[p + 2] as f32 / 255.0;
        c0[i] = (b - 0.5) / 0.5;
        c1[i] = (g - 0.5) / 0.5;
        c2[i] = (r - 0.5) / 0.5;
    }

    tensor
}

pub(crate) fn build_ppocr_charset(dict_contents: &str) -> Vec<String> {
    let mut chars = Vec::new();
    chars.push("<blank>".to_string());
    for line in dict_contents.lines() {
        chars.push(line.to_string());
    }
    chars.push(" ".to_string());
    chars
}

pub(crate) fn ctc_greedy_decode(
    probs: &[f32],
    timesteps: usize,
    num_classes: usize,
    chars: &[String],
) -> RecognitionOutput {
    if timesteps == 0 || num_classes == 0 || probs.len() < timesteps * num_classes {
        return RecognitionOutput {
            text: String::new(),
            confidence: 0.0,
        };
    }

    let mut out = String::new();
    let mut prev_idx: usize = 0;
    let mut prob_sum = 0.0f32;
    let mut emitted = 0usize;

    for t in 0..timesteps {
        let row = &probs[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        for (c_idx, &p) in row.iter().enumerate() {
            if p.is_finite() && p > best_prob {
                best_prob = p;
                best_idx = c_idx;
            }
        }

        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = chars.get(best_idx) {
                out.push_str(ch);
                prob_sum += best_prob.clamp(0.0, 1.0);
                emitted += 1;
            }
        }
        prev_idx = best_idx;
    }

    let text = out.trim().to_string();
    let confidence = if emitted == 0 {
        0.0
    } else {
        prob_sum / emitted as f32
    };
    RecognitionOutput { text, confidence }
}

pub(crate) fn select_next_baberu_token(
    raw_logits: &[f32],
    seq: &[usize],
    generated: &[usize],
    is_content: &[bool],
) -> Option<(usize, f32)> {
    if raw_logits.is_empty() {
        return None;
    }
    let mut penalized = raw_logits.to_vec();

    for &tok_id in seq {
        if let Some(slot) = penalized.get_mut(tok_id) {
            if *slot < 0.0 {
                *slot *= BABERU_REP_PENALTY;
            } else {
                *slot /= BABERU_REP_PENALTY;
            }
        }
    }

    if let Some(&last) = generated.last() {
        let run = generated.iter().rev().take_while(|&&id| id == last).count();
        let cap = if last > 3 {
            if is_content.get(last).copied().unwrap_or(false) {
                12
            } else {
                16
            }
        } else {
            0
        };
        if cap > 0 && run >= cap && last < penalized.len() {
            penalized[last] = f32::NEG_INFINITY;
        }
    }

    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in penalized.iter().enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    if !best_val.is_finite() {
        return None;
    }

    let prob = softmax_prob_at(raw_logits, best_idx);
    Some((best_idx, prob))
}

fn softmax_prob_at(logits: &[f32], target_idx: usize) -> f32 {
    let max_logit = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0.0;
    }
    let target = logits.get(target_idx).copied().unwrap_or(f32::NEG_INFINITY);
    if !target.is_finite() {
        return 0.0;
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += ((v - max_logit) as f64).exp();
        }
    }
    if sum_exp <= 0.0 {
        0.0
    } else {
        (((target - max_logit) as f64).exp() / sum_exp) as f32
    }
}

pub(crate) fn detect_ngram_cycle_trim_len(generated: &[usize]) -> Option<usize> {
    let n = generated.len();
    // 2-gram repeated 6 times (last 12 tokens)
    if n >= 12 {
        let pat = &generated[n - 2..n];
        let mut all_match = true;
        for rep in 1..6 {
            let start = n - (rep + 1) * 2;
            if &generated[start..start + 2] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(n - 10);
        }
    }
    // 3-gram repeated 4 times (last 12 tokens)
    if n >= 12 {
        let pat = &generated[n - 3..n];
        let mut all_match = true;
        for rep in 1..4 {
            let start = n - (rep + 1) * 3;
            if &generated[start..start + 3] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(n - 9);
        }
    }
    None
}

pub(crate) fn decode_baberu_tokens(tokens: &[usize], charset: &[String]) -> String {
    let mut out = String::new();
    for &id in tokens {
        if id >= 4
            && let Some(ch) = charset.get(id - 4)
        {
            out.push_str(ch);
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppocr_charset_and_ctc_greedy_decode() {
        let chars = build_ppocr_charset("a\nb\nc\n");
        assert_eq!(chars, vec!["<blank>", "a", "b", "c", " "]);

        // Timesteps: 'a', 'a', <blank>, 'b', ' ', 'c' -> "ab c"
        let probs = vec![
            0.05, 0.90, 0.02, 0.02, 0.01, // 'a' (1)
            0.05, 0.80, 0.05, 0.05, 0.05, // 'a' collapsed
            0.95, 0.02, 0.01, 0.01, 0.01, // blank (0)
            0.02, 0.02, 0.92, 0.02, 0.02, // 'b' (2)
            0.02, 0.02, 0.02, 0.02, 0.92, // ' ' (4)
            0.02, 0.02, 0.02, 0.90, 0.04, // 'c' (3)
        ];
        let res = ctc_greedy_decode(&probs, 6, 5, &chars);
        assert_eq!(res.text, "ab c");
        assert!((res.confidence - 0.91).abs() < 1e-4);
    }

    #[test]
    fn ppocr_vertical_crop_rotates_270_ccw_and_uses_bgr() {
        // Vertical 20x100 red strip with a green top pixel (top-left of original)
        let mut crop = RgbImage::from_pixel(20, 100, image::Rgb([255, 0, 0]));
        crop.put_pixel(0, 0, image::Rgb([0, 255, 0]));
        let tensor = preprocess_ppocr_line(&crop, true);
        assert_eq!(tensor.shape()[0], 1);
        assert_eq!(tensor.shape()[1], 3);
        assert_eq!(tensor.shape()[2], 48);
        // Rotated 90 CCW: width ~ 48 * 100 / 20 = 240
        assert_eq!(tensor.shape()[3], 240);
        // Red pixel in BGR: B=-1.0, G=-1.0, R=+1.0
        assert!((tensor[[0, 0, 24, 120]] - (-1.0)).abs() < 0.05);
        assert!((tensor[[0, 2, 24, 120]] - 1.0).abs() < 0.05);
    }

    #[test]
    fn baberu_ngram_cycle_early_stop_and_rep_penalty() {
        // 2-gram cycle repeated 6 times
        let toks = vec![10, 20, 9, 4, 9, 4, 9, 4, 9, 4, 9, 4, 9, 4];
        let trim = detect_ngram_cycle_trim_len(&toks);
        assert_eq!(trim, Some(4)); // keeps [10, 20, 9, 4]

        // 3-gram cycle repeated 4 times
        let toks3 = vec![11, 22, 33, 11, 22, 33, 11, 22, 33, 11, 22, 33];
        assert_eq!(detect_ngram_cycle_trim_len(&toks3), Some(3));

        // Non-repeating sequence -> None
        assert_eq!(detect_ngram_cycle_trim_len(&[4, 5, 6, 7, 8, 9]), None);

        // Run cap suppresses token after 12 content repetitions
        let is_content = vec![true; 10];
        let raw_logits = vec![0.0, 0.0, 0.0, 0.0, 5.0, 4.8, 0.0, 0.0, 0.0, 0.0];
        let generated = vec![4; 12];
        let (nxt, _) =
            select_next_baberu_token(&raw_logits, &generated, &generated, &is_content).unwrap();
        assert_eq!(nxt, 5);
    }

    #[test]
    fn baberu_vocab_decode_skips_special_tokens() {
        let charset = vec!["あ".to_string(), "い".to_string(), "！".to_string()];
        assert_eq!(decode_baberu_tokens(&[1, 4, 5, 6, 2], &charset), "あい！");
    }

    #[test]
    fn tight_bubble_crop_is_symmetric_near_origin_and_pads_thin_lines() {
        let page = RgbImage::from_pixel(400, 300, image::Rgb([255, 255, 255]));
        let line = BoundingBox {
            x: 2.0,
            y: 3.0,
            width: 120.0,
            height: 16.0,
        };
        let crop = extract_tight_bubble_crop(
            &page,
            &BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 150.0,
                height: 60.0,
            },
            &[line],
        );
        // dyn_pad = (16 * 0.60).clamp(10, 22) = 10 -> x: [0, 132], y: [0, 29]
        assert_eq!(crop.width(), 132);
        assert_eq!(crop.height(), 29);
    }

    #[test]
    fn baberu_preprocess_caps_extreme_horizontal_aspect_ratio() {
        // 400x32 wide horizontal crop (aspect 12.5:1) -> padded to 400x100 with border median
        let mut crop = RgbImage::from_pixel(400, 32, image::Rgb([255, 255, 255]));
        for x in 100..300 {
            crop.put_pixel(x, 16, image::Rgb([0, 0, 0]));
        }
        let balanced = pad_extreme_aspect_for_baberu(&crop);
        assert_eq!(balanced.width(), 400);
        assert_eq!(balanced.height(), 100);
        // Top padding row should be white background, center row should preserve dark stroke
        assert_eq!(*balanced.get_pixel(200, 5), image::Rgb([255, 255, 255]));
        assert_eq!(*balanced.get_pixel(200, 34 + 16), image::Rgb([0, 0, 0]));
    }
}
