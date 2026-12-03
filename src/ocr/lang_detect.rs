use std::collections::HashMap;

use image::RgbImage;
use lingua::{Language, LanguageDetector, LanguageDetectorBuilder};

use crate::core::{
    error::AppError,
    types::{DetectedLanguage, OcrBubble, ReadingDirection},
};
use crate::ocr::grouping::{
    GroupedBubble, determine_reading_direction, sort_bubbles_in_reading_order,
};
use crate::ocr::recognizers::{
    OcrRecognizers, RecognitionOutput, extract_tight_bubble_crop,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScriptCounts {
    pub hiragana: usize,
    pub katakana: usize,
    pub hangul: usize,
    pub han: usize,
    pub latin: usize,
    pub cyrillic: usize,
    pub total_letters: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecognizerKind {
    Baberu,
    PpocrEn,
    PpocrKo,
    PpocrZh,
}

pub struct LangDetector {
    latin_detector: LanguageDetector,
    multi_detector: LanguageDetector,
}

impl Default for LangDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl LangDetector {
    pub fn new() -> Self {
        let latin_detector = LanguageDetectorBuilder::from_languages(&[
            Language::English,
            Language::French,
            Language::German,
            Language::Spanish,
        ])
        .build();
        let multi_detector = LanguageDetectorBuilder::from_all_languages().build();
        Self {
            latin_detector,
            multi_detector,
        }
    }

    pub fn latin_detector(&self) -> &LanguageDetector {
        &self.latin_detector
    }

    pub fn multi_detector(&self) -> &LanguageDetector {
        &self.multi_detector
    }

    pub fn classify_text(&self, text: &str, page_has_kana: bool) -> (DetectedLanguage, f32) {
        let counts = analyze_script(text);
        if counts.total_letters == 0 {
            return (DetectedLanguage::Auto, 0.0);
        }

        let kana = counts.hiragana + counts.katakana;
        if kana > 0 && (kana + counts.han) >= counts.hangul && (kana + counts.han) >= counts.latin
        {
            return (DetectedLanguage::Japanese, 1.0);
        }

        if counts.hangul > 0 && counts.hangul >= counts.han && counts.hangul >= counts.latin {
            return (DetectedLanguage::Korean, 1.0);
        }

        if counts.han > 0 && counts.han >= counts.latin {
            return if page_has_kana {
                (DetectedLanguage::Japanese, 0.90)
            } else {
                (DetectedLanguage::Chinese, 0.85)
            };
        }

        if counts.cyrillic > counts.latin {
            return (DetectedLanguage::Russian, 1.0);
        }

        let confs = self.latin_detector.compute_language_confidence_values(text);
        if let Some((top_lang, top_conf)) = confs.first().copied() {
            if top_lang == Language::English || counts.latin < 12 || top_conf < 0.60 {
                return (DetectedLanguage::English, (top_conf as f32).max(0.70));
            }
            let mapped = match top_lang {
                Language::English => DetectedLanguage::English,
                Language::French => DetectedLanguage::Other("fr".to_string()),
                Language::German => DetectedLanguage::Other("de".to_string()),
                Language::Spanish => DetectedLanguage::Other("es".to_string()),
                _ => DetectedLanguage::English,
            };
            return (mapped, top_conf as f32);
        }

        (DetectedLanguage::English, 0.70)
    }
}

pub fn analyze_script(text: &str) -> ScriptCounts {
    let mut counts = ScriptCounts::default();
    for c in text.chars() {
        match c {
            '\u{3040}'..='\u{309F}' => counts.hiragana += 1,
            '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' | '\u{FF65}'..='\u{FF9F}' => {
                counts.katakana += 1
            }
            '\u{AC00}'..='\u{D7AF}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' => {
                counts.hangul += 1
            }
            '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}' => {
                counts.han += 1
            }
            '\u{0400}'..='\u{04FF}' => counts.cyrillic += 1,
            _ if c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&c) => {
                counts.latin += 1
            }
            _ => {}
        }
    }
    counts.total_letters = counts.hiragana
        + counts.katakana
        + counts.hangul
        + counts.han
        + counts.cyrillic
        + counts.latin;
    counts
}

pub fn classify_text(
    detector: &LangDetector,
    text: &str,
    page_has_kana: bool,
) -> (DetectedLanguage, f32) {
    detector.classify_text(text, page_has_kana)
}

pub fn resolve_page_ocr_and_languages(
    detector: &LangDetector,
    recognizers: &OcrRecognizers,
    page_rgb: &RgbImage,
    grouped: &[GroupedBubble],
    lang_hint: &DetectedLanguage,
) -> Result<(DetectedLanguage, ReadingDirection, Vec<OcrBubble>), AppError> {
    if grouped.is_empty() {
        let dir = determine_reading_direction(lang_hint, &[]);
        return Ok((lang_hint.clone(), dir, Vec::new()));
    }

    if *lang_hint != DetectedLanguage::Auto {
        let mut bubbles = Vec::with_capacity(grouped.len());
        for g in grouped {
            let rec = recognizers.recognize_bubble_for_lang(
                page_rgb,
                &g.bbox,
                &g.line_boxes,
                g.is_vertical,
                lang_hint,
            )?;
            if should_drop_noise_bubble(&rec.text, g.confidence) {
                continue;
            }
            let conf = if rec.confidence > 0.0 {
                rec.confidence
            } else {
                g.confidence
            };
            let id = bubbles.len();
            bubbles.push(OcrBubble {
                id,
                bbox: g.bbox,
                is_vertical: g.is_vertical,
                raw_text: rec.text,
                detected_language: lang_hint.clone(),
                confidence: conf,
                line_boxes: g.line_boxes.clone(),
            });
        }
        let dir = determine_reading_direction(lang_hint, &bubbles);
        sort_bubbles_in_reading_order(&mut bubbles, dir);
        return Ok((lang_hint.clone(), dir, bubbles));
    }

    // Stage 1: Probe top-K=3 largest bubbles
    let mut area_order: Vec<(usize, f32)> = grouped
        .iter()
        .enumerate()
        .map(|(idx, g)| (idx, g.bbox.width * g.bbox.height))
        .collect();
    area_order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let probe_indices: Vec<usize> = area_order.into_iter().take(3).map(|(idx, _)| idx).collect();

    let mut cache: HashMap<(usize, RecognizerKind), RecognitionOutput> = HashMap::new();
    let mut probe_winners: Vec<(usize, RecognizerKind, RecognitionOutput)> =
        Vec::with_capacity(probe_indices.len());

    for &idx in &probe_indices {
        let g = &grouped[idx];
        let mut candidates: Vec<(RecognizerKind, RecognitionOutput)> = Vec::new();

        // Always probe Baberu (strong on JA vertical/horizontal and general fallback)
        let baberu_out =
            run_recognizer_cached(recognizers, page_rgb, g, idx, RecognizerKind::Baberu, &mut cache)?;
        let baberu_counts = analyze_script(&baberu_out.text);
        let baberu_strong_kana =
            (baberu_counts.hiragana + baberu_counts.katakana) > 0 && baberu_out.confidence >= 0.80;
        candidates.push((RecognizerKind::Baberu, baberu_out));

        if !baberu_strong_kana {
            let ko_out = run_recognizer_cached(
                recognizers,
                page_rgb,
                g,
                idx,
                RecognizerKind::PpocrKo,
                &mut cache,
            )?;
            candidates.push((RecognizerKind::PpocrKo, ko_out));

            if recognizers.pp_zh.is_some() {
                let zh_out = run_recognizer_cached(
                    recognizers,
                    page_rgb,
                    g,
                    idx,
                    RecognizerKind::PpocrZh,
                    &mut cache,
                )?;
                candidates.push((RecognizerKind::PpocrZh, zh_out));
            }
        }

        if !g.is_vertical || !baberu_strong_kana {
            let en_out = run_recognizer_cached(
                recognizers,
                page_rgb,
                g,
                idx,
                RecognizerKind::PpocrEn,
                &mut cache,
            )?;
            candidates.push((RecognizerKind::PpocrEn, en_out));
        }

        if let Some((best_kind, best_out)) = candidates.into_iter().max_by(|(ka, oa), (kb, ob)| {
            let sa = score_probe_candidate(*ka, oa);
            let sb = score_probe_candidate(*kb, ob);
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        }) {
            probe_winners.push((idx, best_kind, best_out));
        }
    }

    let probe_has_kana = probe_winners.iter().any(|(_, _, out)| {
        let c = analyze_script(&out.text);
        c.hiragana + c.katakana > 0
    });

    let mut probe_votes: Vec<(DetectedLanguage, usize, f32)> = Vec::new();
    for (_, _, out) in &probe_winners {
        let counts = analyze_script(&out.text);
        let (lang, _) = detector.classify_text(&out.text, probe_has_kana);
        probe_votes.push((lang, counts.total_letters, out.confidence));
    }
    let initial_dominant = aggregate_dominant_language(&probe_votes);

    // Stage 2: Full-page specialist pass + mixed-page rescue
    let mut raw_results: Vec<RecognitionOutput> = Vec::with_capacity(grouped.len());
    for (idx, g) in grouped.iter().enumerate() {
        let primary_kind = specialist_kind_for(&initial_dominant, g.is_vertical, recognizers);
        let mut best_out =
            run_recognizer_cached(recognizers, page_rgb, g, idx, primary_kind, &mut cache)?;

        // Mixed-page rescue for horizontal non-English pages (e.g. mixed_ja_en_01.png)
        if initial_dominant != DetectedLanguage::English
            && initial_dominant != DetectedLanguage::Auto
            && !g.is_vertical
        {
            let c = analyze_script(&best_out.text);
            let looks_latin_or_weak = best_out.text.is_empty()
                || best_out.confidence < 0.72
                || (c.latin > 0 && (c.hiragana + c.katakana + c.hangul + c.han) == 0);
            if looks_latin_or_weak {
                let en_out = run_recognizer_cached(
                    recognizers,
                    page_rgb,
                    g,
                    idx,
                    RecognizerKind::PpocrEn,
                    &mut cache,
                )?;
                if score_probe_candidate(RecognizerKind::PpocrEn, &en_out)
                    > score_probe_candidate(primary_kind, &best_out)
                {
                    best_out = en_out;
                }
            }
        } else if (initial_dominant == DetectedLanguage::English
            || initial_dominant == DetectedLanguage::Auto)
            && g.is_vertical
        {
            let baberu_out = run_recognizer_cached(
                recognizers,
                page_rgb,
                g,
                idx,
                RecognizerKind::Baberu,
                &mut cache,
            )?;
            if score_probe_candidate(RecognizerKind::Baberu, &baberu_out)
                > score_probe_candidate(primary_kind, &best_out)
            {
                best_out = baberu_out;
            }
        }

        // If primary still produced empty text on English, try Baberu fallback
        // (ignoring dot-noise and ultra-low-confidence hallucinations on artwork).
        if best_out.text.is_empty() && primary_kind != RecognizerKind::Baberu {
            let baberu_out = run_recognizer_cached(
                recognizers,
                page_rgb,
                g,
                idx,
                RecognizerKind::Baberu,
                &mut cache,
            )?;
            if !is_spurious_dot_noise(&baberu_out.text) && baberu_out.confidence >= 0.45 {
                best_out = baberu_out;
            }
        }

        raw_results.push(best_out);
    }

    // Recompute page_has_kana across ALL bubbles on the page
    let page_has_kana = raw_results.iter().any(|out| {
        let c = analyze_script(&out.text);
        c.hiragana + c.katakana > 0
    });

    let mut all_votes: Vec<(DetectedLanguage, usize, f32)> = Vec::with_capacity(grouped.len());
    let mut per_bubble_langs: Vec<DetectedLanguage> = Vec::with_capacity(grouped.len());
    for out in &raw_results {
        let counts = analyze_script(&out.text);
        let (lang, _) = detector.classify_text(&out.text, page_has_kana);
        all_votes.push((lang.clone(), counts.total_letters, out.confidence));
        per_bubble_langs.push(lang);
    }

    let dominant_language = aggregate_dominant_language(&all_votes);

    let mut bubbles: Vec<OcrBubble> = Vec::with_capacity(grouped.len());
    for ((g, out), bubble_lang) in grouped
        .iter()
        .zip(raw_results.into_iter())
        .zip(per_bubble_langs.into_iter())
    {
        if should_drop_noise_bubble(&out.text, g.confidence) {
            continue;
        }
        let final_bubble_lang = if bubble_lang == DetectedLanguage::Auto {
            dominant_language.clone()
        } else {
            bubble_lang
        };
        let conf = if out.confidence > 0.0 {
            out.confidence
        } else {
            g.confidence
        };
        let id = bubbles.len();
        bubbles.push(OcrBubble {
            id,
            bbox: g.bbox,
            is_vertical: g.is_vertical,
            raw_text: out.text,
            detected_language: final_bubble_lang,
            confidence: conf,
            line_boxes: g.line_boxes.clone(),
        });
    }

    let reading_direction = determine_reading_direction(&dominant_language, &bubbles);
    sort_bubbles_in_reading_order(&mut bubbles, reading_direction);

    Ok((dominant_language, reading_direction, bubbles))
}

fn is_geometric_noise_symbol(c: char) -> bool {
    matches!(
        c,
        '●' | '○'
            | '•'
            | '◦'
            | '◉'
            | '◎'
            | '■'
            | '□'
            | '▪'
            | '▫'
            | '◆'
            | '◇'
            | '▲'
            | '△'
            | '▼'
            | '▽'
            | '★'
            | '☆'
            | '※'
            | '◯'
            | '⚫'
            | '⚪'
            | '‣'
            | '⁃'
            | '∙'
            | '⋅'
    ) || ('\u{25A0}'..='\u{25FF}').contains(&c)
}

pub fn is_spurious_dot_noise(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed.chars().all(|c| {
        c.is_whitespace()
            || matches!(c, '.' | '．' | '·' | '・' | '…' | '-' | '－' | '―' | '_')
            || is_geometric_noise_symbol(c)
    })
}

fn should_drop_noise_bubble(raw_text: &str, detector_confidence: f32) -> bool {
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if !is_spurious_dot_noise(trimmed) {
        return false;
    }
    if trimmed.chars().any(is_geometric_noise_symbol) {
        return true;
    }
    detector_confidence < 0.90
}

fn specialist_kind_for(
    lang: &DetectedLanguage,
    is_vertical: bool,
    recognizers: &OcrRecognizers,
) -> RecognizerKind {
    match lang {
        DetectedLanguage::Japanese => RecognizerKind::Baberu,
        DetectedLanguage::Korean => RecognizerKind::PpocrKo,
        DetectedLanguage::Chinese => {
            if recognizers.pp_zh.is_some() {
                RecognizerKind::PpocrZh
            } else {
                RecognizerKind::Baberu
            }
        }
        DetectedLanguage::English | DetectedLanguage::Russian | DetectedLanguage::Other(_) => {
            RecognizerKind::PpocrEn
        }
        DetectedLanguage::Auto => {
            if is_vertical {
                RecognizerKind::Baberu
            } else {
                RecognizerKind::PpocrEn
            }
        }
    }
}

fn run_recognizer_cached(
    recognizers: &OcrRecognizers,
    page_rgb: &RgbImage,
    g: &GroupedBubble,
    bubble_idx: usize,
    kind: RecognizerKind,
    cache: &mut HashMap<(usize, RecognizerKind), RecognitionOutput>,
) -> Result<RecognitionOutput, AppError> {
    if let Some(existing) = cache.get(&(bubble_idx, kind)) {
        return Ok(existing.clone());
    }

    let res = match kind {
        RecognizerKind::Baberu => {
            let tight = extract_tight_bubble_crop(page_rgb, &g.bbox, &g.line_boxes);
            recognizers.baberu.recognize_crop(&tight)?
        }
        RecognizerKind::PpocrEn => {
            recognizers
                .pp_en
                .recognize_lines(page_rgb, &g.bbox, &g.line_boxes, g.is_vertical, " ")?
        }
        RecognizerKind::PpocrKo => {
            recognizers
                .pp_ko
                .recognize_lines(page_rgb, &g.bbox, &g.line_boxes, g.is_vertical, " ")?
        }
        RecognizerKind::PpocrZh => {
            if let Some(ref zh) = recognizers.pp_zh {
                zh.recognize_lines(page_rgb, &g.bbox, &g.line_boxes, g.is_vertical, "")?
            } else {
                RecognitionOutput {
                    text: String::new(),
                    confidence: 0.0,
                }
            }
        }
    };

    cache.insert((bubble_idx, kind), res.clone());
    Ok(res)
}

pub(crate) fn score_probe_candidate(kind: RecognizerKind, out: &RecognitionOutput) -> f32 {
    if out.text.trim().is_empty() {
        return 0.0;
    }
    let counts = analyze_script(&out.text);
    let coherence = match kind {
        RecognizerKind::Baberu => {
            if counts.hiragana + counts.katakana > 0 {
                1.25
            } else if counts.han > 0 {
                1.15
            } else if counts.latin > 0 {
                0.95
            } else {
                0.30
            }
        }
        RecognizerKind::PpocrKo => {
            if counts.hangul > 0 {
                1.30
            } else if counts.latin > 0 {
                0.60
            } else {
                0.25
            }
        }
        RecognizerKind::PpocrEn => {
            if counts.latin > 0 && has_clean_ascii_word(&out.text) {
                1.25
            } else if counts.latin > 0 {
                0.95
            } else {
                0.25
            }
        }
        RecognizerKind::PpocrZh => {
            if counts.han > 0 && counts.hiragana + counts.katakana == 0 {
                1.25
            } else if counts.han > 0 {
                1.05
            } else {
                0.25
            }
        }
    };
    let len_factor = (counts.total_letters as f32).clamp(0.5, 20.0);
    len_factor * out.confidence.clamp(0.0, 1.0) * coherence
}

fn has_clean_ascii_word(text: &str) -> bool {
    let mut run = 0usize;
    for c in text.chars() {
        if c.is_ascii_alphabetic() {
            run += 1;
            if run >= 2 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

pub fn aggregate_dominant_language(
    votes: &[(DetectedLanguage, usize, f32)],
) -> DetectedLanguage {
    let mut weights: HashMap<DetectedLanguage, f32> = HashMap::new();
    for (lang, letters, conf) in votes {
        if *lang == DetectedLanguage::Auto || *letters == 0 {
            continue;
        }
        let w = (*letters as f32).max(1.0) * conf.clamp(0.05, 1.0);
        *weights.entry(lang.clone()).or_insert(0.0) += w;
    }

    weights
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(lang, _)| lang)
        .unwrap_or(DetectedLanguage::Auto)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_rules_and_lingua_disambiguation() {
        let det = LangDetector::new();

        assert_eq!(
            det.classify_text("お待たせ！準備はいい？", false).0,
            DetectedLanguage::Japanese
        );
        assert_eq!(
            det.classify_text("First, check the roof!", false).0,
            DetectedLanguage::English
        );
        assert_eq!(
            det.classify_text("EXIT\nSECTOR 7", false).0,
            DetectedLanguage::English
        );
        assert_eq!(
            det.classify_text("잠깐만요! 아직 준비가 안 됐어요!", false).0,
            DetectedLanguage::Korean
        );
        assert_eq!(
            det.classify_text("等一下！前面有危险！", false).0,
            DetectedLanguage::Chinese
        );
        assert_eq!(
            det.classify_text("Привет, как дела?", false).0,
            DetectedLanguage::Russian
        );
        assert_eq!(det.classify_text("！？...", false).0, DetectedLanguage::Auto);
    }

    #[test]
    fn kanji_only_kana_consensus_resolves_japanese_vs_chinese() {
        let det = LangDetector::new();
        // Pure Kanji with page_has_kana=true -> Japanese (kanji_only_cons_ja.png)
        assert_eq!(det.classify_text("嘘！", true).0, DetectedLanguage::Japanese);
        // Pure Han with page_has_kana=false -> Chinese
        assert_eq!(
            det.classify_text("我们必须马上离开这里。", false).0,
            DetectedLanguage::Chinese
        );
    }

    #[test]
    fn aggregate_dominant_language_handles_mixed_and_empty_pages() {
        let votes = vec![
            (DetectedLanguage::Japanese, 12, 0.98),
            (DetectedLanguage::English, 11, 0.96),
            (DetectedLanguage::Japanese, 10, 0.95),
        ];
        assert_eq!(
            aggregate_dominant_language(&votes),
            DetectedLanguage::Japanese
        );

        let punct_only = vec![(DetectedLanguage::Auto, 0, 0.90)];
        assert_eq!(
            aggregate_dominant_language(&punct_only),
            DetectedLanguage::Auto
        );
    }

    #[test]
    fn dot_noise_filter_drops_dots_and_preserves_meaningful_punctuation() {
        assert!(is_spurious_dot_noise(""));
        assert!(is_spurious_dot_noise("   "));
        assert!(is_spurious_dot_noise("．．．"));
        assert!(is_spurious_dot_noise("..."));
        assert!(is_spurious_dot_noise("・ ・ … - _"));
        assert!(should_drop_noise_bubble("．．．", 0.739));
        assert!(should_drop_noise_bubble("", 0.99));
        assert!(!should_drop_noise_bubble("...", 0.95));

        assert!(!is_spurious_dot_noise("！？"));
        assert!(!is_spurious_dot_noise("!?"));
        assert!(!should_drop_noise_bubble("！？", 0.50));
        assert!(!should_drop_noise_bubble("嘘！", 0.70));
    }

    #[test]
    fn geometric_symbol_noise_dropped_even_at_high_confidence_while_speech_preserved() {
        for sym in [
            "●", "○", "••", "◦", "◉", "◎", "■□", "▪▫", "◆◇", "▲△", "▼▽", "★☆", "※",
            "●...", " ● ",
        ] {
            assert!(is_spurious_dot_noise(sym), "expected noise for {sym:?}");
            assert!(
                should_drop_noise_bubble(sym, 0.99),
                "expected high-conf drop for {sym:?}"
            );
            assert!(
                should_drop_noise_bubble(sym, 0.50),
                "expected low-conf drop for {sym:?}"
            );
        }

        for speech in ["!?", "！？", "…！", "A", "1", "嘘", "嘘！", "Go!", "●!", "★Hello"] {
            assert!(!is_spurious_dot_noise(speech), "expected keep for {speech:?}");
            assert!(
                !should_drop_noise_bubble(speech, 0.50),
                "expected keep low-conf for {speech:?}"
            );
            assert!(
                !should_drop_noise_bubble(speech, 0.99),
                "expected keep high-conf for {speech:?}"
            );
        }
    }
}
