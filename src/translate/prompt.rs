use regex::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::core::{
    config::TargetLanguage,
    error::TranslateError,
    types::{DetectedLanguage, OcrBubble},
};

pub const DEFAULT_MAX_BATCH_BUBBLES: usize = 10;
pub const DEFAULT_MAX_BATCH_CHARS: usize = 1500;

#[derive(Debug, Clone)]
pub struct BatchChunk {
    pub active_indices: Vec<usize>,
    pub system_prompt: String,
    pub user_prompt: String,
}

#[derive(Debug, Clone)]
pub struct PagePromptPlan {
    pub passthroughs: Vec<(usize, String)>,
    pub chunks: Vec<BatchChunk>,
}

#[derive(Debug, Serialize)]
struct BatchInputItem<'a> {
    id: usize,
    lang: &'a str,
    text: &'a str,
}

pub fn is_translatable_text(text: &str) -> bool {
    text.chars().any(|c| c.is_alphanumeric())
}

pub fn normalize_non_translatable(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        match ch {
            '！' => out.push('!'),
            '？' => out.push('?'),
            '：' => out.push(':'),
            '；' => out.push(';'),
            '，' => out.push(','),
            '。' => out.push('.'),
            '（' => out.push('('),
            '）' => out.push(')'),
            '「' | '『' => out.push('«'),
            '」' | '』' => out.push('»'),
            '…' => out.push_str("..."),
            '　' => out.push(' '),
            '〜' | '～' => out.push('~'),
            '―' => out.push('—'),
            other => out.push(other),
        }
    }
    let normalized = out.trim().to_string();
    if normalized.is_empty() {
        trimmed.to_string()
    } else {
        normalized
    }
}

pub fn contains_cyrillic(text: &str) -> bool {
    text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

pub fn contains_cjk_or_hangul(text: &str) -> bool {
    text.chars().any(|c| {
        ('\u{3040}'..='\u{309F}').contains(&c)
            || ('\u{30A0}'..='\u{30FF}').contains(&c)
            || ('\u{4E00}'..='\u{9FFF}').contains(&c)
            || ('\u{3400}'..='\u{4DBF}').contains(&c)
            || ('\u{AC00}'..='\u{D7AF}').contains(&c)
            || ('\u{1100}'..='\u{11FF}').contains(&c)
            || ('\u{3130}'..='\u{318F}').contains(&c)
    })
}

pub fn source_lang_label(lang: &DetectedLanguage) -> String {
    match lang {
        DetectedLanguage::Auto => "auto-detected comic text (Japanese, English, Korean, or Chinese)".to_string(),
        DetectedLanguage::Japanese => "Japanese".to_string(),
        DetectedLanguage::English => "English".to_string(),
        DetectedLanguage::Korean => "Korean".to_string(),
        DetectedLanguage::Chinese => "Chinese".to_string(),
        DetectedLanguage::Russian => "Russian".to_string(),
        DetectedLanguage::Other(other) => other.clone(),
    }
}

pub fn plan_page_batches(
    bubbles: &[OcrBubble],
    source_lang: &DetectedLanguage,
    max_bubbles: usize,
    max_chars: usize,
) -> PagePromptPlan {
    plan_page_batches_for_target(
        bubbles,
        source_lang,
        TargetLanguage::Russian,
        max_bubbles,
        max_chars,
    )
}

pub fn plan_page_batches_for_target(
    bubbles: &[OcrBubble],
    source_lang: &DetectedLanguage,
    target_lang: TargetLanguage,
    max_bubbles: usize,
    max_chars: usize,
) -> PagePromptPlan {
    let max_bubbles = max_bubbles.max(1);
    let max_chars = max_chars.max(64);

    let mut passthroughs = Vec::new();
    let mut active_indices = Vec::new();

    for (idx, bubble) in bubbles.iter().enumerate() {
        if is_translatable_text(&bubble.raw_text) {
            active_indices.push(idx);
        } else {
            passthroughs.push((idx, normalize_non_translatable(&bubble.raw_text)));
        }
    }

    let mut chunks = Vec::new();
    let mut cursor = 0;
    while cursor < active_indices.len() {
        let mut chunk_indices = Vec::new();
        let mut char_budget = 0usize;

        while cursor < active_indices.len() && chunk_indices.len() < max_bubbles {
            let orig_idx = active_indices[cursor];
            let len = bubbles[orig_idx].raw_text.chars().count();
            if !chunk_indices.is_empty() && char_budget + len > max_chars {
                break;
            }
            chunk_indices.push(orig_idx);
            char_budget += len;
            cursor += 1;
        }

        let (system_prompt, user_prompt) =
            build_chunk_prompts(bubbles, &chunk_indices, source_lang, target_lang);
        chunks.push(BatchChunk {
            active_indices: chunk_indices,
            system_prompt,
            user_prompt,
        });
    }

    PagePromptPlan {
        passthroughs,
        chunks,
    }
}

fn build_chunk_prompts(
    bubbles: &[OcrBubble],
    chunk_indices: &[usize],
    page_lang: &DetectedLanguage,
    target_lang: TargetLanguage,
) -> (String, String) {
    let target_name = target_lang.prompt_name();
    let json_key = if target_lang == TargetLanguage::Russian {
        "ru"
    } else {
        "translation"
    };
    let system_prompt = format!(
        "You are an expert manga and comic translator. Translate every speech bubble into natural, \
idiomatic, concise {target_name} dialogue that fits inside comic speech bubbles.\n\
Rules:\n\
1. Translate ALL items into {target_name}. Keep emotional tone, exclamations, quotes, and meaningful line breaks.\n\
2. Do NOT add explanations, notes, romaji, or extra commentary.\n\
3. Return ONLY a valid JSON object of the form:\n\
{{\"translations\":[{{\"id\":0,\"{json_key}\":\"...\"}}]}}\n\
with exact matching \"id\" values in order."
    );

    let items: Vec<BatchInputItem<'_>> = chunk_indices
        .iter()
        .enumerate()
        .map(|(local_id, &orig_idx)| {
            let bubble = &bubbles[orig_idx];
            let lang_code = if bubble.detected_language != DetectedLanguage::Auto {
                bubble.detected_language.code()
            } else {
                page_lang.code()
            };
            BatchInputItem {
                id: local_id,
                lang: lang_code,
                text: bubble.raw_text.trim(),
            }
        })
        .collect();

    let items_json = serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".to_string());
    let lang_label = source_lang_label(page_lang);
    let user_prompt = format!(
        "Source language: {lang_label}.\nTranslate these {count} comic bubbles into {target_name} and respond ONLY with JSON {{\"translations\":[{{\"id\":0,\"{json_key}\":\"...\"}}]}}:\n{items_json}",
        count = items.len()
    );

    (system_prompt, user_prompt)
}

pub fn build_single_prompt(text: &str, source_lang: &DetectedLanguage) -> (String, String) {
    build_single_prompt_for_target(text, source_lang, TargetLanguage::Russian)
}

pub fn build_single_prompt_for_target(
    text: &str,
    source_lang: &DetectedLanguage,
    target_lang: TargetLanguage,
) -> (String, String) {
    let target_name = target_lang.prompt_name();
    let system_prompt = format!(
        "You are an expert manga and comic translator. Translate the given speech bubble into natural, \
concise {target_name} dialogue. Output ONLY the {target_name} translation with no numbering, notes, or explanations."
    );

    let lang_label = source_lang_label(source_lang);
    let user_prompt = format!(
        "Translate this {lang_label} comic dialogue into {target_name}:\n{}",
        text.trim()
    );

    (system_prompt, user_prompt)
}

fn strip_think_and_fences(raw: &str) -> String {
    let mut s = raw.trim().to_string();

    // Strip <think>...</think> blocks (case-insensitive)
    let think_re = Regex::new(r"(?is)<think>.*?</think>").expect("valid think regex");
    s = think_re.replace_all(&s, "").trim().to_string();

    // If an unclosed <think> remains at the start, keep text after it if newline separates, else strip tag
    if s.to_ascii_lowercase().starts_with("<think>") {
        s = s[7..].trim().to_string();
    }

    // Extract inner body if wrapped in ```lang\n...\n``` or ```...```
    let fence_multiline_re =
        Regex::new(r"(?is)```[a-zA-Z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```").expect("valid fence regex");
    if let Some(caps) = fence_multiline_re.captures(&s)
        && let Some(inner) = caps.get(1)
    {
        return inner.as_str().trim().to_string();
    }

    let fence_inline_re = Regex::new(r"(?is)```(.*?)```").expect("valid inline fence regex");
    if let Some(caps) = fence_inline_re.captures(&s)
        && let Some(inner) = caps.get(1)
    {
        return inner.as_str().trim().to_string();
    }

    s
}

fn find_balanced_json_slices(text: &str) -> Vec<&str> {
    let mut slices = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let open = bytes[i];
        if open != b'{' && open != b'[' {
            i += 1;
            continue;
        }
        let close = if open == b'{' { b'}' } else { b']' };
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escape = false;
        let start = i;
        let mut j = i;

        while j < bytes.len() {
            let b = bytes[j];
            if in_string {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_string = false;
                }
            } else if b == b'"' {
                in_string = true;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    slices.push(&text[start..=j]);
                    i = j + 1;
                    break;
                }
            }
            j += 1;
        }

        if depth != 0 {
            i += 1;
        }
    }

    slices
}

fn score_json_candidate(value: &Value, slots: &[Option<String>], expected_count: usize) -> (u8, u8, usize, usize) {
    let tier = match value {
        Value::Object(map) => {
            if ["translations", "items", "results", "data"]
                .iter()
                .any(|k| map.contains_key(*k))
            {
                4
            } else if map.iter().any(|(k, v)| k.trim().parse::<usize>().is_ok() && v.is_string()) {
                3
            } else {
                2
            }
        }
        Value::Array(arr) => {
            if arr.iter().any(|item| item.is_object()) {
                3
            } else {
                1
            }
        }
        _ => 0,
    };

    let raw_len_ok = match value {
        Value::Array(arr) => arr.len() == expected_count,
        Value::Object(map) => ["translations", "items", "results", "data"]
            .iter()
            .find_map(|k| map.get(*k))
            .and_then(|sub| sub.as_array())
            .map(|arr| arr.len() == expected_count)
            .unwrap_or(true),
        _ => true,
    };

    let filled_count = slots
        .iter()
        .filter(|s| s.as_deref().is_some_and(|t| !t.trim().is_empty()))
        .count();
    let cyrillic_count = slots
        .iter()
        .filter(|s| s.as_deref().is_some_and(contains_cyrillic))
        .count();
    let exact_len_match = u8::from(raw_len_ok && slots.len() == expected_count && filled_count == expected_count);

    (tier, exact_len_match, cyrillic_count, filled_count)
}

fn parse_json_value(cleaned: &str, expected_count: usize) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(cleaned) {
        return Some(v);
    }

    find_balanced_json_slices(cleaned)
        .into_iter()
        .filter_map(|slice| {
            let v = serde_json::from_str::<Value>(slice).ok()?;
            let slots = extract_slots_from_value(&v, expected_count)?;
            let score = score_json_candidate(&v, &slots, expected_count);
            Some((score, v))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, v)| v)
}

fn extract_translation_field(obj: &serde_json::Map<String, Value>) -> Option<String> {
    for key in [
        "translation",
        "ru",
        "translated_ru",
        "translated_text",
        "russian",
        "en",
        "ua",
        "uk",
        "de",
        "fr",
        "es",
        "pl",
        "pt",
        "it",
        "tr",
    ] {
        if let Some(Value::String(s)) = obj.get(key) {
            return Some(s.trim().to_string());
        }
    }
    if let Some(Value::String(s)) = obj.get("text")
        && !obj.contains_key("source_text")
    {
        return Some(s.trim().to_string());
    }
    None
}

fn parse_id_field(obj: &serde_json::Map<String, Value>) -> Option<usize> {
    let val = obj.get("id").or_else(|| obj.get("index"))?;
    match val {
        Value::Number(n) => n.as_u64().and_then(|u| usize::try_from(u).ok()),
        Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn map_id_entries_to_slots(
    entries: Vec<(Option<usize>, String)>,
    expected_count: usize,
) -> Vec<Option<String>> {
    let mut slots = vec![None; expected_count];
    if entries.is_empty() || expected_count == 0 {
        return slots;
    }

    let explicit_ids: Vec<usize> = entries.iter().filter_map(|(id, _)| *id).collect();
    if explicit_ids.len() == entries.len() {
        let zero_based = explicit_ids.iter().all(|&id| id < expected_count);
        let one_based = !zero_based
            && explicit_ids.iter().all(|&id| id >= 1 && id <= expected_count);

        if zero_based || one_based {
            let offset = usize::from(one_based);
            for (id_opt, text) in entries {
                if let Some(id) = id_opt
                    && let Some(idx) = id.checked_sub(offset)
                    && idx < expected_count
                    && slots[idx].is_none()
                    && !text.trim().is_empty()
                {
                    slots[idx] = Some(text);
                }
            }
            return slots;
        }
    }

    // Fallback positional mapping only when entry count matches expected_count
    if entries.len() == expected_count {
        for (idx, (_, text)) in entries.into_iter().enumerate() {
            if !text.trim().is_empty() {
                slots[idx] = Some(text);
            }
        }
    }

    slots
}

fn extract_slots_from_value(value: &Value, expected_count: usize) -> Option<Vec<Option<String>>> {
    match value {
        Value::Array(arr) => {
            if !arr.is_empty() && arr.iter().all(|v| v.is_string()) {
                if arr.len() != expected_count {
                    return Some(
                        (0..expected_count)
                            .map(|i| {
                                arr.get(i)
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty())
                            })
                            .collect(),
                    );
                }
                return Some(
                    arr.iter()
                        .map(|v| {
                            v.as_str()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                        })
                        .collect(),
                );
            }

            let mut entries = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object()
                    && let Some(text) = extract_translation_field(obj)
                {
                    entries.push((parse_id_field(obj), text));
                }
            }
            if entries.is_empty() {
                None
            } else {
                Some(map_id_entries_to_slots(entries, expected_count))
            }
        }
        Value::Object(map) => {
            for key in ["translations", "items", "results", "data"] {
                if let Some(sub) = map.get(key) {
                    return extract_slots_from_value(sub, expected_count);
                }
            }

            // Object keyed by numeric string IDs: {"0": "...", "1": "..."} or {"1": "..."}
            let mut numeric_entries = Vec::new();
            for (k, v) in map {
                if let Ok(id) = k.trim().parse::<usize>()
                    && let Some(s) = v.as_str()
                {
                    numeric_entries.push((Some(id), s.trim().to_string()));
                }
            }
            if !numeric_entries.is_empty() {
                return Some(map_id_entries_to_slots(numeric_entries, expected_count));
            }

            // Single array field inside object
            for v in map.values() {
                if v.is_array() {
                    return extract_slots_from_value(v, expected_count);
                }
            }
            None
        }
        _ => None,
    }
}

fn parse_numbered_lines_to_slots(cleaned: &str, expected_count: usize) -> Vec<Option<String>> {
    let line_re =
        Regex::new(r"^\s*(?:\[(\d+)\]|(\d+)\s*[.):\-])\s*(.*)$").expect("valid numbered line regex");
    let mut parsed: Vec<(usize, String)> = Vec::new();

    for line in cleaned.lines() {
        let trimmed_end = line.trim_end();
        if trimmed_end.trim().is_empty() {
            continue;
        }
        if let Some(caps) = line_re.captures(trimmed_end) {
            let num_str = caps
                .get(1)
                .or_else(|| caps.get(2))
                .map(|m| m.as_str())
                .unwrap_or("");
            if let Ok(id) = num_str.parse::<usize>() {
                let body = caps.get(3).map(|m| m.as_str().trim()).unwrap_or("");
                parsed.push((id, body.to_string()));
                continue;
            }
        }
        if let Some((_, prev_text)) = parsed.last_mut() {
            if !prev_text.is_empty() {
                prev_text.push('\n');
            }
            prev_text.push_str(trimmed_end.trim());
        }
    }

    if parsed.is_empty() {
        return vec![None; expected_count];
    }

    let entries: Vec<(Option<usize>, String)> = parsed
        .into_iter()
        .map(|(id, text)| (Some(id), text))
        .collect();
    map_id_entries_to_slots(entries, expected_count)
}

pub fn try_extract_partial_batch(raw: &str, expected_count: usize) -> Vec<Option<String>> {
    if expected_count == 0 {
        return Vec::new();
    }
    let cleaned = strip_think_and_fences(raw);

    if let Some(val) = parse_json_value(&cleaned, expected_count)
        && let Some(slots) = extract_slots_from_value(&val, expected_count)
    {
        return slots;
    }

    parse_numbered_lines_to_slots(&cleaned, expected_count)
}

pub fn parse_batch_response(raw: &str, expected_count: usize) -> Result<Vec<String>, TranslateError> {
    if expected_count == 0 {
        return Ok(Vec::new());
    }
    let cleaned = strip_think_and_fences(raw);

    // Strict structural check first for JSON wrapper / array length mismatches
    if let Some(val) = parse_json_value(&cleaned, expected_count) {
        match &val {
            Value::Array(arr) if arr.len() != expected_count => {
                return Err(TranslateError::MalformedOutput(format!(
                    "Expected {expected_count} translations in JSON array, got {}",
                    arr.len()
                )));
            }
            Value::Object(map) => {
                for key in ["translations", "items", "results", "data"] {
                    if let Some(Value::Array(arr)) = map.get(key)
                        && arr.len() != expected_count
                    {
                        return Err(TranslateError::MalformedOutput(format!(
                            "Expected {expected_count} translations in '{key}', got {}",
                            arr.len()
                        )));
                    }
                }
            }
            _ => {}
        }

        if let Some(slots) = extract_slots_from_value(&val, expected_count) {
            return collect_complete_slots(slots, expected_count);
        }
    }

    // Numbered-line fallback
    let slots = parse_numbered_lines_to_slots(&cleaned, expected_count);
    collect_complete_slots(slots, expected_count)
}

fn collect_complete_slots(
    slots: Vec<Option<String>>,
    expected_count: usize,
) -> Result<Vec<String>, TranslateError> {
    let mut out = Vec::with_capacity(expected_count);
    let mut missing = Vec::new();
    for (idx, item) in slots.into_iter().enumerate() {
        match item {
            Some(s) if !s.trim().is_empty() => out.push(s.trim().to_string()),
            _ => missing.push(idx),
        }
    }
    if !missing.is_empty() || out.len() != expected_count {
        return Err(TranslateError::MalformedOutput(format!(
            "Batch response missing slots {missing:?} (expected {expected_count})"
        )));
    }
    Ok(out)
}

pub fn clean_single_response(raw: &str, source_text: &str) -> String {
    let mut s = strip_think_and_fences(raw);

    // Strip common echoed label prefixes if present
    let prefix_re = Regex::new(r"(?i)^(?:Translation|Перевод)\s*:\s*").expect("valid prefix regex");
    s = prefix_re.replace(&s, "").trim().to_string();

    // Strip matching outer quotes if source itself did not wrap in outer quotes
    let src_trimmed = source_text.trim();
    let src_quoted = (src_trimmed.starts_with('"') && src_trimmed.ends_with('"'))
        || (src_trimmed.starts_with('«') && src_trimmed.ends_with('»'));

    if !src_quoted && s.chars().count() >= 2 {
        let chars: Vec<char> = s.chars().collect();
        let first = chars[0];
        let last = chars[chars.len() - 1];
        if (first == '"' && last == '"') || (first == '«' && last == '»') {
            s = chars[1..chars.len() - 1].iter().collect::<String>().trim().to_string();
        }
    }

    // Deduplicate numbered single-line echo like "1. Привет!"
    let num_re = Regex::new(r"^(?:\[0\]|\[1\]|0\.|1\.)\s+(.+)$").expect("valid num regex");
    if !s.contains('\n')
        && let Some(caps) = num_re.captures(&s)
        && let Some(m) = caps.get(1)
    {
        s = m.as_str().trim().to_string();
    }

    s.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::BoundingBox;

    fn make_bubble(id: usize, text: &str, lang: DetectedLanguage) -> OcrBubble {
        OcrBubble {
            id,
            bbox: BoundingBox {
                x: 10.0,
                y: 10.0,
                width: 100.0,
                height: 60.0,
            },
            is_vertical: false,
            raw_text: text.to_string(),
            detected_language: lang,
            confidence: 0.95,
            line_boxes: Vec::new(),
        }
    }

    #[test]
    fn punctuation_and_whitespace_classification() {
        assert!(!is_translatable_text(""));
        assert!(!is_translatable_text("   \n\t "));
        assert!(!is_translatable_text("！？"));
        assert!(!is_translatable_text("...――!!"));
        assert!(is_translatable_text("お待たせ！"));
        assert!(is_translatable_text("Hello!"));
        assert!(is_translatable_text("123"));

        assert_eq!(normalize_non_translatable(""), "");
        assert_eq!(normalize_non_translatable("！？"), "!?");
        assert_eq!(normalize_non_translatable("…"), "...");
    }

    #[test]
    fn batch_prompt_preserves_quotes_newlines_and_chunks_large_pages() {
        let mut bubbles = Vec::new();
        bubbles.push(make_bubble(0, "！？", DetectedLanguage::Japanese));
        for i in 1..=25 {
            bubbles.push(make_bubble(
                i,
                &format!("Hello \"friend\" #{i}!\nLine 2."),
                DetectedLanguage::English,
            ));
        }

        let plan = plan_page_batches(&bubbles, &DetectedLanguage::English, 10, 1500);
        assert_eq!(plan.passthroughs, vec![(0, "!?".to_string())]);
        assert_eq!(plan.chunks.len(), 3);
        assert_eq!(plan.chunks[0].active_indices.len(), 10);
        assert_eq!(plan.chunks[1].active_indices.len(), 10);
        assert_eq!(plan.chunks[2].active_indices.len(), 5);
        assert!(plan.chunks[0].user_prompt.contains(r#"\"friend\""#));
        assert!(plan.chunks[0].user_prompt.contains(r#"\nLine 2."#));
    }

    #[test]
    fn parse_batch_response_handles_think_fences_brackets_and_json_formats() {
        let raw_wrapped = r#"
<think>
Translating bubble 0 and 1.
</think>
Here is the JSON result:
```json
{
  "translations": [
    {"id": 0, "ru": "[Шёпот] Привет, \"друг\"!\nСтрока 2."},
    {"id": 1, "ru": "Извини за ожидание!"}
  ]
}
```
"#;
        let parsed = parse_batch_response(raw_wrapped, 2).unwrap();
        assert_eq!(parsed[0], "[Шёпот] Привет, \"друг\"!\nСтрока 2.");
        assert_eq!(parsed[1], "Извини за ожидание!");

        let raw_arr = r#"["Один", "Два", "Три"]"#;
        assert_eq!(
            parse_batch_response(raw_arr, 3).unwrap(),
            vec!["Один", "Два", "Три"]
        );

        let raw_obj_ids = r#"{"1": "Первый", "2": "Второй"}"#;
        assert_eq!(
            parse_batch_response(raw_obj_ids, 2).unwrap(),
            vec!["Первый", "Второй"]
        );

        let raw_preamble_bracket =
            r#"Note [1] before JSON: {"translations": [{"id": 0, "ru": "Готово!"}]}"#;
        assert_eq!(
            parse_batch_response(raw_preamble_bracket, 1).unwrap(),
            vec!["Готово!"]
        );

        let raw_probe_8a = r#"Steps ["read", "translate"] -> {"translations":[{"id":0,"ru":"Привет"},{"id":1,"ru":"Пока"}]}"#;
        assert_eq!(
            parse_batch_response(raw_probe_8a, 2).unwrap(),
            vec!["Привет", "Пока"]
        );

        let raw_empty_preamble_arr = r#"Tags [] -> {"translations":[{"id":0,"ru":"Привет"}]}"#;
        assert_eq!(
            parse_batch_response(raw_empty_preamble_arr, 1).unwrap(),
            vec!["Привет"]
        );

        let raw_short_preamble_arr =
            r#"Step ["1"] -> {"translations":[{"id":0,"ru":"Привет"},{"id":1,"ru":"Пока"}]}"#;
        assert_eq!(
            parse_batch_response(raw_short_preamble_arr, 2).unwrap(),
            vec!["Привет", "Пока"]
        );

        let raw_prose_arr_collision = r#"Steps ["read", "translate"] -> ["Привет", "Пока"]"#;
        assert_eq!(
            parse_batch_response(raw_prose_arr_collision, 2).unwrap(),
            vec!["Привет", "Пока"]
        );

        let raw_prose_arr = r#"Here are translations: ["Один", "Два", "Три"]"#;
        assert_eq!(
            parse_batch_response(raw_prose_arr, 3).unwrap(),
            vec!["Один", "Два", "Три"]
        );
    }

    #[test]
    fn parse_batch_response_numbered_fallback_and_mismatch_errors() {
        let numbered_one_based = "1. Сюда!\n2. Подожди\nминутку!";
        let parsed = parse_batch_response(numbered_one_based, 2).unwrap();
        assert_eq!(parsed, vec!["Сюда!", "Подожди\nминутку!"]);

        let bracketed_zero_based = "[0] Привет\n[1] Пока";
        let parsed0 = parse_batch_response(bracketed_zero_based, 2).unwrap();
        assert_eq!(parsed0, vec!["Привет", "Пока"]);

        // Missing item must fail strict parse_batch_response, while partial rescues id 0 and 2
        let missing_one = r#"{"translations":[{"id":0,"ru":"Привет"},{"id":2,"ru":"Пока"}]}"#;
        assert!(matches!(
            parse_batch_response(missing_one, 3),
            Err(TranslateError::MalformedOutput(_))
        ));

        let partial = try_extract_partial_batch(missing_one, 3);
        assert_eq!(
            partial,
            vec![Some("Привет".to_string()), None, Some("Пока".to_string())]
        );
    }

    #[test]
    fn clean_single_response_strips_think_fences_and_unrequested_quotes() {
        let raw = "<think>hmm</think>\n```text\n\"Привет, мир!\"\n```";
        assert_eq!(clean_single_response(raw, "Hello world!"), "Привет, мир!");

        assert_eq!(
            clean_single_response("translation: Привет!", "Hello!"),
            "Привет!"
        );
        assert_eq!(
            clean_single_response("перевод: Привет!", "Hello!"),
            "Привет!"
        );

        // Preserves quotes if source had quotes
        assert_eq!(
            clean_single_response("\"Привет\"", "\"Hello\""),
            "\"Привет\""
        );
    }
}
