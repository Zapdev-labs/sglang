use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

#[cfg(feature = "openai")]
use crate::ProcessorError;
use crate::py::{python_float, python_json, python_json_reencode};

const START_ANCHOR: &str = "<|start|>assistant";
#[cfg(feature = "openai")]
pub const BEAM_MESSAGE_START_SUFFIX: &str = START_ANCHOR;
pub const BEAM_TOOL_CLOSE_TOKEN: &str = "<|call|>";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &[
    "<|end|><|start|>assistant",
    "<|constrain|><|start|>assistant",
    "<|start|>assistant",
];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
#[cfg(not(feature = "openai"))]
#[allow(dead_code)]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
const TOOL_OPEN_PREFIX: &str = " to=";
const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];
const PARAM_OPEN_PREFIX: &str = "<rfl:parameter name=\"";
const PARAM_OPEN_SUFFIX: &str = "\">\n";
const PARAM_CLOSE: &str = "\n</rfl:parameter>";
const PARAM_FOLLOW: &str = "\n<rfl:parameter name=\"";

const ANNOTATION_KEYS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$comment",
    "$schema",
    "$id",
];
const OBJECT_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "$defs",
    "definitions",
];
const TEXT_ALLOWED_KEYS: &[&str] = &["type", "nullable", "enum", "const", "anyOf", "oneOf"];
const STRING_REGEX_KEYS: &[&str] = &["type", "format", "pattern", "minLength", "maxLength"];
const JSON_TYPE_ORDER: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];
const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_INT_STR_DIGITS: usize = 4300;

fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
    let rest = text.get(pos..)?.strip_prefix(TOOL_OPEN_PREFIX)?;
    let name_end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    if !rest[name_end..].starts_with(TOOL_OPEN_SUFFIX) {
        return None;
    }
    Some((
        name,
        pos + TOOL_OPEN_PREFIX.len() + name_end + TOOL_OPEN_SUFFIX.len(),
    ))
}

pub(crate) fn find_tool_opener(text: &str) -> Option<(usize, &str, usize)> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(TOOL_OPEN_PREFIX) {
        let start = offset + rel;
        if let Some((name, end)) = match_tool_opener_at(text, start) {
            return Some((start, name, end));
        }
        offset = start + 1;
    }
    None
}

pub(crate) fn partial_tool_opener_len(text: &str) -> usize {
    if let Some(idx) = text.rfind(TOOL_OPEN_PREFIX) {
        let rest = &text[idx + TOOL_OPEN_PREFIX.len()..];
        if rest.is_empty() {
            return text.len() - idx;
        }
        match rest.find(|c: char| c.is_whitespace() || c == '<') {
            None => return text.len() - idx,
            Some(name_end) if name_end > 0 && TOOL_OPEN_SUFFIX.starts_with(&rest[name_end..]) => {
                return text.len() - idx;
            }
            _ => {}
        }
    }
    longest_literal_prefix_hold(text, &[TOOL_OPEN_PREFIX])
}

pub(crate) fn longest_literal_prefix_hold(text: &str, literals: &[&str]) -> usize {
    let mut best = 0;
    for &lit in literals {
        let max_len = lit.len().saturating_sub(1).min(text.len());
        for len in (best + 1..=max_len).rev() {
            if lit.is_char_boundary(len)
                && text.is_char_boundary(text.len() - len)
                && text.ends_with(&lit[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

pub(crate) fn find_earliest_literal(text: &str, literals: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &lit in literals {
        if let Some(pos) = text.find(lit)
            && best.is_none_or(|(best_pos, _)| pos < best_pos)
        {
            best = Some((pos, lit.len()));
        }
    }
    best
}

pub(crate) fn closer_prefix_at_eof(text: &str, closers: &[&str]) -> Option<usize> {
    for &closer in closers {
        if !closer.ends_with(START_ANCHOR) || closer == START_ANCHOR {
            continue;
        }
        let min_cut = closer.len() - START_ANCHOR.len();
        for cut in (min_cut..closer.len()).rev() {
            if closer.is_char_boundary(cut) && text.ends_with(&closer[..cut]) {
                return Some(cut);
            }
        }
    }
    None
}

/// Prepend Beam's answer opener when continuing at an assistant message start
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`,
/// `parser/response_template.py:ResponseTemplateReasoningDetector.answer_opener`).
pub fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

#[cfg(feature = "openai")]
pub(crate) fn beam_starts_message(prefix: &str) -> bool {
    prefix.ends_with(START_ANCHOR)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RawRegionState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String },
}

struct RawRegionScan {
    state: RawRegionState,
    tail: String,
    content_opened: bool,
    reasoning_closed: bool,
}

/// Where a constrained JSON-schema grammar begins in a Beam response
/// (`parser/response_template.py:GRAMMAR_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeamGrammarStart {
    FromStart,
    AfterReasoning,
    AtAnswer,
}

fn scan_beam_regions(
    prefix: &str,
    output: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> RawRegionScan {
    let tail = match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    };
    let mut text = String::with_capacity(tail.len() + output.len());
    text.push_str(tail);
    text.push_str(output);
    let mut pos = 0usize;
    let mut state = RawRegionState::Outside;
    let mut content_opened = false;
    let mut reasoning_closed = false;
    while pos < text.len() {
        let slice = &text[pos..];
        match &state {
            RawRegionState::Outside => {
                let think_pos = slice.find(THINK_OPEN);
                let content_pos = slice.find(CONTENT_OPEN);
                let tool_match = find_tool_opener(slice);
                let earliest = [
                    think_pos.map(|p| (p, 0u8)),
                    content_pos.map(|p| (p, 1u8)),
                    tool_match.map(|(p, _, _)| (p, 2u8)),
                ]
                .into_iter()
                .flatten()
                .min_by_key(|&(p, k)| (p, k));
                match earliest {
                    Some((p, 0)) => {
                        pos += p + THINK_OPEN.len();
                        state = RawRegionState::InThinking;
                    }
                    Some((p, 1)) => {
                        pos += p + CONTENT_OPEN.len();
                        content_opened = true;
                        state = RawRegionState::InContent;
                    }
                    Some((p, 2)) => {
                        let (_, name, end) = tool_match.expect("matched tool opener");
                        let tool_name = name.to_owned();
                        pos += end.max(p);
                        state = RawRegionState::InToolCall { tool_name };
                    }
                    _ => break,
                }
            }
            RawRegionState::InThinking => {
                if let Some((p, len)) = find_earliest_literal(slice, THINK_CLOSES) {
                    pos += p + len;
                    reasoning_closed = true;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InContent => {
                if let Some((p, len)) = find_earliest_literal(slice, CONTENT_CLOSES) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InToolCall { tool_name } => {
                let keys = constrained.then(|| json_keys.get(tool_name)).flatten();
                if let Some((p, len)) = find_beam_tool_closer(slice, constrained, keys) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
        }
    }
    RawRegionScan {
        state,
        tail: text[pos..].to_owned(),
        content_opened,
        reasoning_closed,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BeamPrefixState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String, body: String },
}

pub(crate) fn beam_assistant_tail(prefix: &str) -> &str {
    match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    }
}

pub(crate) fn beam_prefix_region_state_with_keys(
    prefix: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> BeamPrefixState {
    let scan = scan_beam_regions(prefix, "", json_keys, constrained);
    match scan.state {
        RawRegionState::InContent => BeamPrefixState::InContent,
        RawRegionState::InThinking => BeamPrefixState::InThinking,
        RawRegionState::InToolCall { tool_name } => BeamPrefixState::InToolCall {
            tool_name,
            body: scan.tail,
        },
        RawRegionState::Outside => BeamPrefixState::Outside,
    }
}

#[cfg(feature = "openai")]
pub(crate) fn beam_answer_rest_structural_tag_for_prefix(prefix: &str) -> Option<String> {
    let empty = HashMap::new();
    (beam_prefix_region_state_with_keys(prefix, &empty, false) == BeamPrefixState::InContent).then(
        || {
            let tag = json!({
                "type": "structural_tag",
                "format": st_sequence(beam_answer_text()),
            });
            python_json(&tag, true)
        },
    )
}

fn beam_json_output_started(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    scan_beam_regions(prefix, output, &empty, false).content_opened
}

fn beam_reasoning_closed(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    scan_beam_regions(prefix, output, &empty, false).reasoning_closed
}

fn beam_raw_open_tool_call_closer(
    prefix: &str,
    output: &str,
    tools: &[Value],
    constrained: bool,
) -> Option<&'static str> {
    let json_keys = if constrained {
        beam_json_param_keys(tools)
    } else {
        HashMap::new()
    };
    let scan = scan_beam_regions(prefix, output, &json_keys, constrained);
    match scan.state {
        RawRegionState::InToolCall { .. }
            if closer_prefix_at_eof(&scan.tail, TOOL_CLOSES).is_none() =>
        {
            Some(BEAM_TOOL_CLOSE_TOKEN)
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub struct BeamStopSettlementConfig {
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub no_stop_trim: bool,
    pub call_token_id: Option<i64>,
    pub caller_stop_token_ids: Vec<i64>,
    pub prompt_prefix: String,
}

impl BeamStopSettlementConfig {
    pub fn active(&self) -> bool {
        self.tool_grammar || self.grammar_start.is_some()
    }

    pub fn holds_calls(&self) -> bool {
        self.tool_grammar || self.grammar_start == Some(BeamGrammarStart::AtAnswer)
    }

    pub fn needs_full_output(&self) -> bool {
        self.tool_grammar
            || matches!(
                self.grammar_start,
                Some(BeamGrammarStart::AtAnswer | BeamGrammarStart::AfterReasoning)
            )
    }
}

pub fn settle_beam_stop(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: &[Value],
) {
    if !config.active() {
        return;
    }
    let is_call_closer = matched_stop_token_id
        .is_some_and(|id| config.call_token_id.is_some_and(|call_id| call_id == id));
    let trim = if config.tool_grammar {
        let Some(matched_id) = matched_stop_token_id else {
            return;
        };
        if finish_type != Some("stop") || config.caller_stop_token_ids.contains(&matched_id) {
            return;
        }
        if !is_call_closer {
            if let Some(closer) =
                beam_raw_open_tool_call_closer(&config.prompt_prefix, full_raw_output, tools, true)
            {
                text.push_str(closer);
            }
            return;
        }
        full_raw_output
            .strip_suffix(BEAM_TOOL_CLOSE_TOKEN)
            .is_some_and(|without| {
                beam_raw_open_tool_call_closer(&config.prompt_prefix, without, tools, true)
                    .is_none()
            })
    } else {
        config.grammar_start == Some(BeamGrammarStart::FromStart)
    };
    if !is_call_closer || config.no_stop_trim || !text.ends_with(BEAM_TOOL_CLOSE_TOKEN) {
        return;
    }
    let should_trim = if !config.tool_grammar && !trim {
        match config.grammar_start {
            Some(BeamGrammarStart::AtAnswer) => {
                beam_json_output_started(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::AfterReasoning) => {
                beam_reasoning_closed(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::FromStart) => true,
            None => false,
        }
    } else {
        trim
    };
    if should_trim {
        text.truncate(text.len() - BEAM_TOOL_CLOSE_TOKEN.len());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    Complete(usize),
    Incomplete,
    Literal,
}

fn advance_json_value(text: &str, start: usize, limit: usize) -> JsonScan {
    let bytes = &text.as_bytes()[..limit];
    let mut i = start;
    while i < limit && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    if i >= limit {
        return JsonScan::Incomplete;
    }
    if !matches!(bytes[i], b'"' | b'[' | b'{') {
        return JsonScan::Literal;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    while i < limit {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
                if depth == 0 {
                    return JsonScan::Complete(i + 1);
                }
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return JsonScan::Complete(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    JsonScan::Incomplete
}

fn find_xml_tag_end(body: &str, search_from: usize, limit: usize) -> Option<usize> {
    let slice = &body[search_from..limit];
    let close_match = slice.find(PARAM_CLOSE).map(|r| search_from + r);
    let follow_match = slice.find(PARAM_FOLLOW).map(|r| search_from + r);
    match (close_match, follow_match) {
        (Some(c), Some(f)) if f < c => Some(f + 1),
        (Some(c), _) => Some(c + PARAM_CLOSE.len()),
        (None, Some(f)) => Some(f + 1),
        (None, None) => None,
    }
}

fn closer_inside_xml_content(body: &str, end: usize, json_keys: Option<&HashSet<String>>) -> bool {
    let mut pos = 0;
    while pos < end {
        let Some(rel) = body[pos..end].find(PARAM_OPEN_PREFIX) else {
            return longest_literal_prefix_hold(&body[pos..end], &[PARAM_OPEN_PREFIX]) > 0;
        };
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..end].find('"') else {
            return true;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start {
            pos = open_pos + 1;
            continue;
        }
        let after_quote = &body[key_end..end];
        if !after_quote.starts_with(PARAM_OPEN_SUFFIX) {
            if PARAM_OPEN_SUFFIX.starts_with(after_quote) {
                return true;
            }
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let is_json = json_keys.is_some_and(|keys| keys.contains(key));
        let search_from = if is_json {
            match advance_json_value(body, val_start, end) {
                JsonScan::Incomplete => return true,
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let Some(tag_end) = find_xml_tag_end(body, search_from, end) else {
            return false;
        };
        pos = tag_end;
    }
    false
}

pub(crate) fn find_beam_tool_closer(
    body: &str,
    constrained: bool,
    json_keys: Option<&HashSet<String>>,
) -> Option<(usize, usize)> {
    if !constrained {
        return find_earliest_literal(body, TOOL_CLOSES);
    }
    let mut offset = 0;
    while let Some((rel, len)) = find_earliest_literal(&body[offset..], TOOL_CLOSES) {
        let pos = offset + rel;
        if !closer_inside_xml_content(body, pos, json_keys) {
            return Some((pos, len));
        }
        offset = pos + body[pos..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

pub fn beam_json_param_keys(tools: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(params) = func.get("parameters").filter(|v| v.is_object()) else {
            continue;
        };
        let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
        let held = strict || matches!(strict_xml_arguments(params), Ok(Some(_)));
        if !held {
            continue;
        }
        let Some(props) = params.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let mut keys = HashSet::new();
        for (key, prop_schema) in props {
            let resolved = resolve_property_schema(prop_schema, params);
            let types = schema_types(&resolved);
            if !types.is_empty() && !types.iter().any(|t| t == "string") {
                keys.insert(key.clone());
            }
        }
        if !keys.is_empty() {
            out.insert(name.to_owned(), keys);
        }
    }
    out
}

pub(crate) fn parse_xml_parameters_with_json_keys(
    body: &str,
    json_keys: Option<&HashSet<String>>,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut pos = 0;
    while let Some(rel) = body[pos..].find(PARAM_OPEN_PREFIX) {
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..].find('"') else {
            break;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start || !body[key_end..].starts_with(PARAM_OPEN_SUFFIX) {
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let search_from = if json_keys.is_some_and(|keys| keys.contains(key)) {
            match advance_json_value(body, val_start, body.len()) {
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Incomplete | JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let close_match = body[search_from..]
            .find(PARAM_CLOSE)
            .map(|r| search_from + r);
        let follow_match = body[search_from..]
            .find(PARAM_FOLLOW)
            .map(|r| search_from + r);
        let (val_end, next_pos) = match (close_match, follow_match) {
            (Some(c), Some(f)) if f < c => (f, f + 1),
            (Some(c), _) => (c, c + PARAM_CLOSE.len()),
            (None, Some(f)) => (f, f + 1),
            (None, None) => {
                pos = open_pos + 1;
                continue;
            }
        };
        pairs.push((key.to_owned(), body[val_start..val_end].to_owned()));
        pos = next_pos;
    }
    pairs
}

fn resolve_local_ref<'a>(pointer: &str, root: &'a Value) -> Option<&'a Value> {
    let path = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

fn json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn order_json_types(set: &HashSet<&'static str>) -> Vec<&'static str> {
    JSON_TYPE_ORDER
        .iter()
        .copied()
        .filter(|t| set.contains(t))
        .collect()
}

fn infer_schema_types_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    if depth >= MAX_SCHEMA_DEPTH {
        return JSON_TYPE_ORDER.to_vec();
    }
    match schema {
        Value::Bool(true) => return JSON_TYPE_ORDER.to_vec(),
        Value::Bool(false) => return Vec::new(),
        _ => {}
    }
    let Value::Object(map) = schema else {
        return JSON_TYPE_ORDER.to_vec();
    };
    if let Some(Value::String(r)) = map.get("$ref") {
        if !seen.insert(r.clone()) {
            return JSON_TYPE_ORDER.to_vec();
        }
        let result = match resolve_local_ref(r, root) {
            Some(target) => infer_schema_types_rec(target, root, seen, depth + 1),
            None => JSON_TYPE_ORDER.to_vec(),
        };
        seen.remove(r);
        return result;
    }
    match map.get("type") {
        Some(Value::String(s)) => {
            if let Some(&known) = JSON_TYPE_ORDER.iter().find(|&&t| t == s.as_str()) {
                return vec![known];
            }
            return JSON_TYPE_ORDER.to_vec();
        }
        Some(Value::Array(arr)) => {
            let wanted: HashSet<&str> = arr.iter().filter_map(Value::as_str).collect();
            return JSON_TYPE_ORDER
                .iter()
                .copied()
                .filter(|t| wanted.contains(t))
                .collect();
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = map.get(kw) {
            let mut union = HashSet::new();
            for option in options {
                if option.is_object() || option.is_boolean() {
                    for t in infer_schema_types_rec(option, root, seen, depth + 1) {
                        union.insert(t);
                    }
                }
            }
            return order_json_types(&union);
        }
    }
    if let Some(Value::Array(options)) = map.get("allOf") {
        let mut constrained: Vec<HashSet<&'static str>> = Vec::new();
        for option in options {
            if option.is_object() || option.is_boolean() {
                let set: HashSet<&'static str> =
                    infer_schema_types_rec(option, root, seen, depth + 1)
                        .into_iter()
                        .collect();
                if set.len() < JSON_TYPE_ORDER.len() {
                    constrained.push(set);
                }
            }
        }
        if let Some((first, rest)) = constrained.split_first() {
            let mut result = first.clone();
            if result.contains("number") {
                result.insert("integer");
            }
            for types in rest {
                let mut widened = types.clone();
                if widened.contains("number") {
                    widened.insert("integer");
                }
                result.retain(|t| widened.contains(t));
            }
            if result.contains("number") && result.contains("integer") {
                result.remove("integer");
            }
            return order_json_types(&result);
        }
    }
    if let Some(c) = map.get("const") {
        return vec![json_value_type(c)];
    }
    if let Some(Value::Array(items)) = map.get("enum") {
        let mut set = HashSet::new();
        for item in items {
            set.insert(json_value_type(item));
        }
        return order_json_types(&set);
    }
    for key in [
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "minProperties",
        "maxProperties",
    ] {
        if map.contains_key(key) {
            return vec!["object"];
        }
    }
    for key in [
        "items",
        "prefixItems",
        "contains",
        "minItems",
        "maxItems",
        "uniqueItems",
    ] {
        if map.contains_key(key) {
            return vec!["array"];
        }
    }
    for key in ["pattern", "format", "minLength", "maxLength"] {
        if map.contains_key(key) {
            return vec!["string"];
        }
    }
    for key in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ] {
        if map.contains_key(key) {
            return vec!["number"];
        }
    }
    JSON_TYPE_ORDER.to_vec()
}

pub(crate) fn resolve_property_schema(schema: &Value, root: &Value) -> Value {
    let mut seen = HashSet::new();
    resolve_schema_rec(schema, root, &mut seen, 0).unwrap_or_else(|| schema.clone())
}

fn resolve_schema_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let Value::Object(map) = schema else {
        return Some(schema.clone());
    };
    let has_ref = map.contains_key("$ref");
    let has_all_of = map.contains_key("allOf");
    if has_ref ^ has_all_of {
        let rest_allowed = map.keys().all(|k| {
            k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
        });
        if rest_allowed {
            if let Some(Value::String(r)) = map.get("$ref") {
                if !seen.insert(r.clone()) {
                    return None;
                }
                let resolved = match resolve_local_ref(r, root) {
                    Some(Value::Object(target)) => {
                        let mut merged = target.clone();
                        for (k, v) in map {
                            if k != "$ref" && k != "allOf" {
                                merged.insert(k.clone(), v.clone());
                            }
                        }
                        resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1)
                    }
                    _ => Some(schema.clone()),
                };
                seen.remove(r);
                return resolved;
            } else if let Some(Value::Array(branches)) = map.get("allOf")
                && branches.len() == 1
                && let Value::Object(target) = &branches[0]
            {
                let mut merged = target.clone();
                for (k, v) in map {
                    if k != "$ref" && k != "allOf" {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                return resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1);
            }
        }
    }
    let mut out = map.clone();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(items)) = map.get(kw) {
            let mut resolved = Vec::with_capacity(items.len());
            for item in items {
                resolved.push(resolve_schema_rec(item, root, seen, depth + 1)?);
            }
            out.insert(kw.to_owned(), Value::Array(resolved));
        }
    }
    if !out.contains_key("type") && !out.contains_key("anyOf") && !out.contains_key("oneOf") {
        let out_val = Value::Object(out.clone());
        let inferred = infer_schema_types_rec(&out_val, root, seen, depth);
        if inferred.len() < JSON_TYPE_ORDER.len() {
            if inferred.len() == 1 {
                out.insert("type".to_owned(), Value::String(inferred[0].to_owned()));
            } else if !inferred.is_empty() {
                out.insert(
                    "type".to_owned(),
                    Value::Array(
                        inferred
                            .into_iter()
                            .map(|t| Value::String(t.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
    }
    Some(Value::Object(out))
}

pub(crate) fn schema_types(schema: &Value) -> Vec<String> {
    let Value::Object(map) = schema else {
        return Vec::new();
    };
    let mut types = Vec::new();
    match map.get("type") {
        Some(Value::String(s)) => types.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    types.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                types.extend(schema_types(branch));
            }
        }
    }
    if map.get("nullable") == Some(&Value::Bool(true)) && !types.iter().any(|t| t == "null") {
        types.push("null".to_owned());
    }
    types
}

fn parse_int_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (neg, body) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if body.is_empty()
        || body.len() > MAX_INT_STR_DIGITS
        || !body.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let stripped = body.trim_start_matches('0');
    if stripped.is_empty() {
        Some("0".to_owned())
    } else if neg {
        Some(format!("-{stripped}"))
    } else {
        Some(stripped.to_owned())
    }
}

fn is_strict_json_int(raw: &str) -> bool {
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    !digits.is_empty()
        && digits.len() <= MAX_INT_STR_DIGITS
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 1 || !digits.starts_with('0'))
}

fn raw_json_matches_type(raw: &str, type_name: &str) -> bool {
    if is_strict_json_int(raw) {
        return type_name == "integer" || type_name == "number";
    }
    let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    match decoded {
        Value::Bool(_) => type_name == "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            type_name == "integer" || type_name == "number"
        }
        Value::Number(_) => type_name == "number",
        Value::Null => type_name == "null",
        Value::Object(_) => type_name == "object",
        Value::Array(_) => type_name == "array",
        Value::String(_) => type_name == "string",
    }
}

fn raw_is_valid_json(raw: &str) -> bool {
    is_strict_json_int(raw) || serde_json::from_str::<Value>(raw).is_ok()
}

pub(crate) fn coerce_xml_value(raw: &str, types: &[String]) -> String {
    let mut active: Vec<&str> = types.iter().map(String::as_str).collect();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        if raw != raw.trim() || !raw_is_valid_json(raw) {
            return python_json(&Value::String(raw.to_owned()), false);
        }
        active.retain(|&t| raw_json_matches_type(raw, t));
    }
    for type_name in active {
        match type_name {
            "integer" => {
                if let Some(int_str) = parse_int_str(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                    && num.fract() == 0.0
                {
                    return if num == 0.0 {
                        "0".to_owned()
                    } else {
                        format!("{num:.0}")
                    };
                }
            }
            "number" => {
                if let Some(int_str) = parse_int_str(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                {
                    if num.fract() == 0.0 && !raw.contains('.') {
                        return if num == 0.0 {
                            "0".to_owned()
                        } else {
                            format!("{num:.0}")
                        };
                    }
                    return python_float(num);
                }
            }
            "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => return "true".to_owned(),
                "false" | "0" => return "false".to_owned(),
                _ => {}
            },
            "null" => match raw.trim() {
                "null" | "None" => return "null".to_owned(),
                _ => {}
            },
            "object" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('{')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            "array" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('[')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            _ => {}
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
}

fn st_const(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

fn st_one_of(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        elements.pop().expect("single element")
    } else {
        json!({"type": "or", "elements": elements})
    }
}

#[cfg(feature = "openai")]
fn st_const_strings(values: &[&str]) -> Value {
    st_one_of(values.iter().map(|v| st_const(v)).collect())
}

fn st_sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

fn st_optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

fn st_tag(begin: String, content: Value, ends: Vec<String>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": ends})
}

fn beam_param_excludes() -> Vec<String> {
    vec![
        TOOL_CLOSES[0].to_owned(),
        TOOL_CLOSES[1].to_owned(),
        PARAM_FOLLOW.to_owned(),
        PARAM_CLOSE.to_owned(),
    ]
}

fn st_any_text(excludes: Vec<String>) -> Value {
    if excludes.is_empty() {
        json!({"type": "any_text"})
    } else {
        json!({"type": "any_text", "excludes": excludes})
    }
}

fn st_json_schema(schema: Value) -> Value {
    json!({"type": "json_schema", "json_schema": schema})
}

fn beam_any_text() -> Value {
    st_any_text(beam_param_excludes())
}

fn beam_param_ends(last: bool) -> Vec<String> {
    if last {
        vec![PARAM_CLOSE.to_owned()]
    } else {
        vec![
            format!("{PARAM_CLOSE}{PARAM_OPEN_PREFIX}"),
            format!("{PARAM_CLOSE}\n{PARAM_OPEN_PREFIX}"),
            PARAM_FOLLOW.to_owned(),
        ]
    }
}

fn beam_wrap_arguments(body: Value, optional: bool) -> Value {
    let wrapped = st_sequence(vec![
        json!({"type": "regex", "pattern": "\\n?"}),
        st_const(PARAM_OPEN_PREFIX),
        body,
    ]);
    if optional {
        st_optional(wrapped)
    } else {
        wrapped
    }
}

fn beam_any_parameters() -> Value {
    let param = |last: bool| {
        st_tag(
            String::new(),
            st_sequence(vec![
                json!({"type": "regex", "pattern": "[^\"]+"}),
                st_const(PARAM_OPEN_SUFFIX),
                beam_any_text(),
            ]),
            beam_param_ends(last),
        )
    };
    let more = json!({"type": "star", "content": param(false)});
    beam_wrap_arguments(st_sequence(vec![more, param(true)]), true)
}

fn string_choices(schema: &Value) -> Option<Vec<String>> {
    let Value::Object(map) = schema else {
        return None;
    };
    if let Some(c) = map.get("const") {
        return c.as_str().map(|s| vec![s.to_owned()]);
    }
    let Value::Array(items) = map.get("enum")? else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

fn valid_xml_param_key(key: &str) -> bool {
    if key.is_empty() || key.contains('"') {
        return false;
    }
    let sample = format!("{PARAM_OPEN_PREFIX}{key}{PARAM_OPEN_SUFFIX}0{PARAM_CLOSE}");
    if TOOL_CLOSES.iter().any(|closer| sample.contains(closer)) {
        return false;
    }
    let parsed = parse_xml_parameters_with_json_keys(&sample, None);
    parsed.len() == 1 && parsed[0].0 == key
}

fn string_format_regex(format: &str) -> Option<&'static str> {
    match format {
        "date" => Some(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
        "time" => Some(
            r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "date-time" => Some(
            r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])T(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "email" => Some(
            r"[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+(?:\.[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+)*@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9])*",
        ),
        "hostname" => {
            Some(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
        }
        "ipv4" => Some(
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])",
        ),
        "uuid" => Some(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"),
        "uri" => Some(
            r"[A-Za-z][A-Za-z+.-]*:(?://(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:-]|%[0-9A-Fa-f]{2})*@)?(?:[A-Za-z0-9_.~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*(?::[0-9]*)?(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*|/?(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})+(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*)?)(?:\?(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?(?:#(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?",
        ),
        _ => None,
    }
}

fn parse_regex_hex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    digits: usize,
) -> Option<char> {
    let mut val = 0u32;
    for _ in 0..digits {
        let d = chars.next()?.to_digit(16)?;
        val = (val << 4) | d;
    }
    char::from_u32(val)
}

fn decode_regex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<Result<char, char>> {
    let esc = chars.next()?;
    match esc {
        'n' => Some(Ok('\n')),
        'r' => Some(Ok('\r')),
        't' => Some(Ok('\t')),
        'f' => Some(Ok('\x0c')),
        'v' => Some(Ok('\x0b')),
        'a' => Some(Ok('\x07')),
        'b' => Some(Ok('\x08')),
        'x' => parse_regex_hex_escape(chars, 2).map(Ok),
        'u' => parse_regex_hex_escape(chars, 4).map(Ok),
        'U' => parse_regex_hex_escape(chars, 8).map(Ok),
        's' | 'S' | 'd' | 'D' | 'w' | 'W' => Some(Err(esc)),
        other => Some(Ok(other)),
    }
}

fn regex_may_write_beam_exclude(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' | '\n' | '.' => return true,
            '\\' => match decode_regex_escape(&mut chars) {
                Some(Ok('<' | '\n')) => return true,
                Some(Err('s' | 'S' | 'D' | 'W')) => return true,
                Some(Ok(_) | Err(_)) => {}
                None => return true,
            },
            '[' => {
                let negated = chars.next_if_eq(&'^').is_some();
                let mut has_lt = false;
                let mut has_nl = false;
                let mut first = true;
                let mut prev: Option<char> = None;
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == ']' && !first {
                        closed = true;
                        break;
                    }
                    first = false;
                    if c == '-' && prev.is_some() && chars.peek().is_some_and(|&next| next != ']') {
                        let start = prev.take().unwrap();
                        let end = match chars.next() {
                            Some('\\') => match decode_regex_escape(&mut chars) {
                                Some(Ok(e)) => e,
                                _ => return true,
                            },
                            Some(e) => e,
                            None => return true,
                        };
                        if (start..=end).contains(&'<') {
                            has_lt = true;
                        }
                        if (start..=end).contains(&'\n') {
                            has_nl = true;
                        }
                        continue;
                    }
                    match c {
                        '\\' => match decode_regex_escape(&mut chars) {
                            Some(Ok(decoded)) => {
                                has_lt |= decoded == '<';
                                has_nl |= decoded == '\n';
                                prev = Some(decoded);
                            }
                            Some(Err('s')) => {
                                has_nl = true;
                                prev = None;
                            }
                            Some(Err('S')) => {
                                has_lt = true;
                                prev = None;
                            }
                            Some(Err('D' | 'W')) => {
                                has_lt = true;
                                has_nl = true;
                                prev = None;
                            }
                            Some(Err(_)) => prev = None,
                            None => return true,
                        },
                        other => {
                            has_lt |= other == '<';
                            has_nl |= other == '\n';
                            prev = Some(other);
                        }
                    }
                }
                if !closed {
                    return true;
                }
                if negated {
                    if !(has_lt && has_nl) {
                        return true;
                    }
                } else if has_lt || has_nl {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn strict_string_regex(map: &Map<String, Value>, types: &[String]) -> Option<Value> {
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !STRING_REGEX_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    if types.len() != 1 || types[0] != "string" {
        return None;
    }
    let pattern = if let Some(fmt) = map.get("format") {
        string_format_regex(fmt.as_str()?)?
    } else {
        map.get("pattern")?.as_str()?
    };
    if regex_may_write_beam_exclude(pattern) || regex::Regex::new(pattern).is_err() {
        return None;
    }
    Some(json!({"type": "regex", "pattern": pattern}))
}

fn strict_text_param_value(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    if resolved == Value::Bool(true) {
        return Some(beam_any_text());
    }
    let Value::Object(map) = &resolved else {
        return None;
    };
    let types = schema_types(&resolved);
    if map.contains_key("format") || map.contains_key("pattern") {
        return strict_string_regex(map, &types);
    }
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !TEXT_ALLOWED_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    let has_branches = map
        .get("anyOf")
        .and_then(Value::as_array)
        .is_some_and(|b| !b.is_empty())
        || map
            .get("oneOf")
            .and_then(Value::as_array)
            .is_some_and(|b| !b.is_empty());
    if map.contains_key("enum") || map.contains_key("const") {
        let choices = string_choices(&resolved)?;
        if has_branches || types.iter().any(|t| t != "string") {
            return None;
        }
        let safe = choices.iter().all(|choice| {
            let sample = format!("{PARAM_OPEN_PREFIX}k{PARAM_OPEN_SUFFIX}{choice}{PARAM_CLOSE}");
            !TOOL_CLOSES.iter().any(|c| sample.contains(c))
                && parse_xml_parameters_with_json_keys(&sample, None)
                    == vec![("k".to_owned(), choice.clone())]
        });
        if !safe {
            return None;
        }
        return Some(st_one_of(choices.iter().map(|c| st_const(c)).collect()));
    }
    let any_text = beam_any_text();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                if strict_text_param_value(branch, root, seen, depth + 1) != Some(any_text.clone())
                {
                    return None;
                }
            }
        }
    }
    Some(any_text)
}

fn strict_param_value(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if schema == &Value::Bool(false) || depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    let types = schema_types(&resolved);
    if !types.is_empty() && !types.iter().any(|t| t == "string") {
        let Value::Object(mut obj) = resolved else {
            return None;
        };
        let mut json_schema = if obj.get("nullable") == Some(&Value::Bool(true)) {
            let mut wrap = Map::new();
            wrap.insert(
                "anyOf".to_owned(),
                Value::Array(vec![Value::Object(obj), json!({"type": "null"})]),
            );
            wrap
        } else {
            std::mem::take(&mut obj)
        };
        if let Value::Object(root_map) = root {
            for def_key in ["$defs", "definitions"] {
                if let Some(defs) = root_map.get(def_key) {
                    json_schema
                        .entry(def_key.to_owned())
                        .or_insert_with(|| defs.clone());
                }
            }
        }
        return Some(st_json_schema(Value::Object(json_schema)));
    }
    strict_text_param_value(&resolved, root, seen, depth)
}

fn strict_xml_arguments(parameters: &Value) -> Result<Option<Value>, String> {
    let Value::Object(map) = parameters else {
        return Ok(None);
    };
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !OBJECT_KEYS.contains(&k.as_str()))
    {
        return Ok(None);
    }
    let Some(props_val) = map.get("properties") else {
        return Ok(match map.get("additionalProperties") {
            Some(Value::Bool(false)) => Some(st_const("")),
            None | Some(Value::Bool(true)) => Some(beam_any_parameters()),
            Some(Value::Object(m)) if m.is_empty() => Some(beam_any_parameters()),
            _ => None,
        });
    };
    let Value::Object(properties) = props_val else {
        return Ok(None);
    };
    if matches!(map.get("additionalProperties"), Some(v) if v != &Value::Bool(false)) {
        return Ok(None);
    }
    let required: Vec<String> = match map.get("required") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut req = Vec::with_capacity(items.len());
            for item in items {
                let Some(name) = item.as_str() else {
                    return Ok(None);
                };
                req.push(name.to_owned());
            }
            req
        }
        _ => return Ok(None),
    };
    let mut keys: Vec<String> = properties.keys().cloned().collect();
    for req in &required {
        if !properties.contains_key(req) {
            keys.push(req.clone());
        }
    }
    if keys.is_empty() {
        return Ok(Some(st_const("")));
    }
    let mut more_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    let mut final_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    for key in &keys {
        if !valid_xml_param_key(key) {
            return Err(format!(
                "parameter name {key:?} cannot be encoded in tool calls"
            ));
        }
        let mut seen = HashSet::new();
        let val_format = match properties.get(key) {
            Some(prop_schema) => match strict_param_value(prop_schema, parameters, &mut seen, 0) {
                Some(fmt) => fmt,
                None => return Ok(None),
            },
            None => beam_any_text(),
        };
        let begin = format!("{key}{PARAM_OPEN_SUFFIX}");
        more_tags.push((
            key.clone(),
            st_tag(begin.clone(), val_format.clone(), beam_param_ends(false)),
        ));
        final_tags.push((
            key.clone(),
            st_tag(begin, val_format, beam_param_ends(true)),
        ));
    }
    let req_set: HashSet<&str> = required.iter().map(String::as_str).collect();
    let ordered = |order: &[String]| -> Value {
        let before: Vec<Value> = order
            .iter()
            .map(|k| {
                let tag = more_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone();
                if req_set.contains(k.as_str()) {
                    tag
                } else {
                    st_optional(tag)
                }
            })
            .collect();
        let finals: Vec<Value> = order
            .iter()
            .map(|k| {
                final_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone()
            })
            .collect();
        fn build_last(before: &[Value], finals: &[Value], start: usize, stop: usize) -> Value {
            if stop - start == 1 {
                return finals[start].clone();
            }
            let mid = (start + stop) / 2;
            let mut right = before[start..mid].to_vec();
            right.push(build_last(before, finals, mid, stop));
            st_one_of(vec![
                build_last(before, finals, start, mid),
                st_sequence(right),
            ])
        }
        let first = order
            .iter()
            .enumerate()
            .filter(|(_, k)| req_set.contains(k.as_str()))
            .map(|(i, _)| i)
            .max()
            .unwrap_or(0);
        let mut elems = before[..first].to_vec();
        elems.push(build_last(&before, &finals, first, order.len()));
        st_sequence(elems)
    };
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();
    let mut orders = vec![ordered(&keys)];
    if sorted_keys != keys {
        orders.push(ordered(&sorted_keys));
    }
    Ok(Some(beam_wrap_arguments(
        st_one_of(orders),
        required.is_empty(),
    )))
}

#[cfg(feature = "openai")]
pub const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

#[cfg(feature = "openai")]
fn escape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(
            ch,
            '.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '\\' | '|' | '(' | ')'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

#[cfg(feature = "openai")]
fn beam_thinking_tag() -> Value {
    st_tag(
        THINK_OPEN.to_owned(),
        st_sequence(vec![
            json!({"type": "regex", "pattern": "[^<]"}),
            st_any_text(Vec::new()),
        ]),
        THINK_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
    )
}

#[cfg(feature = "openai")]
fn beam_answer_text() -> Vec<Value> {
    vec![
        st_any_text(CONTENT_CLOSES.iter().map(|s| (*s).to_owned()).collect()),
        st_optional(st_const_strings(CONTENT_CLOSES)),
    ]
}

#[cfg(feature = "openai")]
fn beam_reply_format() -> Value {
    let mut elems = vec![st_const(CONTENT_OPEN)];
    elems.extend(beam_answer_text());
    st_sequence(elems)
}

#[cfg(feature = "openai")]
fn beam_tool_calls_elements_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<Option<Vec<Value>>, ProcessorError> {
    let default_params = json!({"type": "object", "properties": {}});
    let mut arg_formats = Vec::with_capacity(tools.len());
    for &(_, parameters, strict) in tools {
        let params = parameters.unwrap_or(&default_params);
        let args = match strict_xml_arguments(params) {
            Ok(Some(fmt)) => fmt,
            Ok(None) if strict => return Ok(None),
            Ok(None) => beam_any_parameters(),
            Err(msg) if strict => return Err(ProcessorError::InvalidRequest(msg)),
            Err(_) => beam_any_parameters(),
        };
        arg_formats.push(args);
    }
    let mut call_formats = Vec::with_capacity(tools.len());
    for (&(name, _, _), args) in tools.iter().zip(arg_formats) {
        if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<') {
            return Err(ProcessorError::InvalidRequest(format!(
                "tool name {name:?} cannot be encoded in tool calls"
            )));
        }
        let pattern = format!(
            "{TOOL_OPEN_PREFIX}{}{}",
            escape_regex_literal(name),
            escape_regex_literal(TOOL_OPEN_SUFFIX),
        );
        let opener = json!({"type": "regex", "pattern": pattern});
        call_formats.push(st_sequence(vec![opener, args]));
    }
    let call = st_one_of(call_formats);
    let closers = st_const_strings(TOOL_CLOSES);
    let mut elements = vec![call.clone()];
    if parallel_tool_calls {
        elements.push(json!({
            "type": "star",
            "content": st_sequence(vec![closers.clone(), call]),
        }));
    }
    elements.push(st_optional(closers));
    Ok(Some(elements))
}

#[cfg(feature = "openai")]
pub(crate) fn beam_tool_choice_structural_tag_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let Some(mut elements) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
        return Ok(None);
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

#[cfg(feature = "openai")]
pub(crate) fn beam_turn_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let reply = beam_reply_format();
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            let requested = if tools.iter().any(|&(_, _, strict)| strict) {
                "strict tools"
            } else {
                "parallel_tool_calls=False"
            };
            return Err(ProcessorError::InvalidRequest(format!(
                "BeamDetector cannot enforce {requested} with automatic tool choice for this response template"
            )));
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(python_json(&tag, true))
}

#[cfg(feature = "openai")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BeamToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

#[cfg(feature = "openai")]
pub struct BeamGrammarInput<'a> {
    pub is_beam_reasoning: bool,
    pub is_beam_tools: bool,
    pub thinking: bool,
    pub prompt_prefix: &'a str,
    pub tools: &'a [(&'a str, Option<&'a Value>, bool)],
    pub tool_choice: &'a BeamToolChoice,
    pub parallel_tool_calls: bool,
    pub enable_turn_grammar: bool,
    pub existing_json_schema: Option<&'a str>,
    pub has_other_constraint: bool,
}

#[cfg(feature = "openai")]
#[derive(Debug, Default)]
pub struct BeamGrammarPlan {
    pub structural_tag: Option<String>,
    pub json_schema: Option<String>,
    pub clear_json_schema: bool,
    pub reasoning_in_grammar: bool,
    pub clear_require_reasoning: bool,
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub constrained: bool,
    pub json_call_array: bool,
    pub skip_tool_extraction: bool,
}

#[cfg(feature = "openai")]
pub(crate) fn beam_json_call_array_schema(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<String, ProcessorError> {
    let schemas: Vec<Value> = tools
        .iter()
        .map(|(name, params, _)| {
            let parameters = params
                .filter(|p| !p.is_null())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            json!({
                "properties": {
                    "name": {"type": "string", "enum": [name]},
                    "parameters": parameters,
                },
                "required": ["name", "parameters"],
            })
        })
        .collect();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        json!({"type": "object", "anyOf": schemas})
    };
    let mut schema = json!({
        "type": "array",
        "minItems": 1,
        "items": items,
    });
    if !parallel_tool_calls {
        schema["maxItems"] = json!(1);
    }
    for key in ["$defs", "definitions"] {
        let mut merged = Map::new();
        for (_, params, _) in tools {
            if let Some(defs) = params.and_then(|p| p.get(key)).and_then(Value::as_object) {
                for (def_name, def_val) in defs {
                    if let Some(existing) = merged.get(def_name) {
                        if existing != def_val {
                            return Err(ProcessorError::InvalidRequest(format!(
                                "Tool definition '{def_name}' has multiple schemas, which is not supported."
                            )));
                        }
                    } else {
                        merged.insert(def_name.clone(), def_val.clone());
                    }
                }
            }
        }
        if !merged.is_empty() {
            schema[key] = Value::Object(merged);
        }
    }
    Ok(python_json(&schema, true))
}

/// Plan Beam sampling constraints and parser state for both lowered and typed chat routes.
#[cfg(feature = "openai")]
pub fn plan_beam_grammar(input: &BeamGrammarInput<'_>) -> Result<BeamGrammarPlan, ProcessorError> {
    let mut plan = BeamGrammarPlan::default();
    let existing_json_schema = input.existing_json_schema.filter(|s| !s.is_empty());
    let no_output_constraint = existing_json_schema.is_none() && !input.has_other_constraint;
    let has_tools = !input.tools.is_empty() && *input.tool_choice != BeamToolChoice::None;
    let explicit_non_parallel = input.is_beam_tools && has_tools && !input.parallel_tool_calls;
    let explicit_strict_tools =
        input.is_beam_tools && has_tools && input.tools.iter().any(|(_, _, strict)| *strict);
    if (explicit_non_parallel || explicit_strict_tools) && input.has_other_constraint {
        return Err(ProcessorError::InvalidRequest(
            "tool_choice cannot be combined with regex, ebnf, or structural_tag".into(),
        ));
    }

    let starts_message = beam_starts_message(input.prompt_prefix);
    let is_forced_tool = input.is_beam_tools
        && matches!(
            input.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
    let json_answer = !is_forced_tool && existing_json_schema.is_some();

    if is_forced_tool {
        if !no_output_constraint {
            return Err(ProcessorError::InvalidRequest(
                "tool_choice cannot be combined with response_format".into(),
            ));
        }
        let (selected, xml_parallel): (Vec<_>, bool) = match input.tool_choice {
            BeamToolChoice::Named(name) => (
                input
                    .tools
                    .iter()
                    .copied()
                    .filter(|(tname, _, _)| *tname == name.as_str())
                    .collect(),
                false,
            ),
            _ => (input.tools.to_vec(), input.parallel_tool_calls),
        };
        if selected.is_empty() {
            return Err(ProcessorError::InvalidRequest("invalid tool_choice".into()));
        }
        let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
        if let Some(tag) =
            beam_tool_choice_structural_tag_opt(&selected, xml_parallel, include_thinking)?
        {
            plan.structural_tag = Some(tag);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        } else {
            plan.json_schema = Some(beam_json_call_array_schema(
                &selected,
                input.parallel_tool_calls,
            )?);
            plan.json_call_array = true;
            if input.is_beam_reasoning {
                plan.grammar_start = Some(if input.thinking {
                    BeamGrammarStart::AfterReasoning
                } else {
                    BeamGrammarStart::FromStart
                });
            }
        }
    } else if input.is_beam_reasoning
        && input.thinking
        && !input.has_other_constraint
        && let Some(schema) = existing_json_schema
    {
        let beam_tools: &[(&str, Option<&Value>, bool)] = if has_tools && input.is_beam_tools {
            input.tools
        } else {
            &[]
        };
        let mut from_start = starts_message;
        let mut tag = beam_json_answer_structural_tag(
            schema,
            beam_tools,
            input.parallel_tool_calls,
            from_start,
        )?;
        if tag.is_none() && from_start {
            from_start = false;
            tag = beam_json_answer_structural_tag(
                schema,
                beam_tools,
                input.parallel_tool_calls,
                false,
            )?;
        }
        if let Some(tag) = tag {
            plan.grammar_start = Some(BeamGrammarStart::AtAnswer);
            plan.clear_json_schema = true;
            plan.structural_tag = Some(tag);
            plan.reasoning_in_grammar = from_start;
        } else {
            plan.grammar_start = Some(BeamGrammarStart::AfterReasoning);
        }
    } else if input.is_beam_reasoning
        && !input.thinking
        && !input.has_other_constraint
        && existing_json_schema.is_some()
    {
        plan.grammar_start = Some(BeamGrammarStart::FromStart);
    } else if input.is_beam_tools
        && no_output_constraint
        && (explicit_non_parallel || explicit_strict_tools || input.enable_turn_grammar)
    {
        if let Some(rest_tag) = beam_answer_rest_structural_tag_for_prefix(input.prompt_prefix) {
            plan.structural_tag = Some(rest_tag);
            plan.tool_grammar = true;
            plan.clear_require_reasoning = true;
        } else {
            let beam_tools: &[(&str, Option<&Value>, bool)] =
                if has_tools { input.tools } else { &[] };
            let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
            plan.structural_tag = Some(beam_turn_structural_tag(
                beam_tools,
                input.parallel_tool_calls,
                include_thinking,
            )?);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        }
    }

    plan.constrained = plan.tool_grammar || plan.grammar_start == Some(BeamGrammarStart::AtAnswer);
    plan.skip_tool_extraction = input.is_beam_tools
        && json_answer
        && plan.grammar_start != Some(BeamGrammarStart::AtAnswer);
    Ok(plan)
}

#[cfg(feature = "openai")]
pub(crate) fn beam_json_answer_structural_tag(
    schema_json: &str,
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let schema: Value = serde_json::from_str(schema_json)
        .map_err(|error| ProcessorError::InvalidRequest(format!("invalid json_schema: {error}")))?;
    let reply = st_sequence(vec![st_const(CONTENT_OPEN), st_json_schema(schema)]);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            return Ok(None);
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

fn closes_match(value: Option<&Value>, allowed: &[&str], required: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    let strings: Vec<&str> = match value {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return false;
                };
                out.push(s);
            }
            out
        }
        _ => return false,
    };
    !strings.is_empty()
        && strings.iter().all(|s| allowed.contains(s))
        && required.is_none_or(|req| strings.contains(&req))
}

/// Verify that any checkpoint-defined `response_template` in `tokenizer_config.json`
/// uses Beam's Harmony delimiters. Returns `Err` when the checkpoint declares custom
/// delimiters (e.g. `<think>` / `<answer>`) that the Rust Beam parser does not support.
pub fn validate_beam_response_template(
    tokenizer_path: &str,
    revision: Option<&str>,
) -> Result<(), String> {
    let Some(path) =
        crate::model_files::resolve_model_file(tokenizer_path, revision, "tokenizer_config.json")
    else {
        return Ok(());
    };
    let Ok(bytes) = std::fs::read(&path) else {
        return Ok(());
    };
    let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(());
    };
    let Some(template) = config.get("response_template").and_then(Value::as_object) else {
        return Ok(());
    };
    if let Some(anchor) = template.get("start_anchor_pattern").and_then(Value::as_str)
        && anchor != r"<\|start\|>assistant"
    {
        return Err(
            "checkpoint response_template uses custom delimiters not supported by the Rust Beam parser"
                .into(),
        );
    }
    let Some(fields) = template.get("fields").and_then(Value::as_object) else {
        return Err(
            "checkpoint response_template is missing fields required by the Rust Beam parser"
                .into(),
        );
    };
    let thinking_ok = fields
        .get("thinking")
        .and_then(Value::as_object)
        .is_some_and(|t| {
            t.get("open").and_then(Value::as_str) == Some(THINK_OPEN)
                && closes_match(t.get("close"), THINK_CLOSES, Some(THINK_END))
        });
    let content_ok = fields
        .get("content")
        .and_then(Value::as_object)
        .is_some_and(|c| {
            c.get("open").and_then(Value::as_str) == Some(CONTENT_OPEN)
                && closes_match(c.get("close"), CONTENT_CLOSES, None)
        });
    let tool_calls_ok = fields
        .get("tool_calls")
        .map(|tc| {
            const BEAM_TAG_PATTERN: &str = concat!(
                r#"<rfl:parameter name="(?P<key>[^"]+)">\n"#,
                r#"(?P<value>.*?)\n"#,
                r#"(?:</rfl:parameter>|(?=<rfl:parameter name="))"#,
            );
            tc.as_object().is_some_and(|tc| {
                let open_ok = tc
                    .get("open_pattern")
                    .and_then(Value::as_str)
                    .is_some_and(|p| {
                        p.contains(TOOL_OPEN_PREFIX)
                            && p.contains(r"<\|channel\|>analysis <\|constrain\|>xml<\|message\|>")
                    });
                let close_ok = closes_match(tc.get("close"), TOOL_CLOSES, None);
                let content_ok = tc.get("content").and_then(Value::as_str) == Some("xml-inline");
                let args_ok = tc
                    .get("content_args")
                    .and_then(Value::as_object)
                    .is_some_and(|a| {
                        let tag_ok =
                            a.get("tag_pattern").and_then(Value::as_str) == Some(BEAM_TAG_PATTERN);
                        let vp_ok = a.get("value_parser").is_none_or(|vp| {
                            vp.as_object().is_some_and(|vp| {
                                vp.get("name").and_then(Value::as_str) == Some("text")
                                    && vp
                                        .get("args")
                                        .and_then(|va| va.get("strip"))
                                        .and_then(Value::as_bool)
                                        != Some(true)
                            })
                        });
                        tag_ok && vp_ok
                    });
                let transform_ok = tc.get("transform").is_none_or(|t| {
                    t.get("type").and_then(Value::as_str) == Some("function")
                        && t.pointer("/function/name").and_then(Value::as_str) == Some("{name}")
                        && t.pointer("/function/arguments").and_then(Value::as_str)
                            == Some("{content}")
                });
                open_ok && close_ok && content_ok && args_ok && transform_ok
            })
        })
        .unwrap_or(true);
    if !thinking_ok || !content_ok || !tool_calls_ok {
        return Err(
            "checkpoint response_template uses custom delimiters not supported by the Rust Beam parser"
                .into(),
        );
    }
    Ok(())
}
