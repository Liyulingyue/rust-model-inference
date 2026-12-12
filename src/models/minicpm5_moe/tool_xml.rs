//! The MiniCPM5 template's function-call syntax. Values are raw strings
//! (optionally CDATA) or JSON, depending on the declared parameter type.

use crate::core::tokenizer::{BPETokenizer, StreamingDecoder, Tokenizer};
use crate::prompt::jinja::{encode_rendered_tokens, special_token_literals, JinjaChatTemplate};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ops::Range;

pub(crate) const OPEN: &str = "<function name=\"";
const CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<param name=\"";
const PARAM_CLOSE: &str = "</param>";
const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";
const ATTRIBUTE_END: &str = "\">";

pub(super) struct OutputDecoder<'a> {
    stream: StreamingDecoder<'a>,
    xml_controls: [Option<u32>; 4],
}

impl<'a> OutputDecoder<'a> {
    pub(super) fn new(tokenizer: &'a BPETokenizer) -> Self {
        // llama.cpp's MiniCPM5 grammar marks these pieces as preserved.
        // The official GGUF labels them CONTROL, so ordinary decoding drops them.
        let xml_controls =
            ["<function", CLOSE, "<param", PARAM_CLOSE].map(|literal| tokenizer.token_id(literal));
        Self {
            stream: tokenizer.streaming_decoder(false),
            xml_controls,
        }
    }

    pub(super) fn push(&mut self, id: u32) -> String {
        self.stream
            .push_with_special(id, self.xml_controls.contains(&Some(id)))
    }

    pub(super) fn finish(self) -> String {
        self.stream.finish()
    }
}

pub(crate) fn render_prompt(
    tokenizer: &dyn Tokenizer,
    template: &JinjaChatTemplate,
    messages: &[Value],
    tools: &[Value],
    thinking: bool,
) -> Result<Vec<u32>, String> {
    let special = special_token_literals(tokenizer);
    let text = template.render_context(&json!({
        "messages": messages,
        "tools": tools,
        "add_generation_prompt": true,
        "enable_thinking": thinking,
        "preserve_thinking": thinking,
        "bos_token": special.bos,
        "eos_token": special.eos,
    }))?;
    Ok(encode_rendered_tokens(tokenizer, &text))
}

pub(crate) fn validate_name(name: &str) -> Result<(), String> {
    // The published template inserts names verbatim into quoted attributes.
    if name.is_empty()
        || name
            .chars()
            .any(|c| c.is_control() || matches!(c, '"' | '<' | '>' | '&'))
    {
        return Err("MiniCPM5 tool and parameter names must fit a quoted XML attribute".into());
    }
    Ok(())
}

pub(crate) fn validate_attribute_names(name: &str, schema: &Value) -> Result<(), String> {
    validate_name(name)?;
    if let Some(fields) = schema.get("properties").and_then(Value::as_object) {
        for name in fields.keys() {
            validate_name(name)?;
        }
    }
    Ok(())
}

pub(crate) fn history_arguments(
    arguments: &Value,
    schema: &Value,
) -> Result<serde_json::Map<String, Value>, String> {
    let arguments = arguments
        .as_object()
        .ok_or("Tool call arguments must be a JSON object")?;
    arguments
        .iter()
        .map(|(name, value)| {
            validate_name(name)?;
            let field =
                property(schema, name).ok_or_else(|| format!("Unknown tool parameter: {name}"))?;
            let text = history_argument_text(name, value, field)?;
            Ok((name.clone(), Value::String(text)))
        })
        .collect()
}

fn property<'a>(schema: &'a Value, key: &str) -> Option<&'a Value> {
    schema.get("properties")?.get(key)
}

fn raw_string_argument(schema: &Value) -> bool {
    if schema.get("nullable").and_then(Value::as_bool) == Some(true) {
        return false;
    }
    match schema.get("type") {
        None => schema.get("anyOf").is_none() && schema.get("oneOf").is_none(),
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => {
            !kinds.is_empty() && kinds.iter().all(|kind| kind.as_str() == Some("string"))
        }
        _ => false,
    }
}

fn value_matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn schema_accepts_value(value: &Value, schema: &Value) -> bool {
    if schema.get("nullable").and_then(Value::as_bool) == Some(true) && value.is_null() {
        return true;
    }
    if let Some(options) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(Value::as_array)
    {
        return options
            .iter()
            .any(|option| schema_accepts_value(value, option));
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.contains(value) {
            return false;
        }
    }
    match schema.get("type") {
        None => true,
        Some(Value::String(kind)) => value_matches_type(value, kind),
        Some(Value::Array(kinds)) => kinds
            .iter()
            .filter_map(Value::as_str)
            .any(|kind| value_matches_type(value, kind)),
        _ => false,
    }
}

fn history_argument_text(name: &str, value: &Value, schema: &Value) -> Result<String, String> {
    if !schema_accepts_value(value, schema) {
        return Err(format!(
            "Tool call parameter {name} does not match its declared type"
        ));
    }
    let text = if raw_string_argument(schema) {
        value
            .as_str()
            .ok_or_else(|| format!("Tool call parameter {name} does not match its declared type"))?
            .to_owned()
    } else if value.is_string() {
        // In a string/non-string union, quoting is what distinguishes the JSON
        // string "null" from the JSON literal null.
        serde_json::to_string(value).map_err(|error| error.to_string())?
    } else {
        value.to_string()
    };
    if text.contains(CDATA_CLOSE) {
        return Err(format!(
            "MiniCPM5 XML history argument {name} cannot contain the CDATA terminator ]]>; split or escape it before retrying"
        ));
    }
    Ok(text)
}

fn parse_argument_value(raw: &str, schema: &Value) -> Result<Value, String> {
    if raw_string_argument(schema) {
        return Ok(Value::String(raw.to_owned()));
    }
    if let Ok(value) = serde_json::from_str::<Value>(raw) {
        if schema_accepts_value(&value, schema) {
            return Ok(value);
        }
    }
    let value = Value::String(raw.to_owned());
    if schema_accepts_value(&value, schema) {
        Ok(value)
    } else {
        Err("Tool parameter value does not match its declared type".into())
    }
}

pub(crate) struct ParsedCall {
    pub(crate) name: String,
    pub(crate) arguments: Value,
    pub(crate) consumed: usize,
}

/// Scan the buffered body of a call after [`OPEN`]. The cursor advances
/// across chunks, with at most a delimiter-sized lookahead when one is split.
#[derive(Default)]
pub(crate) struct Scanner {
    phase: Phase,
    cursor: usize,
    start: usize,
    name: Range<usize>,
    parameter: Range<usize>,
    args: Vec<(Range<usize>, Range<usize>)>,
    json_value: bool,
    quoted: bool,
    escaped: bool,
}

#[derive(Clone, Copy, Default)]
enum Phase {
    #[default]
    Name,
    Parameters,
    ParameterName,
    ValueStart,
    Value,
    Cdata,
    CdataEnd,
}

struct Call<'a> {
    name: &'a str,
    args: Vec<(&'a str, &'a str)>,
    /// Length of the buffered body including the closing tag.
    consumed: usize,
}

impl Scanner {
    pub(crate) fn read_call(
        &mut self,
        body: &str,
        tools: &HashMap<String, Value>,
        max_bytes: usize,
    ) -> Result<Option<ParsedCall>, String> {
        let call = self.read(body, |tool, key| {
            tools
                .get(tool)
                .and_then(|schema| property(schema, key))
                .is_some_and(|field| !raw_string_argument(field))
        })?;
        let call_bytes = call.as_ref().map_or(body.len(), |call| call.consumed);
        if call_bytes > max_bytes {
            return Err("Tool call exceeds the 1 MiB parse limit".into());
        }
        let Some(call) = call else {
            return Ok(None);
        };
        let schema = tools
            .get(call.name)
            .ok_or_else(|| format!("Unknown tool function: {}", call.name))?;
        let mut arguments = serde_json::Map::new();
        for (key, raw) in call.args {
            if arguments.contains_key(key) {
                return Err(format!("Duplicate tool parameter: {key}"));
            }
            let field =
                property(schema, key).ok_or_else(|| format!("Unknown tool parameter: {key}"))?;
            let value = parse_argument_value(raw, field)
                .map_err(|error| format!("Tool parameter {key}: {error}"))?;
            arguments.insert(key.to_owned(), value);
        }
        *self = Self::default();
        Ok(Some(ParsedCall {
            name: call.name.to_owned(),
            arguments: Value::Object(arguments),
            consumed: call.consumed,
        }))
    }

    fn read<'a>(
        &mut self,
        body: &'a str,
        json_value: impl Fn(&str, &str) -> bool,
    ) -> Result<Option<Call<'a>>, String> {
        let bytes = body.as_bytes();
        while self.cursor < bytes.len() {
            let suffix = &bytes[self.cursor..];
            match self.phase {
                Phase::Name | Phase::ParameterName => {
                    if suffix[0] != b'"' {
                        self.cursor += 1;
                        continue;
                    }
                    if !suffix.starts_with(ATTRIBUTE_END.as_bytes()) {
                        if ATTRIBUTE_END.as_bytes().starts_with(suffix) {
                            break;
                        }
                        return Err("Malformed MiniCPM5 XML name attribute".into());
                    }
                    let name = self.start..self.cursor;
                    validate_name(&body[name.clone()])?;
                    self.cursor += ATTRIBUTE_END.len();
                    self.start = self.cursor;
                    match self.phase {
                        Phase::Name => {
                            self.name = name;
                            self.phase = Phase::Parameters;
                        }
                        _ => {
                            self.json_value =
                                json_value(&body[self.name.clone()], &body[name.clone()]);
                            self.parameter = name;
                            self.phase = Phase::ValueStart;
                        }
                    }
                }
                Phase::Parameters => {
                    if suffix[0].is_ascii_whitespace() {
                        self.cursor += 1;
                    } else if suffix.starts_with(CLOSE.as_bytes()) {
                        let args = self
                            .args
                            .drain(..)
                            .map(|(name, value)| (&body[name], &body[value]))
                            .collect();
                        return Ok(Some(Call {
                            name: &body[self.name.clone()],
                            args,
                            consumed: self.cursor + CLOSE.len(),
                        }));
                    } else if suffix.starts_with(PARAM_OPEN.as_bytes()) {
                        self.phase = Phase::ParameterName;
                        self.cursor += PARAM_OPEN.len();
                        self.start = self.cursor;
                    } else if CLOSE.as_bytes().starts_with(suffix)
                        || PARAM_OPEN.as_bytes().starts_with(suffix)
                    {
                        break;
                    } else {
                        return Err(
                            "Expected a MiniCPM5 XML parameter or closing function tag".into()
                        );
                    }
                }
                Phase::ValueStart => {
                    if suffix.starts_with(CDATA_OPEN.as_bytes()) {
                        self.cursor += CDATA_OPEN.len();
                        self.start = self.cursor;
                        self.phase = Phase::Cdata;
                    } else if CDATA_OPEN.as_bytes().starts_with(suffix) {
                        break;
                    } else {
                        self.phase = Phase::Value;
                    }
                }
                Phase::Value => {
                    if self.quoted {
                        if self.escaped {
                            self.escaped = false;
                        } else if suffix[0] == b'\\' {
                            self.escaped = true;
                        } else if suffix[0] == b'"' {
                            self.quoted = false;
                        }
                    } else if self.json_value && suffix[0] == b'"' {
                        self.quoted = true;
                    } else if suffix.starts_with(PARAM_CLOSE.as_bytes()) {
                        self.push_argument();
                        self.cursor += PARAM_CLOSE.len();
                        self.phase = Phase::Parameters;
                        continue;
                    } else if PARAM_CLOSE.as_bytes().starts_with(suffix) {
                        break;
                    }
                    self.cursor += 1;
                }
                Phase::Cdata => {
                    if suffix.starts_with(CDATA_CLOSE.as_bytes()) {
                        self.push_argument();
                        self.cursor += CDATA_CLOSE.len();
                        self.phase = Phase::CdataEnd;
                    } else if CDATA_CLOSE.as_bytes().starts_with(suffix) {
                        break;
                    } else {
                        self.cursor += 1;
                    }
                }
                Phase::CdataEnd => {
                    if suffix.starts_with(PARAM_CLOSE.as_bytes()) {
                        self.cursor += PARAM_CLOSE.len();
                        self.phase = Phase::Parameters;
                    } else if PARAM_CLOSE.as_bytes().starts_with(suffix) {
                        break;
                    } else {
                        return Err(
                            "MiniCPM5 CDATA values cannot contain ]]>; split or escape the terminator"
                                .into(),
                        );
                    }
                }
            }
        }
        Ok(None)
    }

    fn push_argument(&mut self) {
        self.args
            .push((self.parameter.clone(), self.start..self.cursor));
    }
}

#[cfg(test)]
mod tests {
    use crate::core::tensor::{MetaValue, MetaValueType};
    use crate::core::tokenizer::{BPETokenizer, Tokenizer};
    use serde_json::json;
    use std::collections::HashMap;

    #[test]
    fn xml_controls_survive_streaming_without_rendering_unrelated_controls() {
        // Official GGUFs classify each XML piece as CONTROL. The tokenizer
        // would normally drop them along with <s> and <|im_end|>.
        let pieces = [
            "<s>",
            "<function",
            "</function>",
            "<param",
            "</param>",
            "Ġname",
            "=\"",
            "x",
            "\">",
            "ç",
            "Į",
            "«",
            "<|im_end|>",
        ];
        let metadata = std::collections::HashMap::from([
            ("tokenizer.ggml.model", MetaValue::String("gpt2".into())),
            ("tokenizer.ggml.pre", MetaValue::String("minicpm5".into())),
            (
                "tokenizer.ggml.tokens",
                MetaValue::Array(
                    MetaValueType::String,
                    pieces.map(|piece| MetaValue::String(piece.into())).to_vec(),
                ),
            ),
            (
                "tokenizer.ggml.token_type",
                MetaValue::Array(
                    MetaValueType::Uint32,
                    [3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 3]
                        .map(MetaValue::Uint32)
                        .to_vec(),
                ),
            ),
            (
                "tokenizer.ggml.merges",
                MetaValue::Array(MetaValueType::String, vec![]),
            ),
        ]);
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned()).unwrap();
        let mut stream = super::OutputDecoder::new(&tokenizer);
        let mut decoded = String::new();
        for i in [0, 1, 5, 6, 7, 8, 3, 5, 6, 7, 8, 9, 10, 11, 4, 2, 12] {
            decoded.push_str(&stream.push(i));
        }
        decoded.push_str(&stream.finish());
        assert_eq!(
            decoded,
            r#"<function name="x"><param name="x">猫</param></function>"#
        );
        assert_eq!(Tokenizer::token_piece_bytes(&tokenizer, 1, false), b"");
    }

    #[test]
    fn union_json_literals_keep_their_types_and_plain_strings_keep_whitespace() {
        let schema = json!({
            "type": "object",
            "properties": {
                "nullable": {"type": ["string", "null"]},
                "nullable_string": {"type": ["string", "null"]},
                "number": {"type": ["number", "string"]},
                "number_string": {"type": ["number", "string"]},
                "null_or_number": {"type": ["null", "number"]},
                "null_or_number_value": {"type": ["null", "number"]},
                "fallback": {"type": ["number", "string"]},
                "plain": {"type": "string"}
            }
        });
        let tools = HashMap::from([("lookup".to_owned(), schema)]);
        let body = concat!(
            r#"lookup">"#,
            r#"<param name="nullable">null</param>"#,
            r#"<param name="number">2</param>"#,
            r#"<param name="null_or_number">null</param>"#,
            r#"<param name="null_or_number_value">2</param>"#,
            r#"<param name="fallback"> not-json"#,
            " \n</param>",
            r#"<param name="plain">  null
</param></function>"#
        );

        let call = super::Scanner::default()
            .read_call(body, &tools, 4096)
            .unwrap()
            .unwrap();

        assert_eq!(
            call.arguments,
            json!({
                "nullable": null,
                "number": 2,
                "null_or_number": null,
                "null_or_number_value": 2,
                "fallback": " not-json \n",
                "plain": "  null\n"
            })
        );
    }

    #[test]
    fn history_arguments_quote_strings_in_non_string_unions_and_round_trip() {
        let schema = json!({
            "type": "object",
            "properties": {
                "nullable": {"type": ["string", "null"]},
                "nullable_string": {"type": ["string", "null"]},
                "number": {"type": ["number", "string"]},
                "number_string": {"type": ["number", "string"]},
                "null_or_number": {"type": ["null", "number"]},
                "null_or_number_null": {"type": ["null", "number"]},
                "fallback": {"type": ["number", "string"]},
                "plain": {"type": "string"}
            }
        });
        let original = json!({
            "nullable": null,
            "nullable_string": "null",
            "number": 2,
            "number_string": "2",
            "null_or_number": 7.5,
            "null_or_number_null": null,
            "fallback": "not-json",
            "plain": " null \n"
        });
        let history = super::history_arguments(&original, &schema).unwrap();

        assert_eq!(history["nullable"], "null");
        assert_eq!(history["nullable_string"], r#""null""#);
        assert_eq!(history["number"], "2");
        assert_eq!(history["number_string"], r#""2""#);
        assert_eq!(history["null_or_number"], "7.5");
        assert_eq!(history["null_or_number_null"], "null");
        assert_eq!(history["fallback"], r#""not-json""#);
        assert_eq!(history["plain"], " null \n");

        for (name, expected) in [
            ("nullable", original["nullable"].clone()),
            ("nullable_string", original["nullable_string"].clone()),
            ("number", original["number"].clone()),
            ("number_string", original["number_string"].clone()),
            ("null_or_number", original["null_or_number"].clone()),
            (
                "null_or_number_null",
                original["null_or_number_null"].clone(),
            ),
            ("fallback", original["fallback"].clone()),
            ("plain", original["plain"].clone()),
        ] {
            let field = &schema["properties"][name];
            let raw = history[name].as_str().unwrap();
            assert_eq!(
                super::parse_argument_value(raw, field).unwrap(),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn cdata_terminator_in_mixed_special_text_is_rejected_clearly() {
        let value = "left<&>\n]]>right";
        let schema = json!({
            "type": "object",
            "properties": {"text": {"type": "string"}}
        });
        let error = super::history_arguments(&json!({"text": value}), &schema).unwrap_err();
        assert!(error.contains("CDATA terminator"), "{error}");

        let tools = HashMap::from([(
            "lookup".to_owned(),
            json!({
                "type": "object",
                "properties": {"text": {"type": "string"}}
            }),
        )]);
        let body = concat!(
            r#"lookup"><param name="text">"#,
            "<![CDATA[left<&>\n]]>right]]></param></function>"
        );
        let error = super::Scanner::default()
            .read_call(body, &tools, 4096)
            .err()
            .unwrap();
        assert!(error.contains("CDATA"), "{error}");
        assert!(error.contains("]]>"), "{error}");
    }
}
