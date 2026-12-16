//! Tool types shared by model templates and their callers.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub(crate) fn validate_tools(
    tools: &[Tool],
    choice: &ToolChoice,
    validate_name: impl Fn(&str) -> Result<(), String>,
) -> Result<(), String> {
    let mut names = HashSet::new();
    for tool in tools {
        validate_name(&tool.name)?;
        if !names.insert(tool.name.as_str()) {
            return Err(format!("Duplicate tool definition: {}", tool.name));
        }
        if let Some(properties) = tool.parameters.get("properties").and_then(Value::as_object) {
            for name in properties.keys() {
                validate_name(name)?;
            }
        }
    }
    match choice {
        ToolChoice::Required if tools.is_empty() => {
            Err("Required tool choice needs a tool definition".into())
        }
        ToolChoice::Named(name) if !names.contains(name.as_str()) => {
            Err(format!("Unknown named tool: {name}"))
        }
        _ => Ok(()),
    }
}
