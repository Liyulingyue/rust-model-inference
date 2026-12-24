//! File/stdin transport for world/action inference.

use super::CliOptions;
use crate::models::motubrain2::{Engine, Request};
use std::io::{self, BufReader, Read, Write};

pub(crate) const MAX_REQUEST_BYTES: usize = 384 * 1024 * 1024;

pub fn validate_flags(options: &CliOptions, serving: bool) -> Result<(), String> {
    if serving && options.world_action_request.is_some() {
        return Err(
            "--world-action-request is for the CLI. Send HTTP inputs to POST /v1/world/actions"
                .into(),
        );
    }
    if options.invalid_threads || options.threads > 256 {
        return Err("World-action --threads requires an integer from 0 to 256".into());
    }
    for flag in &options.supplied_flags {
        match flag.as_str() {
            "--model" | "--threads" | "--compute" | "--gpu" | "--world-action-components" => {}
            "--serve" if serving => {}
            "--world-action-request" if !serving => {}
            _ => return Err(format!("World-action prediction does not support {flag}")),
        }
    }
    if options.model.as_os_str().is_empty() {
        return Err("World-action prediction requires --model".into());
    }
    if !serving && options.world_action_request.is_none() {
        return Err("World-action prediction requires --world-action-request <file.json|->".into());
    }
    options.validate_compute_mode()?;
    if options.world_action_components.is_some() {
        Engine::validate_observation_compute(options.compute_policy())?;
    }
    Ok(())
}

pub fn run_cli(options: &CliOptions, threads: usize) -> Result<(), String> {
    validate_flags(options, false)?;
    let path = options
        .world_action_request
        .as_ref()
        .ok_or("Missing world-action request")?;
    let reader: Box<dyn Read> = if path == std::path::Path::new("-") {
        Box::new(io::stdin().lock())
    } else {
        Box::new(std::fs::File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?)
    };
    // Read one extra byte so an otherwise valid object followed by excess
    // data cannot be silently truncated at the transport size limit.
    let mut limited = BufReader::new(reader).take(MAX_REQUEST_BYTES as u64 + 1);
    let request: Request = serde_json::from_reader(&mut limited)
        .map_err(|e| format!("Invalid world-action request: {e}"))?;
    if limited.limit() == 0 {
        return Err("World-action request exceeds 384 MiB".into());
    }
    let policy = options.compute_policy();
    Engine::validate_compute(policy)?;
    let _scope = policy.configure_cli()?;
    let prediction = Engine::open(&options.model, threads)?
        .with_observation_components(options.world_action_components.as_deref(), policy)?
        .predict(request, policy)
        .map_err(|e| e.to_string())?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &prediction).map_err(|e| e.to_string())?;
    writeln!(&mut stdout).map_err(|e| e.to_string())
}
