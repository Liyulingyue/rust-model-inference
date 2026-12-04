//! CLI orchestration for raster-to-SVG generation.
use super::{CliOptions, KvFormat};
use crate::models::unlimited_svg::{self, Model};

pub(crate) fn validate_options(options: &CliOptions) -> Result<(), String> {
    if options.kv_format_explicit && options.kv_format != KvFormat::F32 {
        return Err("Unlimited-SVG requires F32 KV (--kv-cache f32)".into());
    }
    for flag in &options.supplied_flags {
        match flag.as_str() {
            "--model" | "--compute" | "--gpu" | "--threads" | "--kv-cache" | "--max-context" => {}
            "--serve" if options.serve => {}
            "--image" | "--out" | "--overwrite" | "--max-tokens" | "--n-gen" | "--temp"
            | "--temperature"
                if !options.serve => {}
            _ => {
                return Err(format!(
                    "Unlimited-SVG image vectorization does not support {flag}"
                ))
            }
        }
    }
    if let Some(flag) = &options.invalid_budget_flag {
        return Err(format!("{flag} requires a positive integer"));
    }
    if options
        .temperature
        .is_some_and(|temperature| temperature != 0.0)
    {
        return Err("Unlimited-SVG requires greedy decoding (--temp 0)".into());
    }
    options.validate_compute_flags()?;
    options.compute_policy().check_build()
}

pub(crate) fn load(options: &CliOptions) -> Result<Model, String> {
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    Model::load(
        &options.model,
        super::resolve_thread_count(options.threads, available),
        options.max_context.unwrap_or(unlimited_svg::MAX_CONTEXT),
        options.compute_policy(),
    )
}

pub fn run_cli(options: &CliOptions) -> Result<(), String> {
    validate_options(options)?;
    let image = options
        .image
        .as_ref()
        .ok_or("Unlimited-SVG requires --image <raster image>")?;
    if options.overwrite && options.out.is_none() {
        return Err("Unlimited-SVG --overwrite requires --out".into());
    }
    if let Some(path) = options
        .out
        .as_ref()
        .filter(|path| path.exists() && !options.overwrite)
    {
        return Err(format!(
            "Output already exists: {} (use --overwrite)",
            path.display()
        ));
    }
    let _compute_scope = options.compute_policy().configure_cli()?;
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    super::init_rayon_global_pool(super::resolve_thread_count(options.threads, available));
    let model = load(options)?;
    let limit = model.token_budget(options.max_tokens)?;
    let bytes = std::fs::read(image).map_err(|e| format!("Read {}: {e}", image.display()))?;
    let pixels = unlimited_svg::prepare_image(&bytes)?;
    let text = model.generate(&pixels, limit)?;
    #[cfg(feature = "vulkan")]
    crate::vulkan::dump_submit_trace();
    let svg = unlimited_svg::extract_svg(&text)?;
    if let Some(path) = &options.out {
        super::write_output_atomically(path, svg.as_bytes(), options.overwrite)?;
    } else {
        println!("{svg}");
    }
    Ok(())
}
