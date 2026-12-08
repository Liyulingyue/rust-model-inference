//! Cross-implementation parity for the inference trace.
//!
//! The trace is a *diagnostic* instrument: its job is to name the first
//! tensor where two implementations disagree, so the criterion is not "the
//! traces match" but "the comparison can point at the first divergence".
//! `docs/develop/GGML_PARITY_BOUNDARY.md` puts bit-exact comparison in the
//! diagnostic column and behavioural comparison in the acceptance one; this
//! file is the diagnostic, and the acceptance for Qwen3 is the token-level
//! comparison in `tools/oracle/qwen3/compare_pytorch.py`.
//!
//! Both traces are ours, which is what makes the comparison possible at all:
//!
//! * the engine writes `RMI_PARITY_TRACE` (JSONL plus one F32 file per
//!   checkpoint), and
//! * the oracle is a scalar build of the pinned llama.cpp with
//!   `tools/oracle/shared/llama-scalar-trace.patch`.
//!
//! Both sides name their checkpoints the same way -- a stem plus the layer
//! index -- so the vocabulary needs no translation except for the tensors
//! whose stems differ (this repository calls the down projection's output
//! `ffn_out`, llama.cpp calls it `ffn_down`).
//!
//! What the comparison uses as anchors:
//!
//! | this repository | llama.cpp | tensor |
//! |---|---|---|
//! | `attn_norm-{layer}` | `attn_norm` | the RMS-normed hidden state the attention reads |
//! | `attn_proj-{layer}` | `attn_proj` | the attention output projection, before the residual add |
//! | `ffn_out-{layer}` | `ffn_down` | the down projection's output, before the residual add |
//!
//! Three anchors per layer are enough to localise a divergence: if `attn_norm`
//! differs in layer 3, the divergence is in layer 2 or earlier; if `attn_norm`
//! matches and `attn_proj` does not, it is in that layer's attention; if
//! `attn_proj` matches and `ffn_out` does not, it is in that layer's FFN; if
//! all three match in every layer, the difference is in the residual adds, the
//! final norm or the output projection.
//!
//! The engine's internal tensors (`Qcur`, `kqv_out`, ...) are deliberately
//! not anchors: they are interleaved per head while llama.cpp's `q_proj` is a
//! flat `[n_embd]`, so the two are not the same layout and cannot be compared
//! value by value. `attn_proj` is the exception the attention half needs: its
//! output is `[n_embd]` on both sides.
//!
//! What the test asserts, and why it is not "the traces match":
//!
//! * the comparison is bit-exact, because that is how the *first* divergence
//!   is found, and it stops there: everything after the first divergence is
//!   downstream of it, so comparing further only measures how far a
//!   difference propagates;
//! * the assertion is that the first divergence is at rounding level
//!   (`FIRST_DIVERGENCE_RELATIVE_L2`). A different accumulation order in a
//!   quantized matmul is a last-bit difference and nothing more --
//!   `docs/develop/GGML_PARITY_BOUNDARY.md` puts bit-exactness in the
//!   diagnostic column and an error bound in the acceptance one, so a
//!   last-bit difference must not fail a test. A *gross* first divergence --
//!   a wrong norm, a wrong RoPE, a wrong layout -- does fail it, and the
//!   message names the tensor, the layer, the row and the element.
//!
//! The engine against itself is the exception: both runs are the same code,
//! so there the comparison stays strictly bit-exact.
//!
//! The tests need a model and an oracle, so they are `#[ignore]`d:
//!
//! ```sh
//! RMI_Q4_0_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
//! RMI_LLAMA_ORACLE=/path/to/llama-eval-callback \
//! cargo test --locked --features parity-trace --test inference_parity -- \
//!     --ignored --test-threads=1 --nocapture
//! ```
//!
//! `RMI_QWEN3_TRACE_LAYERS=0,1,2` widens the engine's side to more layers,
//! which is what a bisection needs, and `RMI_PARITY_KEEP_TRACES=1` keeps the
//! trace files of a passing run for inspection.

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static PARITY_LOCK: Mutex<()> = Mutex::new(());

/// The checkpoints both sides dump, with the name each side uses.
///
/// Only tensors whose layout is identical on both sides are listed. The
/// engine's `Qcur` family is interleaved per head and llama.cpp's `q_proj`
/// is a flat `[n_embd]`, so those cannot be compared value by value.
const COMMON_CHECKPOINTS: &[(&str, &str)] = &[
    ("attn_norm", "attn_norm"),
    ("attn_proj", "attn_proj"),
    ("ffn_out", "ffn_down"),
];

/// How far the first divergence may be before it stops being rounding.
///
/// This is a coarse regression alarm, not an error budget: it is here to catch
/// a divergence that is a *bug* -- a wrong norm, a wrong RoPE, a transposed
/// layout -- and those land at 1e-2 relative or above. Two things sit well
/// below it and must not fail the test:
///
/// * a different accumulation order in a quantized matmul, which is a last-bit
///   difference (about 2e-7 relative on the scalar Q4_0 fixture);
/// * one activation-quantization boundary flip, where a last-bit difference in
///   the input moves a value across a quantization step and the whole row
///   shifts with it (3.6e-4 relative on one row of the same fixture).
///
/// `docs/develop/GGML_PARITY_BOUNDARY.md` puts bit-exactness in the diagnostic
/// column and an error bound plus behavioural equivalence in the acceptance
/// one; the behavioural gate for Qwen3 is the token-level comparison in
/// `tools/oracle/qwen3/compare_pytorch.py`.
const FIRST_DIVERGENCE_RELATIVE_L2: f64 = 1e-2;

/// The first place two traces disagree, with what a bisection needs to know.
struct Divergence {
    name: String,
    layer: Option<usize>,
    row: usize,
    element: usize,
    ours: u32,
    theirs: u32,
    /// How many of the compared values differ, and how many were compared.
    differing: usize,
    compared: usize,
    /// The largest per-row relative L2 distance over the compared rows.
    relative_l2: f64,
    /// The largest absolute difference over the compared values.
    max_absolute: f64,
}

impl std::fmt::Display for Divergence {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "checkpoint {} layer {:?} row {} element {}: this side 0x{:08x} ({}), \
             the other side 0x{:08x} ({}); {} of {} values differ, \
             largest per-row relative L2 {:.3e}, largest absolute difference {:.3e}",
            self.name,
            self.layer,
            self.row,
            self.element,
            self.ours,
            f32::from_bits(self.ours),
            self.theirs,
            f32::from_bits(self.theirs),
            self.differing,
            self.compared,
            self.relative_l2,
            self.max_absolute,
        )
    }
}

/// One side's trace: the checkpoint records grouped by name and layer, plus
/// the token id records.
struct Trace {
    /// (stem, layer) -> the records, in the order they were written, which is
    /// the token order for a per-token checkpoint.
    groups: BTreeMap<(String, Option<usize>), Vec<Value>>,
    token_ids: BTreeMap<String, Vec<u64>>,
}

impl Trace {
    fn load(path: &Path, ours: bool) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        let mut groups: BTreeMap<(String, Option<usize>), Vec<Value>> = BTreeMap::new();
        let mut token_ids = BTreeMap::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let record: Value = serde_json::from_str(line).map_err(|error| {
                format!("failed to parse a record in {}: {error}", path.display())
            })?;
            let Some(name) = record["name"].as_str() else {
                continue;
            };
            if let Some(ids) = record["token_ids"].as_array() {
                token_ids.insert(
                    name.to_string(),
                    ids.iter().filter_map(|value| value.as_u64()).collect(),
                );
                continue;
            }
            if record.get("binary_path").is_none() {
                continue;
            }
            let layer = record["layer"].as_u64().map(|value| value as usize);
            // The engine writes the layer into the name (`attn_norm-3`) and
            // the oracle writes it into a field. Normalise to one key.
            let stem = match (ours, layer) {
                (true, Some(layer)) => name
                    .strip_suffix(&format!("-{layer}"))
                    .unwrap_or(name)
                    .to_string(),
                _ => name.to_string(),
            };
            groups.entry((stem, layer)).or_default().push(record);
        }
        Ok(Self { groups, token_ids })
    }

    fn prompt_ids(&self) -> Option<&Vec<u64>> {
        self.token_ids.get("prompt_ids")
    }

    /// The layers this side traced for one checkpoint stem.
    fn layers_of(&self, stem: &str) -> BTreeSet<Option<usize>> {
        self.groups
            .keys()
            .filter(|(name, _)| name == stem)
            .map(|(_, layer)| *layer)
            .collect()
    }

    /// Compare the checkpoints both sides have, under the name each side uses
    /// for them, and return the first place they disagree.
    ///
    /// `pairs` maps a name in this repository to the name the other side uses
    /// for the same tensor. The walk stops at the first divergence: everything
    /// after it is downstream, so comparing further would only measure how far
    /// one difference propagates.
    fn compare_against(
        &self,
        other: &Self,
        pairs: &[(&str, &str)],
        rows: usize,
    ) -> Result<Option<Divergence>, String> {
        // The layers come first and the anchors within a layer second, so a
        // report names the layer the divergence is in: if a layer's
        // `attn_norm` matches and its `attn_proj` does not, the divergence is
        // in that layer's attention; if `attn_proj` matches and `ffn_out`
        // does not, it is in that layer's FFN.
        let mut layers: BTreeSet<Option<usize>> = BTreeSet::new();
        for (our_stem, _) in pairs {
            layers.extend(self.layers_of(our_stem));
        }
        for layer in layers {
            for (our_stem, their_stem) in pairs {
                let Some(ours) = self.groups.get(&(our_stem.to_string(), layer)) else {
                    continue;
                };
                let theirs = other
                    .groups
                    .get(&(their_stem.to_string(), layer))
                    .ok_or_else(|| {
                        format!(
                            "the other trace has no {their_stem} for layer {layer:?}, \
                             so {our_stem} cannot be compared"
                        )
                    })?;
                if let Some(divergence) = compare_group(our_stem, layer, ours, theirs, rows)? {
                    return Ok(Some(divergence));
                }
            }
        }
        Ok(None)
    }

    /// Compare every checkpoint both sides have, under the same name.
    ///
    /// This is what the engine against itself needs: the two runs differ in
    /// nothing but the prompt batch size, so every checkpoint must be
    /// bit-identical and no tolerance is allowed.
    fn compare_same_names(&self, other: &Self) -> Result<(), String> {
        for ((stem, layer), ours) in &self.groups {
            let Some(theirs) = other.groups.get(&(stem.clone(), *layer)) else {
                continue;
            };
            if let Some(divergence) = compare_group(stem, *layer, ours, theirs, ours.len())? {
                return Err(divergence.to_string());
            }
        }
        Ok(())
    }
}

/// Compare two groups of records value by value, bit for bit.
///
/// Returns `Ok(None)` when every compared value is bit-identical, and
/// `Ok(Some(divergence))` naming the first value that is not, plus how far the
/// group as a whole is apart. A structural problem -- a missing record, a
/// different element count, an unreadable file -- is an `Err`, because that is
/// a broken instrument rather than a divergence.
///
/// `rows` is how many records make up the prompt: the oracle also dumps the
/// step it generates afterwards, and that step is not part of the prompt, so
/// only the prompt's rows are compared.
fn compare_group(
    name: &str,
    layer: Option<usize>,
    ours: &[Value],
    theirs: &[Value],
    rows: usize,
) -> Result<Option<Divergence>, String> {
    if ours.len() < rows {
        return Err(format!(
            "checkpoint {name} layer {layer:?}: this side has {} records, {rows} are needed",
            ours.len()
        ));
    }
    if theirs.len() < rows {
        return Err(format!(
            "checkpoint {name} layer {layer:?}: the other side has {} records, {rows} are needed",
            theirs.len()
        ));
    }
    let mut first: Option<(usize, usize, u32, u32)> = None;
    let mut differing = 0usize;
    let mut compared = 0usize;
    let mut relative_l2 = 0.0f64;
    let mut max_absolute = 0.0f64;
    for (index, (got, expected)) in ours.iter().zip(theirs).take(rows).enumerate() {
        // The shapes are written differently on the two sides: the engine
        // writes one row per checkpoint (`[1, n_embd]`), the oracle writes the
        // whole tensor (`[n_embd]`). Same layout, different framing, so the
        // element count is what has to agree.
        if got["len"] != expected["len"] {
            return Err(format!(
                "checkpoint {name} layer {layer:?} row {index}: {} values here, {} there",
                got["len"], expected["len"]
            ));
        }
        let got_path = got["binary_path"]
            .as_str()
            .ok_or_else(|| format!("record {index} of {name} has no binary_path"))?;
        let expected_path = expected["binary_path"]
            .as_str()
            .ok_or_else(|| format!("record {index} of {name} has no binary_path there"))?;
        let got_bytes = std::fs::read(got_path).map_err(|error| format!("{got_path}: {error}"))?;
        let expected_bytes =
            std::fs::read(expected_path).map_err(|error| format!("{expected_path}: {error}"))?;
        if got_bytes.len() != expected_bytes.len() || got_bytes.len() % 4 != 0 {
            return Err(format!(
                "checkpoint {name} layer {layer:?} row {index}: byte lengths {} here, {} there",
                got_bytes.len(),
                expected_bytes.len()
            ));
        }
        let mut squared = 0.0f64;
        let mut reference_squared = 0.0f64;
        for (offset, (got_word, expected_word)) in got_bytes
            .chunks_exact(4)
            .zip(expected_bytes.chunks_exact(4))
            .enumerate()
        {
            let got_bits = u32::from_le_bytes(got_word.try_into().unwrap());
            let expected_bits = u32::from_le_bytes(expected_word.try_into().unwrap());
            let reference = f64::from(f32::from_bits(expected_bits));
            reference_squared += reference * reference;
            if got_bits != expected_bits {
                differing += 1;
                if first.is_none() {
                    first = Some((index, offset, got_bits, expected_bits));
                }
                let delta = f64::from(f32::from_bits(got_bits)) - reference;
                squared += delta * delta;
                max_absolute = max_absolute.max(delta.abs());
            }
        }
        compared += got_bytes.len() / 4;
        if squared > 0.0 {
            // A row whose reference is all zeros has no relative distance, so
            // fall back to the absolute one rather than dividing by zero.
            let row = if reference_squared > 0.0 {
                (squared / reference_squared).sqrt()
            } else {
                squared.sqrt()
            };
            relative_l2 = relative_l2.max(row);
        }
    }
    let Some((row, element, ours, theirs)) = first else {
        return Ok(None);
    };
    Ok(Some(Divergence {
        name: name.to_string(),
        layer,
        row,
        element,
        ours,
        theirs,
        differing,
        compared,
        relative_l2,
        max_absolute,
    }))
}

fn remove_trace(trace: &Path, records: &[Value]) {
    for record in records {
        if let Some(path) = record["binary_path"].as_str() {
            let _ = std::fs::remove_file(path);
        }
    }
    let _ = std::fs::remove_file(trace);
}

fn records(trace: &Path) -> Result<Vec<Value>, String> {
    std::fs::read_to_string(trace)
        .map_err(|error| format!("failed to read {}: {error}", trace.display()))?
        .lines()
        .map(|line| serde_json::from_str(line).map_err(|error| error.to_string()))
        .collect()
}

fn run(command: &mut Command, label: &str) -> Result<(), String> {
    let output = command.output().map_err(|error| error.to_string())?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{label} failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn run_fixture(model_name: &str, model: &Path, prompt: &str, max_tokens: usize) {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "rmi-parity-{}-{nonce}",
        model_name.to_ascii_lowercase()
    ));
    std::fs::create_dir(&directory).unwrap();
    let rust_trace = directory.join("rust-batch-64.jsonl");
    let scalar_trace = directory.join("rust-batch-1.jsonl");
    let oracle_trace = directory.join("oracle.jsonl");
    let max_tokens = max_tokens.to_string();

    for (batch, trace) in [("1", &scalar_trace), ("64", &rust_trace)] {
        let mut rust = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"));
        rust.args(["--model"])
            .arg(model)
            .args([
                "--prompt",
                prompt,
                "--max-tokens",
                &max_tokens,
                "--threads",
                "1",
                "--dump-logits",
                "--kv-cache",
                "f32",
                "--temp",
                "0",
                "--prefill-batch-size",
                batch,
            ])
            .env("RMI_PARITY_TRACE", trace)
            // A bitwise comparison only holds on the scalar path: the AVX2
            // kernels use FMA and a tree reduction, the oracle does not, and
            // `docs/develop/GGML_PARITY_BOUNDARY.md` scopes the bit-exact
            // contract to `RMI_SCALAR=1` for exactly that reason.
            .env("RMI_SCALAR", "1");
        run(&mut rust, "Rust inference").unwrap();
    }

    // The engine against itself: the two runs differ in nothing but the
    // prompt batch size, so every checkpoint must be bit-identical.
    let scalar = Trace::load(&scalar_trace, true).unwrap();
    let batched = Trace::load(&rust_trace, true).unwrap();
    if let Err(error) = scalar.compare_same_names(&batched) {
        panic!(
            "Rust batch=1/64: {error}; traces retained in {}",
            directory.display()
        );
    }

    // The oracle gets the engine's token ids, so "both sides saw the same
    // tokens" is a fact and not an assumption about the chat template.
    let prompt_ids: Vec<String> = batched
        .prompt_ids()
        .expect("the engine trace must contain prompt_ids")
        .iter()
        .map(|id| id.to_string())
        .collect();
    let rows = prompt_ids.len();

    let oracle = std::env::var_os("RMI_LLAMA_ORACLE").expect("RMI_LLAMA_ORACLE is required");
    let mut reference = Command::new(&oracle);
    reference
        .args(["-m"])
        .arg(model)
        .args(["-n", &max_tokens])
        .env("RMI_PARITY_TRACE", &oracle_trace)
        .env("RMI_PARITY_TOKEN_IDS", prompt_ids.join(","));
    run(&mut reference, "llama.cpp oracle").unwrap();

    let oracle_side = Trace::load(&oracle_trace, false).unwrap();
    if oracle_side.prompt_ids()
        != Some(
            &prompt_ids
                .iter()
                .map(|id| id.parse::<u64>().unwrap())
                .collect::<Vec<u64>>(),
        )
    {
        panic!(
            "the oracle saw different tokens: {:?}",
            oracle_side.prompt_ids()
        );
    }
    match batched.compare_against(&oracle_side, COMMON_CHECKPOINTS, rows) {
        Ok(None) => println!("{prompt:?}: the engine and the oracle agree bit for bit"),
        Ok(Some(divergence)) => {
            // The comparison stops here on purpose: this is the divergence a
            // bisection is after, and the report says which layer and which
            // half of it the difference was born in.
            println!("{prompt:?}: first divergence: {divergence}");
            assert!(
                divergence.relative_l2 <= FIRST_DIVERGENCE_RELATIVE_L2,
                "the first divergence is too large to be rounding: {divergence}\n\
                 traces retained in {}",
                directory.display()
            );
        }
        Err(error) => panic!("{error}\ntraces retained in {}", directory.display()),
    }

    if std::env::var_os("RMI_PARITY_KEEP_TRACES").is_some() {
        println!("traces retained in {}", directory.display());
        return;
    }
    let rust_records = records(&rust_trace).unwrap();
    let oracle_records = records(&oracle_trace).unwrap();
    remove_trace(&rust_trace, &rust_records);
    remove_trace(&scalar_trace, &records(&scalar_trace).unwrap());
    remove_trace(&oracle_trace, &oracle_records);
    std::fs::remove_dir(directory).unwrap();
}

fn run_model(model_name: &str, variable: &str) {
    let _guard = PARITY_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let model = std::env::var_os(variable).unwrap_or_else(|| panic!("{variable} is required"));
    let model = Path::new(&model);
    for (prompt, max_tokens) in [("a", 1), ("17 + 25 =", 1), ("你好", 1), ("a", 2)] {
        run_fixture(model_name, model, prompt, max_tokens);
    }
}

#[test]
#[ignore = "requires RMI_Q4_0_MODEL"]
fn dump_logits_emits_complete_step_and_layer_trace() {
    let model = std::env::var_os("RMI_Q4_0_MODEL").expect("RMI_Q4_0_MODEL is required");
    let trace = std::env::temp_dir().join(format!(
        "rmi-inference-trace-{}-{}.jsonl",
        std::process::id(),
        line!()
    ));
    let _ = std::fs::remove_file(&trace);

    let output = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args([
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a",
            "--max-tokens",
            "1",
            "--threads",
            "1",
            "--dump-logits",
            "--kv-cache",
            "f32",
        ])
        .env("RMI_PARITY_TRACE", &trace)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let records: Vec<Value> = std::fs::read_to_string(&trace)
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let names: Vec<&str> = records
        .iter()
        .map(|record| record["name"].as_str().unwrap())
        .collect();

    // The prompt's token ids come first, then the positions, then one record
    // per token for the embedding, the traced layers' checkpoints, and
    // finally the norm and the logits.
    let prompt_ids = records
        .iter()
        .find(|record| record["name"] == "prompt_ids")
        .expect("the trace must contain prompt_ids");
    let tokens = prompt_ids["token_ids"].as_array().unwrap().len();
    // The trace is token-major: for every token, the embedding, the traced
    // layers' checkpoints and then the norm and the logits.
    let mut expected = vec!["prompt_ids", "qwen3.positions"];
    for _ in 0..tokens {
        expected.push("model.input_embed");
        // Layer 0 is the only layer traced by default, and its checkpoints are
        // written in this order.
        expected.extend([
            "attn_norm-0",
            "Qcur_raw-0",
            "Kcur_raw-0",
            "Qcur_normed-0",
            "Kcur_normed-0",
            "Qcur-0",
            "Kcur-0",
            "kqv_out-0",
            "attn_proj-0",
            "ffn_out-0",
        ]);
        expected.extend(["result_norm", "result_output"]);
    }
    expected.push("generated_ids");

    assert_eq!(names, expected);
    assert_eq!(records.last().unwrap()["name"], "generated_ids");
    for record in records
        .iter()
        .filter(|record| record["name"] == "result_output")
    {
        assert_eq!(record["shape"], serde_json::json!([151936]));
        assert_eq!(record["len"], 151936);
    }

    remove_trace(&trace, &records);
}

#[test]
#[ignore = "requires RMI_Q4_0_MODEL and RMI_LLAMA_ORACLE"]
fn q4_0_first_divergence_against_the_pinned_scalar_oracle_stays_small() {
    run_model("Q4_0", "RMI_Q4_0_MODEL");
}

#[test]
#[ignore = "requires RMI_Q4_K_M_MODEL and RMI_LLAMA_ORACLE"]
fn q4_k_m_first_divergence_against_the_pinned_scalar_oracle_stays_small() {
    run_model("Q4_K_M", "RMI_Q4_K_M_MODEL");
}
