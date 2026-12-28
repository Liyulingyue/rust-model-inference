use serde_json::json;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

struct RowCheckpoint {
    name: String,
    layer: Option<usize>,
    shape: Vec<usize>,
    values: Vec<f32>,
}

thread_local! {
    static ROW_TRACE: std::cell::RefCell<Option<Vec<Vec<RowCheckpoint>>>> = const { std::cell::RefCell::new(None) };
}

/// Buffers only the current chunk, then emits the existing token-major contract.
pub(crate) struct TokenMajorTrace(bool);

impl TokenMajorTrace {
    pub(crate) fn new(rows: usize) -> Self {
        let enabled = trace_path_value().is_some();
        if enabled {
            ROW_TRACE.with(|trace| {
                assert!(trace.borrow().is_none(), "nested token-major trace");
                *trace.borrow_mut() = Some((0..rows).map(|_| Vec::new()).collect());
            });
        }
        Self(enabled)
    }
}

impl Drop for TokenMajorTrace {
    fn drop(&mut self) {
        if self.0 {
            let rows = ROW_TRACE.with(|trace| trace.borrow_mut().take().unwrap());
            for row in rows {
                for record in row {
                    report(checkpoint(
                        &record.name,
                        record.layer,
                        &record.shape,
                        &record.values,
                    ));
                }
            }
        }
    }
}

pub(crate) fn checkpoint_row(
    row: usize,
    name: &str,
    layer: Option<usize>,
    shape: &[usize],
    values: &[f32],
) -> io::Result<Option<PathBuf>> {
    if !selected(name) {
        return Ok(None);
    }
    let buffered = ROW_TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        if let Some(rows) = trace.as_mut() {
            rows[row].push(RowCheckpoint {
                name: name.into(),
                layer,
                shape: shape.into(),
                values: values.into(),
            });
            true
        } else {
            false
        }
    });
    if buffered {
        Ok(None)
    } else {
        checkpoint(name, layer, shape, values)
    }
}

pub(crate) fn checkpoint_rows(
    name: &str,
    layer: Option<usize>,
    shape: &[usize],
    values: &[f32],
) -> io::Result<Option<PathBuf>> {
    if !ROW_TRACE.with(|trace| trace.borrow().is_some()) {
        return checkpoint(name, layer, shape, values);
    }
    let width: usize = shape[1..].iter().product();
    assert_eq!(values.len(), shape[0] * width);
    let mut row_shape = shape.to_vec();
    row_shape[0] = 1;
    for (row, values) in values.chunks_exact(width).enumerate() {
        checkpoint_row(row, name, layer, &row_shape, values)?;
    }
    Ok(None)
}

/// The trace path, if tracing is on.
///
/// An empty value counts as off. It used to count as on, and the trace files
/// are named after this path, so an empty one put them in the working
/// directory.
fn trace_path_value() -> Option<PathBuf> {
    std::env::var("RMI_PARITY_TRACE")
        .ok()
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

fn trace_path() -> io::Result<PathBuf> {
    trace_path_value()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "RMI_PARITY_TRACE is unset"))
}

fn selected(name: &str) -> bool {
    std::env::var("RMI_PARITY_FILTER")
        .ok()
        .map(|filter| filter.split(',').any(|candidate| candidate == name))
        .unwrap_or(true)
}

pub(crate) fn enabled(name: &str) -> bool {
    trace_path_value().is_some() && selected(name)
}

fn append(value: &serde_json::Value) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(trace_path()?)?;
    serde_json::to_writer(&mut file, value)?;
    file.write_all(b"\n")
}

struct OccurrenceState {
    path: PathBuf,
    counts: HashMap<String, usize>,
}

fn next_occurrence(name: &str) -> io::Result<usize> {
    let path = trace_path()?;
    static STATE: OnceLock<Mutex<Option<OccurrenceState>>> = OnceLock::new();
    let state = STATE.get_or_init(|| Mutex::new(None));
    let mut state = state
        .lock()
        .map_err(|_| io::Error::other("parity trace occurrence state poisoned"))?;
    if state.as_ref().is_none_or(|current| current.path != path) {
        let mut counts = HashMap::new();
        if let Ok(contents) = std::fs::read_to_string(&path) {
            for line in contents.lines() {
                let value: serde_json::Value = serde_json::from_str(line)?;
                if let Some(name) = value["name"].as_str() {
                    *counts.entry(name.to_owned()).or_insert(0) += 1;
                }
            }
        }
        *state = Some(OccurrenceState { path, counts });
    }
    let current = state.as_mut().unwrap();
    let occurrence = current.counts.entry(name.to_owned()).or_insert(0);
    let result = *occurrence;
    *occurrence += 1;
    Ok(result)
}

fn full_f32(name: &str, occurrence: usize, values: &[f32]) -> io::Result<PathBuf> {
    let trace = trace_path()?;
    let path = if occurrence == 0 {
        PathBuf::from(format!("{}.{}.f32", trace.display(), name))
    } else {
        PathBuf::from(format!("{}.{}.{}.f32", trace.display(), name, occurrence))
    };
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(path)
}

pub fn checkpoint(
    name: &str,
    layer: Option<usize>,
    shape: &[usize],
    values: &[f32],
) -> io::Result<Option<PathBuf>> {
    checkpoint_at(name, layer, None, shape, values)
}

pub fn checkpoint_at(
    name: &str,
    layer: Option<usize>,
    step: Option<usize>,
    shape: &[usize],
    values: &[f32],
) -> io::Result<Option<PathBuf>> {
    if !selected(name) {
        return Ok(None);
    }
    let expected_len = shape.iter().try_fold(1usize, |length, dimension| {
        length
            .checked_mul(*dimension)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "checkpoint shape overflow"))
    })?;
    if expected_len != values.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "checkpoint {name} shape has {expected_len} values, buffer has {}",
                values.len()
            ),
        ));
    }
    let sum = values.iter().map(|value| f64::from(*value)).sum::<f64>();
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let head: Vec<f32> = values.iter().copied().take(8).collect();
    let mut tail: Vec<f32> = values.iter().rev().copied().take(8).collect();
    tail.reverse();
    let occurrence = next_occurrence(name)?;
    let binary_path = full_f32(name, occurrence, values)?;
    append(&json!({
        "name": name,
        "layer": layer,
        "step": step,
        "shape": shape,
        "len": values.len(),
        "finite": values.iter().all(|value| value.is_finite()),
        "sum": sum,
        "min": min,
        "max": max,
        "head": head,
        "tail": tail,
        "occurrence": occurrence,
        "binary_path": binary_path,
    }))?;
    Ok(Some(binary_path))
}

fn report_message<T>(result: io::Result<T>) -> Option<String> {
    result
        .err()
        .and_then(|error| trace_path_value().map(|_| format!("parity trace error: {error}")))
}

pub fn report<T>(result: io::Result<T>) {
    if let Some(message) = report_message(result) {
        eprintln!("{message}");
    }
}

pub fn token_ids(name: &str, values: &[u32]) -> io::Result<()> {
    if selected(name) {
        append(&json!({
            "name": name,
            "shape": [values.len()],
            "len": values.len(),
            "token_ids": values,
        }))?;
    }
    Ok(())
}

pub fn usize_values(name: &str, shape: &[usize], values: &[usize]) -> io::Result<()> {
    if selected(name) {
        let expected_len = shape.iter().try_fold(1usize, |length, dimension| {
            length.checked_mul(*dimension).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "usize trace shape overflow")
            })
        })?;
        if expected_len != values.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "trace {name} expected {expected_len} values, got {}",
                    values.len()
                ),
            ));
        }
        append(&json!({ "name": name, "shape": shape, "usize_values": values }))?;
    }
    Ok(())
}

pub fn bool_values(name: &str, values: &[bool]) -> io::Result<()> {
    if selected(name) {
        append(&json!({ "name": name, "bool_values": values }))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn isolated(name: &str) -> bool {
        if std::env::var_os("RMI_TRACE_TEST_CHILD").is_some() {
            return false;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("parity_trace::tests::{name}")])
            .env("RMI_TRACE_TEST_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    #[test]
    fn checkpoint_schema_has_deterministic_stats_and_names() {
        if isolated("checkpoint_schema_has_deterministic_stats_and_names") {
            return;
        }
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let path = std::env::temp_dir().join(format!(
            "rmi-parity-trace-{}-{}.jsonl",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_file(&path);
        std::env::set_var("RMI_PARITY_TRACE", &path);
        let binary = checkpoint("Qcur_normed-0", Some(0), &[2], &[1.0, 3.0])
            .unwrap()
            .unwrap();
        usize_values("qwen35.positions", &[1, 4], &[7, 7, 7, 0]).unwrap();
        bool_values("qwen35.is_recurrent", &[true, false]).unwrap();
        token_ids("z_image.prompt_ids", &[10, 20]).unwrap();
        let records: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let value = &records[0];
        assert_eq!(value["name"], "Qcur_normed-0");
        assert_eq!(value["layer"], 0);
        assert_eq!(value["shape"], json!([2]));
        assert_eq!(value["sum"], 4.0);
        assert_eq!(value["min"], 1.0);
        assert_eq!(value["max"], 3.0);
        assert_eq!(records[1]["shape"], json!([1, 4]));
        assert_eq!(records[1]["usize_values"], json!([7, 7, 7, 0]));
        assert_eq!(records[2]["bool_values"], json!([true, false]));
        assert_eq!(records[3]["shape"], json!([2]));
        assert_eq!(records[3]["len"], 2);
        assert_eq!(records[3]["token_ids"], json!([10, 20]));
        assert_eq!(std::fs::read(&binary).unwrap().len(), 8);
        std::fs::remove_file(binary).unwrap();
        std::fs::remove_file(path).unwrap();
        std::env::remove_var("RMI_PARITY_TRACE");
    }

    #[test]
    fn repeated_checkpoints_keep_every_full_buffer_and_record_its_sidecar() {
        if isolated("repeated_checkpoints_keep_every_full_buffer_and_record_its_sidecar") {
            return;
        }
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let path = std::env::temp_dir().join(format!(
            "rmi-parity-trace-{}-{}.jsonl",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_file(&path);
        std::env::set_var("RMI_PARITY_TRACE", &path);

        let first = checkpoint("result_output", None, &[2], &[1.0, 2.0])
            .unwrap()
            .unwrap();
        let second = checkpoint("result_output", None, &[2], &[3.0, 4.0])
            .unwrap()
            .unwrap();
        let records: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();

        assert_eq!(
            first,
            PathBuf::from(format!("{}.result_output.f32", path.display()))
        );
        assert_ne!(first, second);
        assert_eq!(records[0]["name"], "result_output");
        assert_eq!(records[1]["name"], "result_output");
        assert_eq!(records[0]["occurrence"], 0);
        assert_eq!(records[1]["occurrence"], 1);
        assert_eq!(records[0]["binary_path"], first.to_string_lossy().as_ref());
        assert_eq!(records[1]["binary_path"], second.to_string_lossy().as_ref());
        assert_eq!(
            std::fs::read(&first).unwrap(),
            [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat()
        );
        assert_eq!(
            std::fs::read(&second).unwrap(),
            [3.0f32.to_le_bytes(), 4.0f32.to_le_bytes()].concat()
        );

        std::fs::remove_file(first).unwrap();
        std::fs::remove_file(second).unwrap();
        std::fs::remove_file(path).unwrap();
        std::env::remove_var("RMI_PARITY_TRACE");
    }

    #[test]
    fn exact_layered_filter_keeps_gemma4_kv_records() {
        if isolated("exact_layered_filter_keeps_gemma4_kv_records") {
            return;
        }
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let path = std::env::temp_dir().join(format!(
            "rmi-parity-trace-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.gemma4.kv.0.keys.f32", path.display()));
        std::env::set_var("RMI_PARITY_TRACE", &path);
        std::env::set_var("RMI_PARITY_FILTER", "gemma4.kv");
        assert!(enabled("gemma4.kv"));
        assert!(checkpoint("gemma4.kv.0.keys", Some(0), &[1], &[1.0])
            .unwrap()
            .is_none());
        std::env::set_var(
            "RMI_PARITY_FILTER",
            "gemma4.kv,gemma4.kv.0.keys,gemma4.kv.0.values",
        );
        assert!(enabled("gemma4.kv"));
        let keys = checkpoint("gemma4.kv.0.keys", Some(0), &[1], &[1.0])
            .unwrap()
            .unwrap();
        let values = checkpoint("gemma4.kv.0.values", Some(0), &[1], &[2.0])
            .unwrap()
            .unwrap();
        let records = std::fs::read_to_string(&path).unwrap();
        assert!(records.contains("gemma4.kv.0.keys"));
        assert!(records.contains("gemma4.kv.0.values"));
        std::fs::remove_file(keys).unwrap();
        std::fs::remove_file(values).unwrap();
        std::fs::remove_file(path).unwrap();
        std::env::remove_var("RMI_PARITY_TRACE");
        std::env::remove_var("RMI_PARITY_FILTER");
    }

    #[test]
    fn reporting_is_silent_only_when_trace_path_is_unset() {
        if isolated("reporting_is_silent_only_when_trace_path_is_unset") {
            return;
        }
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        std::env::remove_var("RMI_PARITY_TRACE");
        assert_eq!(
            report_message(Err::<(), _>(io::Error::new(
                io::ErrorKind::NotFound,
                "RMI_PARITY_TRACE is unset",
            ))),
            None
        );

        std::env::set_var("RMI_PARITY_TRACE", "configured.jsonl");
        assert_eq!(
            report_message(Err::<(), _>(io::Error::new(
                io::ErrorKind::InvalidInput,
                "configured failure",
            )))
            .as_deref(),
            Some("parity trace error: configured failure")
        );
        std::env::remove_var("RMI_PARITY_TRACE");
    }
}
