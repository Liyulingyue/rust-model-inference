//! Decode the released Astribot S1 model coordinates into controller wire order.

use serde::Deserialize;
use serde_json::Value;
use std::ops::Range;

const MODEL_DIM: usize = 55;
const WIRE_DIM: usize = 25;
const MAX_STEPS: usize = 256;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionProfile {
    fields: Vec<FieldSpec>,
    normalization: String,
    #[serde(default)]
    prediction_only_indices: Vec<usize>,
    #[serde(default)]
    absolute_prediction_only_indices: Vec<usize>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FieldKind {
    EefCamera,
    Relative,
    Linear,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldSpec {
    name: String,
    kind: FieldKind,
    model_offset: usize,
    width: Option<usize>,
    model_used: Option<bool>,
    wire_scale: Option<f32>,
    wire_clip: Option<[f32; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Statistics {
    center: Vec<Vec<f32>>,
    scale: Vec<Vec<f32>>,
    mask: Vec<Vec<bool>>,
    epsilon: f32,
    clip: Option<[f32; 2]>,
}

struct Field {
    name: String,
    kind: FieldKind,
    wire: Range<usize>,
    model: Range<usize>,
    model_used: bool,
    wire_scale: f32,
    wire_clip: Option<[f32; 2]>,
}

#[derive(Clone, Copy)]
struct Affine {
    center: f32,
    scale: f32,
}

pub(super) struct ActionCodec {
    fields: Vec<Field>,
    mask: Vec<bool>,
    stats: Vec<[Affine; MODEL_DIM]>,
}

type Mat3 = [[f64; 3]; 3];

pub(super) struct Pose {
    state: [f32; WIRE_DIM],
    camera: Mat3,
    reference: [Option<Mat3>; WIRE_DIM],
}

impl ActionCodec {
    pub(super) fn new(
        action: Value,
        stats: Value,
        expected_mask: Vec<bool>,
        steps: usize,
    ) -> Result<Self, String> {
        let profile: ActionProfile = serde_json::from_value(action)
            .map_err(|error| format!("Invalid Astribot action profile: {error}"))?;
        if profile.normalization.is_empty() || profile.fields.is_empty() {
            return Err(
                "Astribot profile requires controller fields and standalone statistics".into(),
            );
        }
        if !(1..=MAX_STEPS).contains(&steps) {
            return Err(format!("Invalid Astribot action horizon: {steps}"));
        }

        let mut mask = vec![false; MODEL_DIM];
        let mut reserved = [false; MODEL_DIM];
        let mut wire_start = 0;
        let mut fields = Vec::with_capacity(profile.fields.len());
        for spec in profile.fields {
            let field = Field::new(spec, wire_start)?;
            let slots = &mut reserved[field.model.clone()];
            if slots.iter().any(|&used| used) {
                return Err(format!("Overlapping Astribot model field {}", field.name));
            }
            slots.fill(true);
            mask[field.model.clone()].fill(field.model_used);
            wire_start = field.wire.end;
            fields.push(field);
        }
        if wire_start != WIRE_DIM {
            return Err(format!(
                "Astribot controller width must be {WIRE_DIM}, got {wire_start}"
            ));
        }
        for &index in &profile.prediction_only_indices {
            if index >= MODEL_DIM || reserved[index] {
                return Err("Invalid or overlapping Astribot prediction-only slot".into());
            }
            reserved[index] = true;
            mask[index] = true;
        }
        if profile
            .absolute_prediction_only_indices
            .iter()
            .any(|index| !profile.prediction_only_indices.contains(index))
        {
            return Err("Absolute Astribot prediction-only slots must be prediction-only".into());
        }
        if expected_mask != mask {
            return Err("Astribot profile model action mask differs from its I/O contract".into());
        }

        let stats = Statistics::parse(stats, &mask, steps)?;
        Ok(Self {
            fields,
            mask,
            stats,
        })
    }

    pub(super) fn valid_mask(&self) -> Vec<Vec<bool>> {
        vec![self.mask.clone(); self.stats.len()]
    }

    pub(super) fn prepare_pose(
        &self,
        state: [f32; WIRE_DIM],
        camera: [[f32; 4]; 4],
    ) -> Result<Pose, String> {
        if state.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "Astribot observation needs {WIRE_DIM} finite state values"
            ));
        }
        let camera = camera_rotation(camera)?;
        let mut reference = [None; WIRE_DIM];
        for field in &self.fields {
            if matches!(field.kind, FieldKind::EefCamera) && field.model_used {
                let start = field.wire.start;
                let quaternion = std::array::from_fn(|i| f64::from(state[start + 3 + i]));
                reference[start] = Some(
                    rotation_from_quaternion(quaternion)
                        .map_err(|error| format!("Astribot observed {}: {error}", field.name))?,
                );
            }
        }
        Ok(Pose {
            state,
            camera,
            reference,
        })
    }

    pub(super) fn decode(
        &self,
        actions: &[Vec<f32>],
        pose: &Pose,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<bool>>), String> {
        let steps = self.stats.len();
        if actions.len() != steps
            || actions
                .iter()
                .any(|row| row.len() != MODEL_DIM || row.iter().any(|x| !x.is_finite()))
        {
            return Err(format!(
                "Expected {steps} rows of {MODEL_DIM} finite Astribot action values"
            ));
        }
        let mut decoded = Vec::with_capacity(steps);
        for (row, stats) in actions.iter().zip(&self.stats) {
            let denormalized: [f32; MODEL_DIM] =
                std::array::from_fn(|i| row[i] * stats[i].scale + stats[i].center);
            let mut wire = vec![0.0; WIRE_DIM];
            for field in &self.fields {
                let state = &pose.state[field.wire.clone()];
                let output = &mut wire[field.wire.clone()];
                if !field.model_used {
                    output.copy_from_slice(state);
                    continue;
                }
                let values = &denormalized[field.model.clone()];
                if values.iter().any(|x| !x.is_finite()) {
                    return Err(format!(
                        "Non-finite Astribot action field {} after denormalization",
                        field.name
                    ));
                }
                match field.kind {
                    FieldKind::EefCamera => {
                        let reference = pose.reference[field.wire.start].ok_or_else(|| {
                            format!("Missing Astribot observed rotation for {}", field.name)
                        })?;
                        decode_camera_pose(values, state, pose.camera, reference, output).map_err(
                            |error| format!("Astribot action field {}: {error}", field.name),
                        )?;
                    }
                    FieldKind::Relative => {
                        for ((out, value), origin) in output.iter_mut().zip(values).zip(state) {
                            *out = value + origin;
                        }
                    }
                    FieldKind::Linear => {
                        for (out, value) in output.iter_mut().zip(values) {
                            let value = value * field.wire_scale;
                            *out = match field.wire_clip {
                                Some([low, high]) => value.clamp(low, high),
                                None => value,
                            };
                        }
                    }
                }
            }
            if wire.iter().any(|x| !x.is_finite()) {
                return Err("Astribot decoded action includes a non-finite wire value".into());
            }
            decoded.push(wire);
        }
        // Active fields come from the model. Held fields use the validated state.
        Ok((decoded, vec![vec![true; WIRE_DIM]; steps]))
    }
}

impl Field {
    fn new(spec: FieldSpec, wire_start: usize) -> Result<Self, String> {
        let (wire_width, model_width) = match (spec.kind, spec.width) {
            (FieldKind::EefCamera, None) => (7, 9),
            (FieldKind::Linear | FieldKind::Relative, Some(width)) if width > 0 => (width, width),
            _ => return Err(format!("Invalid Astribot field width for {}", spec.name)),
        };
        let wire_stop = slice_end(wire_start, wire_width, WIRE_DIM, &spec.name)?;
        let model_stop = slice_end(spec.model_offset, model_width, MODEL_DIM, &spec.name)?;
        let wire_scale = spec.wire_scale.unwrap_or(1.0);
        if !wire_scale.is_finite()
            || wire_scale <= 0.0
            || !ordered(spec.wire_clip)
            || (!matches!(spec.kind, FieldKind::Linear)
                && (wire_scale != 1.0 || spec.wire_clip.is_some()))
        {
            return Err(format!(
                "Invalid Astribot wire scale or clipping for {}",
                spec.name
            ));
        }
        Ok(Self {
            name: spec.name,
            kind: spec.kind,
            wire: wire_start..wire_stop,
            model: spec.model_offset..model_stop,
            model_used: spec.model_used.unwrap_or(true),
            wire_scale,
            wire_clip: spec.wire_clip,
        })
    }
}

fn slice_end(start: usize, width: usize, dim: usize, name: &str) -> Result<usize, String> {
    start
        .checked_add(width)
        .filter(|&end| end <= dim)
        .ok_or_else(|| format!("Out-of-range Astribot action slice for {name}"))
}

impl Statistics {
    fn parse(
        value: Value,
        active: &[bool],
        steps: usize,
    ) -> Result<Vec<[Affine; MODEL_DIM]>, String> {
        let stats: Self = serde_json::from_value(value)
            .map_err(|error| format!("Invalid Astribot action statistics: {error}"))?;
        if !stats.epsilon.is_finite() || stats.epsilon <= 0.0 || !ordered(stats.clip) {
            return Err("Invalid Astribot normalization epsilon or clipping".into());
        }
        if stats.center.len() != steps || stats.scale.len() != steps || stats.mask.len() != steps {
            return Err(format!(
                "Astribot statistics must have {steps} calibrated rows"
            ));
        }
        stats.center.iter().zip(&stats.scale).zip(&stats.mask).map(|((center, scale), mask)| {
            if center.len() != MODEL_DIM || scale.len() != MODEL_DIM || mask.len() != MODEL_DIM
                || center.iter().any(|x| !x.is_finite())
                || scale.iter().any(|x| !x.is_finite() || *x < 0.0)
            {
                return Err(format!("Astribot statistics need {MODEL_DIM} finite values and nonnegative scales per row"));
            }
            Ok(std::array::from_fn(|i| {
                if active[i] && mask[i] && scale[i] >= stats.epsilon {
                    Affine { center: center[i], scale: scale[i] }
                } else {
                    Affine { center: 0.0, scale: 1.0 }
                }
            }))
        }).collect()
    }
}

fn ordered(bounds: Option<[f32; 2]>) -> bool {
    bounds.is_none_or(|[low, high]| low.is_finite() && high.is_finite() && low <= high)
}

fn camera_rotation(transform: [[f32; 4]; 4]) -> Result<Mat3, String> {
    let rotation = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(transform[i][j])));
    let gram = matmul(transpose(rotation), rotation);
    let det = dot(rotation[0], cross(rotation[1], rotation[2]));
    if transform.iter().flatten().any(|x| !x.is_finite())
        || transform[3]
            .iter()
            .zip([0.0, 0.0, 0.0, 1.0])
            .any(|(a, b)| (f64::from(*a) - b).abs() > 1e-5)
        || gram.iter().enumerate().any(|(i, row)| {
            row.iter()
                .enumerate()
                .any(|(j, value)| (value - f64::from(i == j)).abs() > 1e-4)
        })
        || (det - 1.0).abs() >= 1e-4
    {
        return Err(
            "Astribot camera_extrinsic must be a finite rigid base_from_camera transform".into(),
        );
    }
    Ok(rotation)
}

fn decode_camera_pose(
    values: &[f32],
    state: &[f32],
    camera: Mat3,
    reference: Mat3,
    output: &mut [f32],
) -> Result<(), String> {
    let displacement = std::array::from_fn(|i| f64::from(values[i]));
    let first = std::array::from_fn(|i| f64::from(values[i + 3]));
    let second = std::array::from_fn(|i| f64::from(values[i + 6]));
    let first_norm = dot(first, first).sqrt().max(1e-12);
    let first = first.map(|x| x / first_norm);
    let parallel = dot(first, second);
    let second = std::array::from_fn(|i| second[i] - parallel * first[i]);
    let second_norm = dot(second, second).sqrt();
    if dot(first, first).sqrt() < 0.99 || second_norm < 1e-8 {
        return Err("predicted rotation has degenerate basis columns".into());
    }
    let second = second.map(|x| x / second_norm);
    let delta = transpose([first, second, cross(first, second)]);

    for (i, row) in camera.iter().enumerate() {
        output[i] = (dot(*row, displacement) + f64::from(state[i])) as f32;
    }
    // Translate the displacement in base coordinates and conjugate the
    // relative rotation before composing with the observed orientation.
    let rotation = matmul(matmul(matmul(camera, delta), transpose(camera)), reference);
    output[3..].copy_from_slice(&quaternion_from_rotation(rotation).map(|x| x as f32));
    Ok(())
}

fn rotation_from_quaternion(quat: [f64; 4]) -> Result<Mat3, String> {
    let norm = dot(quat, quat).sqrt();
    if (norm - 1.0).abs() > 1e-4 {
        return Err("expected a unit XYZW quaternion".into());
    }
    let [x, y, z, w] = quat.map(|q| q / norm);
    Ok([
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            w * w - x * x - y * y + z * z,
        ],
    ])
}

fn quaternion_from_rotation(r: Mat3) -> [f64; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let skew = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let mut candidates = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            candidates[i][j] = r[i][j] + r[j][i] + if i == j { 1.0 - trace } else { 0.0 };
        }
        candidates[i][3] = skew[i];
        candidates[3][i] = skew[i];
    }
    candidates[3][3] = 1.0 + trace;
    let mut pivot = 0;
    for i in 1..4 {
        if candidates[i][i] > candidates[pivot][pivot] {
            pivot = i;
        }
    }
    let quat = candidates[pivot];
    let norm = dot(quat, quat).sqrt();
    let sign = if quat[3] < 0.0 { -1.0 } else { 1.0 };
    quat.map(|q| sign * (q / norm))
}

fn transpose(m: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

fn matmul(a: Mat3, b: Mat3) -> Mat3 {
    let columns = transpose(b);
    a.map(|row| columns.map(|col| dot(row, col)))
}

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn released_action_spec() -> Value {
        json!({
            "fields": [
                {"name":"torso_eef", "kind":"eef_camera", "model_offset":41},
                {"name":"head_qpos", "kind":"relative", "model_offset":50, "width":2},
                {"name":"left_eef", "kind":"eef_camera", "model_offset":7},
                {"name":"left_gripper", "kind":"linear", "model_offset":16, "width":1},
                {"name":"right_eef", "kind":"eef_camera", "model_offset":24},
                {"name":"right_gripper", "kind":"linear", "model_offset":33, "width":1}
            ],
            "prediction_only_indices": [0,1,2,3,4,5,6,17,18,19,20,21,22,23,34,35,36,37,52,53,54],
            "absolute_prediction_only_indices": [34,35,36,37],
            "normalization": "astribot_s1_action_stats.json"
        })
    }

    fn released_mask() -> Vec<bool> {
        (0..55).map(|i| !(38..41).contains(&i)).collect()
    }

    fn unit_stats(steps: usize) -> Value {
        json!({"center": vec![vec![0.0; 55]; steps], "scale": vec![vec![1.0; 55]; steps],
               "mask": vec![vec![true; 55]; steps], "epsilon": 0.001, "clip": [-0.25, 0.25]})
    }

    fn pose_inputs() -> ([f32; 25], [[f32; 4]; 4]) {
        let mut state = [0.0; 25];
        state[..7].copy_from_slice(&[1., 2., 3., 0.38268343, 0., 0., 0.9238795]);
        state[7..9].copy_from_slice(&[0.1, -0.2]);
        state[15] = 1.0;
        state[23] = 1.0;
        let camera = [
            [0.0, -1.0, 0.0, 9.0],
            [1.0, 0.0, 0.0, -4.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        (state, camera)
    }

    fn predictions() -> Vec<f32> {
        let mut row = vec![0.0; 55];
        for model_offset in [7, 24, 41] {
            row[model_offset + 3] = 1.0;
            row[model_offset + 7] = 1.0;
        }
        row
    }

    #[test]
    fn decodes_camera_relative_rotations_and_stepwise_statistics() {
        let mut stats = unit_stats(2);
        stats["center"][0][41] = json!(1.0);
        stats["scale"][1][41] = json!(3.0);
        stats["center"][0][42] = json!(99.0);
        stats["scale"][0][42] = json!(0.0005);
        stats["center"][0][43] = json!(-99.0);
        stats["mask"][0][43] = json!(false);
        stats["center"][0][16] = json!(1.0);
        stats["scale"][0][16] = json!(2.0);
        let codec = ActionCodec::new(released_action_spec(), stats, released_mask(), 2).unwrap();
        assert_eq!(codec.valid_mask(), vec![released_mask(); 2]);
        let (state, camera) = pose_inputs();
        let pose = codec.prepare_pose(state, camera).unwrap();
        let mut row = predictions();
        row[41..50].copy_from_slice(&[1., -1., 0.5, 1., 0., 0., 0., 0., 1.]);
        row[16] = 4.0;
        row[50] = 0.4;
        row[51] = 0.3;
        // A prediction-only slot never affects the wire output.
        row[37] = 9.0;
        let (decoded, valid) = codec.decode(&[row.clone(), row], &pose).unwrap();
        assert_eq!(valid, vec![vec![true; 25]; 2]);
        assert_eq!(decoded[0].len(), 25);
        // Camera +90 degrees about z maps the x displacement to base y.
        for (row, expected_y) in decoded.iter().zip([4.0, 5.0]) {
            for (actual, expected) in row[..3].iter().zip([2.0, expected_y, 3.5]) {
                assert!((actual - expected).abs() < 1e-6);
            }
        }
        // R_y(+90 degrees) @ R_x(+45 degrees), in XYZW order.
        for (actual, expected) in
            decoded[0][3..7]
                .iter()
                .zip([0.27059805, 0.6532815, -0.27059805, 0.6532815])
        {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!((decoded[0][7] - 0.5).abs() < 1e-6);
        assert!((decoded[0][8] - 0.1).abs() < 1e-6);
        assert!((decoded[0][16] - 9.0).abs() < 1e-6);
        assert!((decoded[1][16] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_mismatched_masks_overlapping_fields_and_invalid_statistics() {
        let mut mask = released_mask();
        mask[38] = true;
        assert!(ActionCodec::new(released_action_spec(), unit_stats(1), mask, 1).is_err());
        let mut spec = released_action_spec();
        spec["fields"][3]["model_offset"] = json!(7);
        assert!(ActionCodec::new(spec, unit_stats(1), released_mask(), 1).is_err());
        let mut stats = unit_stats(1);
        stats["scale"][0][16] = json!(-1.0);
        assert!(ActionCodec::new(released_action_spec(), stats, released_mask(), 1).is_err());
        assert!(
            ActionCodec::new(released_action_spec(), unit_stats(1), released_mask(), 2).is_err()
        );
    }

    #[test]
    fn rejects_invalid_pose_and_degenerate_rotation() {
        let codec =
            ActionCodec::new(released_action_spec(), unit_stats(1), released_mask(), 1).unwrap();
        let (mut state, camera) = pose_inputs();
        let mut reflected = camera;
        reflected[2][2] = -1.0;
        assert!(codec.prepare_pose(state, reflected).is_err());
        let pose = codec.prepare_pose(state, camera).unwrap();
        state[6] = 0.0;
        assert!(codec.prepare_pose(state, camera).is_err());
        let mut degenerate = predictions();
        degenerate[44..50].copy_from_slice(&[1., 0., 0., 2., 0., 0.]);
        assert!(codec.decode(&[degenerate], &pose).is_err());
        assert!(codec.decode(&[], &pose).is_err());
    }

    #[test]
    #[ignore = "requires the released Astribot profile, statistics and saved official decode"]
    fn released_astribot_actions_match_official_decode() {
        #[derive(serde::Deserialize)]
        struct Observation {
            state: [f32; 25],
            camera_extrinsic: [[f32; 4]; 4],
        }
        #[derive(serde::Deserialize)]
        struct Predictions {
            action: Vec<Vec<f32>>,
        }
        #[derive(serde::Deserialize)]
        struct Decoded {
            decoded_action: Vec<Vec<f32>>,
            decoded_valid: Vec<Vec<bool>>,
        }
        let model = std::path::PathBuf::from(std::env::var_os("RMI_ASTRIBOT_MODEL").unwrap());
        let fixture = std::path::PathBuf::from(std::env::var_os("RMI_ASTRIBOT_FIXTURE").unwrap());
        let read_model = |name| std::fs::read(model.join(name)).unwrap();
        let read_fixture = |name| std::fs::read(fixture.join(name)).unwrap();
        let profile: Value =
            serde_json::from_slice(&read_model("astribot_s1_profile.json")).unwrap();
        let stats = serde_json::from_slice(&read_model("astribot_s1_action_stats.json")).unwrap();
        let codec =
            ActionCodec::new(profile["action"].clone(), stats, released_mask(), 24).unwrap();
        let observation: Observation =
            serde_json::from_slice(&read_fixture("observation/observation.json")).unwrap();
        let pose = codec
            .prepare_pose(observation.state, observation.camera_extrinsic)
            .unwrap();
        let predicted: Predictions =
            serde_json::from_slice(&read_fixture("outputs/q4_0-rust.json")).unwrap();
        let expected: Decoded =
            serde_json::from_slice(&read_fixture("outputs/q4_0-rust-decoded.json")).unwrap();
        let (decoded, valid) = codec.decode(&predicted.action, &pose).unwrap();
        assert_eq!(valid, expected.decoded_valid);
        assert_eq!(decoded.len(), expected.decoded_action.len());
        let mut max_error = 0.0f32;
        for (actual, expected) in decoded.into_iter().zip(expected.decoded_action) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(actual.is_finite() && expected.is_finite());
                max_error = max_error.max((actual - expected).abs());
            }
        }
        eprintln!("Astribot decoded action max abs error {max_error:.9}");
        assert!(max_error < 1e-5);
    }
}
