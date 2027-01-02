//! Source-frame sampling used by the Muse Glimmer processor.

pub(crate) fn sample_frames(total: usize, fps: f64) -> (Vec<usize>, Vec<f64>) {
    let wanted = ((total as f64 * 2.0 / fps) as usize).min(total).min(600);
    let count = (wanted / 2 * 2).max(2).min(total);
    if count == 1 {
        return (vec![0], vec![0.0]);
    }
    let last = (total - 1) as f32;
    let step = last / (count - 1) as f32;
    let mut indices = (0..count - 1)
        .map(|i| {
            if i < count / 2 {
                (i as f32 * step) as usize
            } else {
                (-step).mul_add((count - i - 1) as f32, last) as usize
            }
        })
        .collect::<Vec<_>>();
    indices.push(total - 1);
    let timestamps = indices
        .iter()
        .step_by(2)
        .map(|&frame| frame as f64 / fps)
        .collect();
    (indices, timestamps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_samples_cover_endpoints_and_stamp_first_frame_of_pair() {
        let (indices, timestamps) = sample_frames(1, 30.);
        assert_eq!(indices, [0]);
        assert!(timestamps[0].abs() < 1e-6);
        let (indices, timestamps) = sample_frames(60, 10.);
        assert_eq!(indices, [0, 5, 10, 16, 21, 26, 32, 37, 42, 48, 53, 59]);
        let expected = [0.0, 1.0, 2.1, 3.2, 4.2, 5.3];
        assert_eq!(timestamps.len(), expected.len());
        for (actual, expected) in timestamps.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
