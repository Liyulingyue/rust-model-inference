//! The DiT's flow samplers.
//!
//! The upstream's `acemusic/backend/pytorch/dit_sampling.py` integrates the
//! flow ODE on a grid of times that runs from one down to zero:
//!
//! ```text
//! u = linspace(1, 0, steps + 1);  t = shift * u / (1 + (shift - 1) * u)
//! ```
//!
//! The state is the pair `(x0, eps)`: the model's input at the time `t` is
//! `(1 - t) * x0 + t * eps`, and the velocity it returns updates the pair
//! with
//!
//! ```text
//! x0  = state - t * velocity
//! eps = state + (1 - t) * velocity
//! ```
//!
//! Three integrators are implemented, and the release's config picks between
//! them:
//!
//! | sampler | forwards | what it does |
//! | --- | --- | --- |
//! | `euler` | `steps` | one forward per interval |
//! | `ab3` | `steps` | Adams-Bashforth-3 with an explicit-midpoint start: two forwards in the first interval, one in each later one |
//! | `midpoint` | `steps` | an explicit midpoint per half interval |
//!
//! The `ab3` integrator's grid has `steps - 1` intervals, so the forward
//! count still comes to `steps`.

/// The flow samplers the upstream implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowSampler {
    /// One forward per interval.
    Euler,
    /// Third-order Adams-Bashforth with an explicit-midpoint start.
    Ab3,
    /// An explicit midpoint per half interval.
    Midpoint,
}

impl FlowSampler {
    /// The upstream's name for the sampler.
    pub fn name(self) -> &'static str {
        match self {
            FlowSampler::Euler => "euler",
            FlowSampler::Ab3 => "ab3",
            FlowSampler::Midpoint => "midpoint",
        }
    }

    /// Whether the sampler needs at least two forwards.
    pub fn needs_two_steps(self) -> bool {
        matches!(self, FlowSampler::Ab3)
    }
}

/// The Euler time grid: `steps + 1` times from one down to zero.
///
/// `u` runs from one to zero in `steps` equal parts and the grid is the
/// shifted `t = shift * u / (1 + (shift - 1) * u)`.
///
/// The grid is torch's `linspace`, reproduced with its own arithmetic: the
/// step is a float32, the lower half counts forwards from the start and the
/// upper half backwards from the end. Computing `1 - i / steps` instead
/// differs from torch by one float32 step of the last place -- and, worse
/// for the `ab3` sampler, it makes the grid *uniform*, which changes the
/// step the sampler integrates over.
pub fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    assert!(steps >= 1, "the flow grid needs at least one step");
    let count = steps + 1;
    let (start, end) = (1.0f32, 0.0f32);
    let step = (end - start) / (count - 1) as f32;
    let mut times = Vec::with_capacity(count);
    for index in 0..count {
        let u = if index * 2 < count {
            start + step * index as f32
        } else {
            end - step * (count - index - 1) as f32
        };
        times.push(shift * u / (1.0 + (shift - 1.0) * u));
    }
    times
}

/// The velocity the model returns at one time.
///
/// The pair is the state the ODE integrates over: `x0` is the state's clean
/// end and `eps` its noise end, and the model's input at the time `t` is
/// `(1 - t) * x0 + t * eps`.
pub type Velocity<'a> = &'a mut dyn FnMut(&[f32], &[f32], f32) -> Vec<f32>;

/// Sample the flow ODE with exactly `steps` network forwards.
///
/// `noise` is the state at `t = 1` and the result is the state at `t = 0`.
/// The sampler's grid and its arithmetic are the upstream's.
pub fn flow_sample(
    sampler: FlowSampler,
    predict: Velocity<'_>,
    noise: &[f32],
    steps: usize,
    shift: f32,
) -> Vec<f32> {
    match sampler {
        FlowSampler::Euler => euler_sample(predict, noise, &euler_times(steps, shift)),
        FlowSampler::Ab3 => {
            assert!(steps >= 2, "the ab3 sampler needs steps >= 2");
            ab3_sample(predict, noise, &euler_times(steps - 1, shift))
        }
        FlowSampler::Midpoint => {
            assert!(
                steps % 2 == 0,
                "the midpoint sampler needs an even number of forwards"
            );
            midpoint_sample(predict, noise, &euler_times(steps / 2, shift))
        }
    }
}

/// Euler's method: one forward per interval.
fn euler_sample(mut predict: Velocity<'_>, noise: &[f32], times: &[f32]) -> Vec<f32> {
    let mut x0 = vec![0.0f32; noise.len()];
    let mut eps = noise.to_vec();
    let mut state = vec![0.0f32; noise.len()];
    let mut velocity = vec![0.0f32; noise.len()];
    for index in 0..times.len() - 1 {
        let time = times[index];
        let one_minus = one_minus(time);
        velocity = predict(&x0, &eps, time);
        for row in 0..state.len() {
            state[row] = one_minus * x0[row] + time * eps[row];
            x0[row] = state[row] - time * velocity[row];
            eps[row] = state[row] + one_minus * velocity[row];
        }
    }
    x0
}

/// Adams-Bashforth-3 with an explicit-midpoint start.
///
/// The first interval spends two forwards (one at the interval's start and
/// one at its midpoint) and seeds the history; the later intervals are
/// third-order, with the variable-step weights the upstream computes by
/// integrating the Lagrange basis over the interval.
fn ab3_sample(mut predict: Velocity<'_>, noise: &[f32], times: &[f32]) -> Vec<f32> {
    let mut x0 = vec![0.0f32; noise.len()];
    let mut eps = noise.to_vec();
    let mut state = vec![0.0f32; noise.len()];
    // The history keeps the three newest (time, velocity) pairs, newest
    // first, exactly as the upstream's list does.
    let mut history: Vec<(f64, Vec<f32>)> = Vec::new();
    let mut increment = vec![0.0f32; noise.len()];
    for index in 0..times.len() - 1 {
        let time = times[index];
        let time64 = f64::from(time);
        let step = time64 - f64::from(times[index + 1]);
        let one_minus = one_minus(time);
        let velocity = predict(&x0, &eps, time);
        for row in 0..state.len() {
            state[row] = one_minus * x0[row] + time * eps[row];
        }
        history.insert(0, (time64, velocity));
        history.truncate(3);
        if index == 0 {
            // The midpoint pair evaluates to `state - (step / 2) * velocity`.
            let half_x0: Vec<f32> = (0..state.len())
                .map(|row| state[row] - time * history[0].1[row])
                .collect();
            let half_eps: Vec<f32> = (0..state.len())
                .map(|row| state[row] + one_minus * history[0].1[row])
                .collect();
            increment = predict(&half_x0, &half_eps, (time64 - step / 2.0) as f32);
        } else {
            let nodes: Vec<f64> = history.iter().map(|(node, _)| *node).collect();
            let weights = adams_bashforth_weights(&nodes, time64, time64 - step);
            for row in 0..state.len() {
                increment[row] = weights
                    .iter()
                    .zip(history.iter())
                    .map(|(weight, (_, value))| (*weight as f32) * value[row])
                    .sum();
            }
        }
        for row in 0..state.len() {
            x0[row] = state[row] - time * increment[row];
            eps[row] = state[row] + one_minus * increment[row];
        }
    }
    x0
}

/// The explicit midpoint: two forwards per interval of the halved grid.
fn midpoint_sample(mut predict: Velocity<'_>, noise: &[f32], times: &[f32]) -> Vec<f32> {
    let mut x0 = vec![0.0f32; noise.len()];
    let mut eps = noise.to_vec();
    let mut state = vec![0.0f32; noise.len()];
    for index in 0..times.len() - 1 {
        let start = times[index];
        let end = times[index + 1];
        let start64 = f64::from(start);
        let one_minus = one_minus(start);
        for row in 0..state.len() {
            state[row] = one_minus * x0[row] + start * eps[row];
        }
        let first = predict(&x0, &eps, start);
        let half_x0: Vec<f32> = (0..state.len())
            .map(|row| state[row] - start * first[row])
            .collect();
        let half_eps: Vec<f32> = (0..state.len())
            .map(|row| state[row] + one_minus * first[row])
            .collect();
        let middle = predict(
            &half_x0,
            &half_eps,
            ((start64 + f64::from(end)) / 2.0) as f32,
        );
        for row in 0..state.len() {
            x0[row] = state[row] - start * middle[row];
            eps[row] = state[row] + one_minus * middle[row];
        }
    }
    x0
}

/// `1 - t`, the way the upstream computes it.
///
/// The upstream's times are Python floats, so `1 - time` is a double that is
/// rounded to float32 when it meets the state. Computing it in float32
/// instead can differ by one step of the last place.
pub(crate) fn one_minus(time: f32) -> f32 {
    (1.0f64 - f64::from(time)) as f32
}

/// The Adams-Bashforth weights of a polynomial extrapolation.
///
/// `(start - end) * sum_j w_j f_j` integrates the polynomial through the
/// `(nodes_j, f_j)` pairs, with the nodes newest first. The weights come
/// from a two-point Gauss-Legendre quadrature of the Lagrange basis, which
/// is exact for the at most quadratic bases the sampler uses.
///
/// The upstream computes the weights in double precision and rounds them
/// when they multiply a float32 velocity, so they are computed here in
/// double precision too.
fn adams_bashforth_weights(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let middle = (start + end) / 2.0;
    let half = (start - end) / 2.0;
    let points = [middle - half / 3.0f64.sqrt(), middle + half / 3.0f64.sqrt()];
    (0..nodes.len())
        .map(|index| {
            let mut total = 0.0f64;
            for point in points {
                let mut basis = 1.0f64;
                for (other, node) in nodes.iter().enumerate() {
                    if other != index {
                        basis *= (point - node) / (nodes[index] - node);
                    }
                }
                total += basis;
            }
            total / 2.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream's fixed velocity: `0.5 * x0 - 0.25 * eps + t`.
    fn linear_velocity(x0: &[f32], eps: &[f32], time: f32) -> Vec<f32> {
        (0..x0.len())
            .map(|row| 0.5 * x0[row] - 0.25 * eps[row] + time)
            .collect()
    }

    /// The state the sampler's constants are pinned against.
    fn fixed_noise() -> Vec<f32> {
        (0..12).map(|row| (row as f32) / 8.0 - 0.25).collect()
    }

    /// The Euler time grid for fifty steps at the release's shift of one.
    const TIMES_50: [u32; 51] = [
        0x3f800000, 0x3f7ae148, 0x3f75c28f, 0x3f70a3d7, 0x3f6b851f, 0x3f666666, 0x3f6147ae,
        0x3f5c28f6, 0x3f570a3e, 0x3f51eb85, 0x3f4ccccd, 0x3f47ae14, 0x3f428f5c, 0x3f3d70a4,
        0x3f3851ec, 0x3f333334, 0x3f2e147b, 0x3f28f5c2, 0x3f23d70a, 0x3f1eb852, 0x3f19999a,
        0x3f147ae2, 0x3f0f5c29, 0x3f0a3d71, 0x3f051eb8, 0x3f000000, 0x3ef5c28f, 0x3eeb851e,
        0x3ee147ae, 0x3ed70a3d, 0x3ecccccc, 0x3ec28f5c, 0x3eb851eb, 0x3eae147b, 0x3ea3d70a,
        0x3e999999, 0x3e8f5c29, 0x3e851eb8, 0x3e75c28f, 0x3e6147ae, 0x3e4ccccc, 0x3e3851eb,
        0x3e23d70a, 0x3e0f5c29, 0x3df5c28f, 0x3dcccccc, 0x3da3d70a, 0x3d75c28f, 0x3d23d70a,
        0x3ca3d70a, 0x00000000,
    ];

    /// The Euler time grid for eight steps at a shift of 2.5.
    const TIMES_8_SHIFT: [u32; 9] = [
        0x3f800000, 0x3f722983, 0x3f61e1e2, 0x3f4e739d, 0x3f36db6e, 0x3f19999a, 0x3ee8ba2f,
        0x3e86bca2, 0x00000000,
    ];

    /// The Euler time grid the `ab3` sampler integrates over: seven steps,
    /// so eight nodes. The grid is not uniform -- torch's `linspace` counts
    /// its upper half backwards from the end -- and the sampler integrates
    /// over the *step* between two nodes, so a uniform grid would change
    /// the weights and the result.
    const TIMES_7: [u32; 8] = [
        0x3f800000, 0x3f5b6db7, 0x3f36db6e, 0x3f124924, 0x3edb6db8, 0x3e924925, 0x3e124925,
        0x00000000,
    ];

    /// The euler sampler's state after eight steps on the fixed velocity.
    const SAMPLE_EULER: [u32; 12] = [
        0xbf12e559, 0xbeee9168, 0xbeb7581e, 0xbe801ed4, 0xbe11cb14, 0xbd0d6200, 0x3d963428,
        0x3e398ca9, 0x3e93ff9e, 0x3ecb38e8, 0x3f013919, 0x3f1cd5bf,
    ];

    /// The ab3 sampler's state after eight steps on the fixed velocity.
    const SAMPLE_AB3: [u32; 12] = [
        0xbefd035e, 0xbec88ac9, 0xbe941235, 0xbe3f3340, 0xbdac8434, 0x3c95788f, 0x3df7407a,
        0x3e649162, 0x3ea6c149, 0x3edb39db, 0x3f07d938, 0x3f221582,
    ];

    /// The midpoint sampler's state after eight steps on the fixed velocity.
    const SAMPLE_MIDPOINT: [u32; 12] = [
        0xbedf24d2, 0xbead6ae2, 0xbe7761e4, 0xbe13ee04, 0xbd41e894, 0x3d4be6ea, 0x3e166d9a,
        0x3e79e17a, 0x3eaeaaac, 0x3ee0649c, 0x3f090f46, 0x3f21ec3e,
    ];

    #[test]
    fn the_time_grid_matches_the_reference() {
        let times = euler_times(50, 1.0);
        assert_eq!(times.len(), TIMES_50.len());
        for (index, (value, expected)) in times.iter().zip(TIMES_50.iter()).enumerate() {
            assert_eq!(
                value.to_bits(),
                *expected,
                "the time grid differs at {index}: {value}"
            );
        }
        let ab3 = euler_times(7, 1.0);
        for (index, (value, expected)) in ab3.iter().zip(TIMES_7.iter()).enumerate() {
            assert_eq!(
                value.to_bits(),
                *expected,
                "the ab3 grid differs at {index}: {value}"
            );
        }
        let shifted = euler_times(8, 2.5);
        for (index, (value, expected)) in shifted.iter().zip(TIMES_8_SHIFT.iter()).enumerate() {
            assert_eq!(
                value.to_bits(),
                *expected,
                "the shifted grid differs at {index}: {value}"
            );
        }
    }

    #[test]
    fn the_samplers_match_the_reference() {
        for (sampler, expected) in [
            (FlowSampler::Euler, &SAMPLE_EULER[..]),
            (FlowSampler::Ab3, &SAMPLE_AB3[..]),
            (FlowSampler::Midpoint, &SAMPLE_MIDPOINT[..]),
        ] {
            let mut predict = linear_velocity;
            let result = flow_sample(sampler, &mut predict, &fixed_noise(), 8, 1.0);
            assert_eq!(result.len(), expected.len());
            for (index, (value, bits)) in result.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    value.to_bits(),
                    *bits,
                    "the {} sampler differs at {index}: {value}",
                    sampler.name()
                );
            }
        }
    }

    #[test]
    fn the_samplers_spend_their_forwards() {
        for (sampler, forwards) in [
            (FlowSampler::Euler, 8usize),
            (FlowSampler::Ab3, 8),
            (FlowSampler::Midpoint, 8),
        ] {
            let mut calls = 0usize;
            let mut predict = |_: &[f32], _: &[f32], _: f32| {
                calls += 1;
                vec![0.0; 4]
            };
            let _ = flow_sample(sampler, &mut predict, &[0.0; 4], 8, 1.0);
            assert_eq!(calls, forwards, "the {} sampler", sampler.name());
        }
    }

    #[test]
    fn the_adams_bashforth_weights_are_the_documented_ones() {
        // The upstream's weights are the Gauss-Legendre average of the
        // Lagrange basis over the interval, so `(start - end) * sum_j w_j
        // f_j` is the integral of the interpolating polynomial. Over the
        // interval that holds all the nodes, that is Simpson's rule: one
        // node gives 1, two give the trapezoid's halves and three give
        // 1/6, 2/3, 1/6.
        let one = adams_bashforth_weights(&[1.0], 1.0, 0.0);
        assert!((one[0] - 1.0).abs() < 1e-6, "{one:?}");
        let two = adams_bashforth_weights(&[1.0, 0.0], 1.0, 0.0);
        assert!((two[0] - 0.5).abs() < 1e-6, "{two:?}");
        assert!((two[1] - 0.5).abs() < 1e-6, "{two:?}");
        let three = adams_bashforth_weights(&[1.0, 0.5, 0.0], 1.0, 0.0);
        assert!((three[0] - 1.0 / 6.0).abs() < 1e-6, "{three:?}");
        assert!((three[1] - 2.0 / 3.0).abs() < 1e-6, "{three:?}");
        assert!((three[2] - 1.0 / 6.0).abs() < 1e-6, "{three:?}");
    }
}
