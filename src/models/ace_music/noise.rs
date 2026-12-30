//! The DiT's seeded noise.
//!
//! The upstream does not draw the DiT's noise from torch: the release's two
//! backends replay a **saved session seed**, and the noise they replay is
//! MLX's. `acemusic/backend/pytorch/dit_noise.py` is the upstream's
//! transcription of it:
//!
//! * `mlx/random.cpp` -- `mlx.random.normal` draws uniforms and turns them
//!   into normals with the inverse error function. Its endpoints are rounded
//!   the way MLX rounds them: the largest float32 below one, and the uniform
//!   is mapped to `[-upper, upper]` before the transform.
//! * `mlx/backend/cpu/threefry.cpp` -- the counter is Threefry2x32-20, and
//!   MLX splits the draw in two halves that the same twenty rounds advance.
//!
//! The upstream's file is the reference here, so this module reproduces its
//! arithmetic rather than MLX's:
//!
//! ```text
//! half  = frames * 128 / 2
//! left  = i + key_hi                 (i = 0 .. half)
//! right = half + i + key_lo
//! for block in 0 .. 5:
//!     for shift in ((13, 15, 26, 6), (17, 29, 16, 24))[block % 2]:
//!         left  += right
//!         right  = left ^ rotate_left(right, shift)
//!     left  += keys[(block + 1) % 3]
//!     right += keys[(block + 2) % 3] + block + 1
//! uniform = float32(word) * 2^-32, clamped to `upper`, then 2 * u - upper
//! normal = erfinv(uniform) * sqrt(2)
//! ```
//!
//! The inverse error function is computed in double precision and rounded to
//! float32, while the upstream runs torch's float32 `erfinv`. The two agree
//! to within one float32 step of the last place (measured over the release's
//! window: the largest difference is 1 ulp), which is the difference the
//! noise table carries.

/// The DiT's latent width: every frame has 128 channels.
pub const LATENT_CHANNELS: usize = 128;

/// The largest float32 below one (`nextafter(1.0, 0.0)`).
const UPPER: f32 = f32::from_bits(0x3f7f_ffff);

/// The upstream's seeded noise: `frames` rows of 128 normals.
///
/// The rows are the DiT's latents at `t = 1`: the state the flow ODE starts
/// from.
pub fn seeded_noise(frames: usize, seed: u64) -> Vec<f32> {
    let total = frames * LATENT_CHANNELS;
    let (left, right) = threefry(total / 2, seed);
    let mut noise = Vec::with_capacity(total);
    for word in left.iter().chain(right.iter()) {
        // `float32(word) * 2^-32` is what numpy's `astype(float32)` followed
        // by the multiply computes: the conversion rounds the 32-bit word to
        // the nearest float32, and the multiply by a power of two is exact.
        let uniform = (*word as f32) * (1.0 / 4_294_967_296.0);
        let uniform = uniform.min(UPPER);
        let uniform = uniform * 2.0 - UPPER;
        noise.push(erfinv_f64(f64::from(uniform)) as f32 * (2.0f64.sqrt() as f32));
    }
    noise
}

/// MLX's split Threefry2x32-20 counter.
///
/// The two halves start at `key_hi` and `key_lo` and every round adds one
/// half into the other before the rotation, which is what makes the counter
/// a *counter* rather than a hash: the words are the running sums.
fn threefry(half: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let key_hi = (seed >> 32) as u32;
    let key_lo = seed as u32;
    let keys = [key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD1_1BDA];
    let mut left: Vec<u32> = (0..half).map(|index| index as u32).collect();
    let mut right: Vec<u32> = (0..half).map(|index| (half + index) as u32).collect();
    for value in left.iter_mut() {
        *value = value.wrapping_add(key_hi);
    }
    for value in right.iter_mut() {
        *value = value.wrapping_add(key_lo);
    }
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    for block in 0..5u32 {
        for &shift in &ROTATIONS[(block % 2) as usize] {
            for index in 0..half {
                left[index] = left[index].wrapping_add(right[index]);
                let rotated = (right[index] << shift) | (right[index] >> (32 - shift));
                right[index] = left[index] ^ rotated;
            }
        }
        let left_key = keys[((block + 1) % 3) as usize];
        let right_key = keys[((block + 2) % 3) as usize].wrapping_add(block + 1);
        for index in 0..half {
            left[index] = left[index].wrapping_add(left_key);
            right[index] = right[index].wrapping_add(right_key);
        }
    }
    (left, right)
}

/// The error function in double precision.
///
/// Below 1.5 the Maclaurin series with the exponential factored out
/// converges quickly and has no cancellation; above it the complementary
/// error function's continued fraction is the stable form, and `1 - erfc` is
/// exact enough there because `erfc` is small.
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let magnitude = x.abs();
    if magnitude < 1.5 {
        // erf(x) = (2x/sqrt(pi)) e^{-x^2} sum_n (2x^2)^n / (1*3*...*(2n+1))
        let mut term = 1.0f64;
        let mut total = 1.0f64;
        let mut n = 0u32;
        loop {
            term *= (2.0 * magnitude * magnitude) / (2.0 * f64::from(n) + 3.0);
            total += term;
            n += 1;
            if term <= 1e-18 * total || n > 400 {
                break;
            }
        }
        sign * 2.0 / std::f64::consts::PI.sqrt()
            * magnitude
            * (-magnitude * magnitude).exp()
            * total
    } else {
        sign * (1.0 - erfc_continued_fraction(magnitude))
    }
}

/// The complementary error function through Laplace's continued fraction.
///
/// `erfc(x) = e^{-x^2}/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))`
fn erfc_continued_fraction(x: f64) -> f64 {
    const LEVELS: usize = 300;
    let mut tail = x;
    for level in (1..LEVELS).rev() {
        tail = x + (0.5 * level as f64) / tail;
    }
    (-x * x).exp() / std::f64::consts::PI.sqrt() / tail
}

/// The inverse error function in double precision.
///
/// Winitzki's approximation is the starting point and Newton's method on
/// `erf` finishes the job; the iteration is quadratic, and the values that
/// matter here -- close to one, where the inverse reaches four -- need a
/// handful of steps.
fn erfinv_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let magnitude = x.abs().min(1.0 - f64::EPSILON / 2.0);
    // Winitzki's approximation: sign * sqrt(sqrt(first^2 - ln_term/a) - first).
    let a = 0.147f64;
    let log_term = (1.0 - magnitude * magnitude).ln();
    let first = 2.0 / (std::f64::consts::PI * a) + log_term / 2.0;
    let mut guess = sign * ((first * first - log_term / a).sqrt() - first).sqrt();
    let scale = 2.0 / std::f64::consts::PI.sqrt();
    for _ in 0..12 {
        let error = erf_f64(guess) - x;
        let step = error / (scale * (-guess * guess).exp());
        guess -= step;
        if step.abs() < 1e-17 {
            break;
        }
    }
    guess
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream's noise for one frame and seed 42.
    ///
    /// Generated by `tools/oracle/ace_music/reference_sampler.py --emit`.
    const NOISE_F32: [u32; 128] = [
        0x40268ee1, 0xbf363cac, 0x40426cf0, 0x3ed4c9bd, 0xbf67f994, 0xbe7e0aba, 0xbe8635a1,
        0xbf608870, 0x3f836905, 0x3fe22436, 0x3d77ed32, 0x3e994224, 0x3fca2114, 0xbe2ac560,
        0x3ee421b3, 0x3e75abcd, 0x3ff6f442, 0xbf9abcba, 0xbf3a183c, 0x3ebbb150, 0x3f66cc21,
        0x3efc8548, 0xbfcae0ea, 0xbee84362, 0xbf224e0e, 0x3f0d7254, 0xbf143171, 0x3f476b9f,
        0xbf82db9f, 0x3e809f0a, 0x3f32443d, 0xbf9a0ebe, 0xbdeff501, 0xbf11faac, 0xbc5a54e2,
        0xc0406469, 0x3e5060cb, 0xc008ae66, 0x3ea53b7f, 0xbfd650b5, 0xbd09a4e6, 0x3f862d38,
        0xbf9b12db, 0xbf6ee294, 0xbe20a81d, 0xbefbed9d, 0xbfac9b8e, 0xbdd67959, 0xbf886427,
        0xbf499681, 0x3f60288c, 0x3d7b8982, 0x3edd08b7, 0xbfcbd0ac, 0xc00583c1, 0x3defb4e3,
        0xbf6a06e1, 0x3f38fbf4, 0xbf9ca3af, 0x3d6b14be, 0xbeb8bab7, 0x3f2e45d8, 0x3f14afe8,
        0xbe60d99e, 0x3d36e7c8, 0xbf0b5657, 0x3f3b5b73, 0xbf211fa8, 0x3e74173f, 0xbf911edf,
        0x3f3e00be, 0x3f7bbf08, 0x3f5441a7, 0x3f92c110, 0x3f9fbac3, 0xbed71db2, 0x3ddf0ffe,
        0x3fb26311, 0xbfe15a79, 0xbf56f76b, 0x3f0b6566, 0x3ea28128, 0xbd5b7be1, 0xbd206794,
        0xc00855da, 0xbfa2dd29, 0xc01ac24d, 0x3f9dc74e, 0xbf3cb1f2, 0x3ef24442, 0xbf9aa815,
        0x3f12a45b, 0xbf153f17, 0xbf63467c, 0x3e4b3364, 0xbf6f4743, 0xbf843a63, 0x3f8faa5e,
        0x3f2b24bc, 0x3d8970ca, 0x3f06bb32, 0xc031071c, 0x3eac558e, 0x3ef7037a, 0x3f556b1b,
        0xbeece0fc, 0xbfa27df6, 0x3ee47515, 0x3f1504bc, 0xbf28446e, 0x3fa922f7, 0xc00c1316,
        0xbe961493, 0xc000b162, 0xbec5992b, 0xbfd0d1bb, 0xbe4d3d6a, 0x3fbb56c0, 0x3f052cb1,
        0xbf1b9fb8, 0xbf418051, 0xbf8d9892, 0x3dbb7825, 0xbe3d5364, 0x3fb37ebd, 0xbf2d89f3,
        0xbb9436f6, 0xbef0748d,
    ];

    #[test]
    fn the_noise_matches_the_reference() {
        let noise = seeded_noise(1, 42);
        assert_eq!(noise.len(), NOISE_F32.len());
        let mut worst = 0i32;
        for (index, (value, expected)) in noise.iter().zip(NOISE_F32.iter()).enumerate() {
            let difference = (f32::from_bits(*expected) - *value).abs();
            let ulps =
                (difference / value.abs().max(f32::MIN_POSITIVE) / f32::EPSILON).round() as i32;
            worst = worst.max(ulps);
            assert!(
                ulps <= 1,
                "the noise differs from the reference at {index}: {value} against {:}",
                f32::from_bits(*expected)
            );
        }
        assert!(worst <= 1, "the noise differs by {worst} float32 steps");
    }

    #[test]
    fn the_noise_has_the_release_s_shape() {
        // The gate above is the exact one; this one only says the draw is a
        // normal sample and not, say, a uniform one. Thirty-two frames are
        // 4096 values, so the mean's standard error is 0.016 and the
        // variance's is 0.022.
        let noise = seeded_noise(32, 7);
        assert_eq!(noise.len(), 32 * LATENT_CHANNELS);
        let mean = noise.iter().map(|value| f64::from(*value)).sum::<f64>() / noise.len() as f64;
        assert!(mean.abs() < 0.05, "the noise's mean is {mean}");
        let variance = noise
            .iter()
            .map(|value| {
                let centred = f64::from(*value) - mean;
                centred * centred
            })
            .sum::<f64>()
            / noise.len() as f64;
        assert!(
            (variance - 1.0).abs() < 0.1,
            "the noise's variance is {variance}"
        );
    }

    #[test]
    fn the_inverse_error_function_inverts_the_error_function() {
        for value in [0.0, 0.001, 0.1, 0.5, 0.9, 0.99, 0.999, -0.25] {
            let inverse = erfinv_f64(value);
            assert!(
                (erf_f64(inverse) - value).abs() < 1e-12,
                "erfinv({value}) = {inverse} does not invert"
            );
        }
    }
}
