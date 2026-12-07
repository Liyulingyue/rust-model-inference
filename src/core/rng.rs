//! PyTorch-parity random numbers.
//!
//! `TorchMt19937` reproduces the CPU random stream of PyTorch's `mt19937`
//! generator, so a model that PyTorch samples can be replayed draw for draw:
//! the uniform draws, the Box-Muller normals and the exponential draws that
//! `torch.multinomial` makes internally all come out of the same 32-bit word
//! sequence.
//!
//! The draw widths are part of the contract, not a detail: an f32 draw
//! consumes **one** word and an f64 draw **two** (`random64`), exactly as
//! ATen's `uniform_real_distribution` does. A reference trajectory is one
//! stream, so the width and the number of draws per call site are
//! load-bearing -- swapping an f64 draw for an f32 one shifts every later
//! draw in the stream.

const MT_N: usize = 624;
const MT_M: usize = 397;
const MT_MATRIX_A: u32 = 0x9908_b0df;
const MT_UPPER_MASK: u32 = 0x8000_0000;
const MT_LOWER_MASK: u32 = 0x7fff_ffff;

pub(crate) struct TorchMt19937 {
    state: [u32; MT_N],
    left: usize,
    next: usize,
    has_next_gauss: bool,
    next_gauss: f64,
}

impl TorchMt19937 {
    pub(crate) fn new(seed: u64) -> Self {
        let mut state = [0; MT_N];
        state[0] = seed as u32;
        for index in 1..MT_N {
            let previous = state[index - 1];
            state[index] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        Self {
            state,
            left: 1,
            next: 0,
            has_next_gauss: false,
            next_gauss: 0.0,
        }
    }

    fn twist(u: u32, v: u32) -> u32 {
        (((u & MT_UPPER_MASK) | (v & MT_LOWER_MASK)) >> 1)
            ^ if v & 1 == 0 { 0 } else { MT_MATRIX_A }
    }

    fn next_state(&mut self) {
        self.left = MT_N;
        self.next = 0;
        for index in 0..MT_N - MT_M {
            self.state[index] =
                self.state[index + MT_M] ^ Self::twist(self.state[index], self.state[index + 1]);
        }
        for index in MT_N - MT_M..MT_N - 1 {
            self.state[index] = self.state[index + MT_M - MT_N]
                ^ Self::twist(self.state[index], self.state[index + 1]);
        }
        self.state[MT_N - 1] =
            self.state[MT_M - 1] ^ Self::twist(self.state[MT_N - 1], self.state[0]);
    }

    fn rand_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut value = self.state[self.next];
        self.next += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    fn rand_u64(&mut self) -> u64 {
        (u64::from(self.rand_u32()) << 32) | u64::from(self.rand_u32())
    }

    fn uniform_f32(value: u32) -> f32 {
        (value & 0x00ff_ffff) as f32 * (1.0f32 / (1u32 << 24) as f32)
    }

    fn uniform_f64(value: u64) -> f64 {
        (value & ((1u64 << 53) - 1)) as f64 * (1.0f64 / (1u64 << 53) as f64)
    }

    /// Uniform draw in PyTorch's `float32` shape: one 32-bit word.
    ///
    /// Used by the `torch.rand` calls the reference samplers make.
    pub(crate) fn sample_uniform_f32(&mut self) -> f32 {
        Self::uniform_f32(self.rand_u32())
    }

    /// Uniform draw in PyTorch's `float64` shape: two 32-bit words.
    ///
    /// Used by the exponential draws `torch.multinomial` makes internally.
    pub(crate) fn sample_uniform_f64(&mut self) -> f64 {
        Self::uniform_f64(self.rand_u64())
    }

    fn normal_double(&mut self) -> f64 {
        if self.has_next_gauss {
            self.has_next_gauss = false;
            return self.next_gauss;
        }
        let u1 = self.sample_uniform_f64();
        let u2 = self.sample_uniform_f64();
        let radius = (-2.0 * (-u2).ln_1p()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u1;
        self.next_gauss = radius * theta.sin();
        self.has_next_gauss = true;
        radius * theta.cos()
    }

    fn normal_fill_16(values: &mut [f32], f32_angle: bool) {
        debug_assert_eq!(values.len(), 16);
        for index in 0..8 {
            let u1 = 1.0 - values[index];
            let u2 = values[index + 8];
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = if f32_angle {
                (2.0 * std::f32::consts::PI) * u2
            } else {
                (2.0 * std::f64::consts::PI * f64::from(u2)) as f32
            };
            let (sine, cosine) = theta.sin_cos();
            values[index] = radius * cosine;
            values[index + 8] = radius * sine;
        }
    }

    pub(crate) fn fill_normal(&mut self, output: &mut [f32]) {
        self.fill_normal_impl(output, false);
    }

    pub(crate) fn fill_normal_torch_cpu(&mut self, output: &mut [f32]) {
        // ATen's AVX2 kernel rounds 2*pi before multiplication.
        #[cfg(target_arch = "x86_64")]
        let f32_angle = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let f32_angle = false;
        self.fill_normal_impl(output, f32_angle);
    }

    /// stable-diffusion.cpp's CPU RNG rounds 2*pi to F32 before multiplication.
    pub(crate) fn fill_normal_sd_cpp(&mut self, output: &mut [f32]) {
        self.fill_normal_impl(output, true);
    }

    fn fill_normal_impl(&mut self, output: &mut [f32], f32_angle: bool) {
        if output.len() < 16 {
            for value in output {
                *value = self.normal_double() as f32;
            }
            return;
        }

        for value in output.iter_mut() {
            *value = self.sample_uniform_f32();
        }
        for start in (0..output.len() - 15).step_by(16) {
            Self::normal_fill_16(&mut output[start..start + 16], f32_angle);
        }
        if output.len() % 16 != 0 {
            let tail = output.len() - 16;
            for value in &mut output[tail..] {
                *value = self.sample_uniform_f32();
            }
            Self::normal_fill_16(&mut output[tail..], f32_angle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_seed_42_20_bits() -> Vec<u32> {
        vec![
            0x3ff6_a52a,
            0x3fbe_5f53,
            0x3f66_9567,
            0xc006_c0db,
            0xbf42_14e2,
            0x3f8a_0650,
            0x3f4d_0143,
            0x3fd7_1e93,
            0x3eb6_3345,
            0xbf2f_c686,
            0xbefc_9934,
            0x3e77_4894,
            0xbe6d_2eed,
            0x3d2b_0c00,
            0xbe80_ce79,
            0x3f5c_1fb0,
            0xbe9e_9482,
            0xbeca_9a91,
            0x3f4d_ac3c,
            0xbf1f_20e0,
        ]
    }

    #[test]
    fn sd_cpp_cpu_rng_matches_pinned_seed_42() {
        let mut values = [0.; 2048];
        TorchMt19937::new(42).fill_normal_sd_cpp(&mut values);
        assert_eq!(
            values[..16].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [
                0x3ff6a52a, 0x3fbe5f53, 0x3f669567, 0xc006c0db, 0x3f2dacd5, 0xbf9e0591, 0xbd306787,
                0xbfcd65ba, 0xbf408bf0, 0x3fd3095b, 0xbec8f2f6, 0xbfb3a967, 0xbf3a566d, 0xbf0f36d1,
                0xbf44d2a1, 0x3f432f9f,
            ]
        );
    }

    #[test]
    fn torch_mt19937_recomputes_the_final_sixteen_values() {
        let mut values = vec![0.0; 20];
        TorchMt19937::new(42).fill_normal(&mut values);
        let expected = expected_seed_42_20_bits();
        // The MT19937 stream itself is integer arithmetic and would have to
        // match exactly, but the values here have been through the normal
        // transform, which runs `ln`, `sqrt` and `sin_cos`: those last bits
        // are the platform's libm, not ours. The pinned list came from
        // aarch64; glibc on x86_64 lands 1-4 ulp away on about a fifth of
        // them. Torch's own CPU transform differs across platforms for the
        // same reason, so exactness here would pin the C library rather than
        // the generator.
        for (index, (value, bits)) in values.iter().zip(&expected).enumerate() {
            let expected = f32::from_bits(*bits);
            let relative = ((value - expected) / expected.abs().max(1e-30)).abs();
            assert!(
                relative < 1e-6,
                "value {index}: {value} vs {expected} (relative {relative:e})"
            );
        }
    }

    #[test]
    fn torch_mt19937_uses_the_double_fallback_for_short_vectors() {
        let mut values = vec![0.0; 5];
        TorchMt19937::new(42).fill_normal(&mut values);
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [
                0x3eac_62ae,
                0x3e03_e69d,
                0x3e70_16e7,
                0x3e6b_dc6c,
                0xbf8f_b9c2
            ]
        );
    }
}
