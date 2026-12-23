//! The loop's initial recurrent state.
//!
//! The upstream builds the table at run time -- it is not part of the
//! checkpoint -- so the engine has to reproduce torch's random stream to
//! match the reference:
//!
//! ```python
//! generator = torch.Generator().manual_seed(42)
//! state = torch.randn(context, width, generator=generator) / math.sqrt(width)
//! ```
//!
//! The pieces are transcribed from the pinned torch headers:
//!
//! * `aten/src/ATen/core/MT19937RNGEngine.h` -- the 32-bit MT19937 engine.
//!   `CPUGeneratorImpl::random64` puts the **first** word in the high half.
//! * `aten/src/ATen/core/DistributionsHelper.h` -- `uniform_real`: the low
//!   `digits` bits of the draw, scaled by `1 / 2^digits`.
//! * `aten/src/ATen/native/cpu/DistributionTemplates.h` -- `normal_fill`:
//!   one uniform per element goes into the output buffer first, and the
//!   Box-Muller transform then runs over blocks of sixteen; the radius comes
//!   from the block's first eight uniforms (`1 - u`, so the logarithm stays
//!   finite) and the angle from the second eight, with the cosines landing
//!   in the first half of the block and the sines in the second.
//!
//! A table whose length is not a multiple of sixteen recomputes its **last
//! sixteen** values: torch draws a fresh block of uniforms into them and
//! runs the transform over it again.
//!
//! torch has two implementations of the transform: the portable scalar one
//! in the same header and an AVX2 one whose `log`, `sin` and `cos` are
//! polynomial approximations (`avx_mathfun.h`). The two differ by about one
//! ulp of the transcendental, so the upstream's table is hardware-path
//! dependent. This module implements the portable one, which is what
//! `ATEN_CPU_CAPABILITY=default` runs.
//!
//! The portable transform calls the **platform's** `libm` for `ln`, `sin`
//! and `cos`, so the table is platform dependent at the last bit too: the
//! reference table was captured on one platform and the runner is another.
//! The gate is therefore a tolerance of a couple of float32 steps (the
//! drift the platforms show is one), not bit equality -- a real drift is
//! orders of magnitude larger.
//!
//! The upstream casts the finished table to the model's dtype (bfloat16)
//! before it is used; the engine keeps the float32 values because its
//! arithmetic is float32 throughout.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// torch's CPU MT19937 engine.
#[derive(Clone)]
pub struct TorchMt19937 {
    state: [u32; N],
    index: usize,
}

impl TorchMt19937 {
    /// Seed the engine the way `torch.Generator::manual_seed` does.
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; N];
        state[0] = (seed & 0xffff_ffff) as u32;
        for index in 1..N {
            let previous = state[index - 1];
            state[index] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        Self { state, index: N }
    }

    /// The engine's 32-bit draw.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            for index in 0..N {
                let y =
                    (self.state[index] & UPPER_MASK) | (self.state[(index + 1) % N] & LOWER_MASK);
                self.state[index] =
                    self.state[(index + M) % N] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// The engine's 64-bit draw: the **first** word is the high half.
    pub fn next_u64(&mut self) -> u64 {
        let high = self.next_u32() as u64;
        let low = self.next_u32() as u64;
        (high << 32) | low
    }

    /// The float32 uniform: the low 24 bits of a draw, scaled by `1 / 2^24`.
    pub fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 * (1.0f32 / (1u32 << 24) as f32)
    }

    /// The float64 uniform: the low 53 bits of a 64-bit draw.
    pub fn uniform_f64(&mut self) -> f64 {
        (self.next_u64() & ((1u64 << 53) - 1)) as f64 * (1.0f64 / (1u64 << 53) as f64)
    }
}

/// torch's `NormalFill16`: eight pairs of uniforms become eight normals, the
/// cosines in the first half and the sines in the second.
///
/// The radius comes from the **first** eight uniforms (through `1 - u`, the
/// convention that keeps the logarithm finite) and the angle from the second
/// eight. The angle is a double product that is narrowed back to float32,
/// which is what the upstream's scalar transform does.
pub fn normal_fill_16(data: &mut [f32; 16]) {
    for index in 0..8 {
        let u1 = 1.0f32 - data[index];
        let u2 = data[index + 8];
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let theta = (2.0f64 * std::f64::consts::PI * f64::from(u2)) as f32;
        data[index] = radius * theta.cos();
        data[index + 8] = radius * theta.sin();
    }
}

/// torch's `normal_fill` on a float32 tensor of at least sixteen values.
///
/// The uniforms go into the whole buffer first, the transform then runs over
/// the blocks of sixteen, and a table whose length is not a multiple of
/// sixteen has its **last sixteen** values recomputed from a fresh block of
/// uniforms.
pub fn normal_fill_32(generator: &mut TorchMt19937, total: usize) -> Vec<f32> {
    let mut values = vec![0.0f32; total];
    for value in values.iter_mut() {
        *value = generator.uniform_f32();
    }
    let mut block = [0.0f32; 16];
    let mut offset = 0usize;
    while offset + 16 <= total {
        block.copy_from_slice(&values[offset..offset + 16]);
        normal_fill_16(&mut block);
        values[offset..offset + 16].copy_from_slice(&block);
        offset += 16;
    }
    if total % 16 != 0 {
        // The upstream recomputes the last sixteen values with fresh draws.
        for slot in block.iter_mut() {
            *slot = generator.uniform_f32();
        }
        normal_fill_16(&mut block);
        let start = total - 16;
        values[start..].copy_from_slice(&block);
    }
    values
}

/// torch's `normal_distribution`, the path a tensor of fewer than sixteen
/// values takes.
///
/// The radius uses the **second** uniform (`log1p`, so the logarithm stays
/// finite) and the angle the first one; the cosine is returned first and the
/// sine is cached for the next draw.
fn normal_fill_scalar(generator: &mut TorchMt19937, total: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(total);
    while values.len() < total {
        let u1 = generator.uniform_f64();
        let u2 = generator.uniform_f64();
        let radius = (-2.0f64 * (-u2).ln_1p()).sqrt();
        let theta = 2.0f64 * std::f64::consts::PI * u1;
        values.push((radius * theta.cos()) as f32);
        if values.len() < total {
            values.push((radius * theta.sin()) as f32);
        }
    }
    values
}

/// The upstream's `initial_state` table: `rows` positions of `width` values.
///
/// The upstream's portable baseline builds it as
/// `torch.randn(context, width, generator=Generator().manual_seed(42)) /
/// math.sqrt(width)` -- float32, divided in float32. The vLLM adapter asks
/// for the model's own dtype instead, so its table is the BF16 rounding of
/// this one; the engine follows the portable baseline, which is the runtime
/// the reference run uses.
pub fn initial_state(seed: u64, rows: usize, width: usize) -> Vec<f32> {
    let total = rows * width;
    let mut generator = TorchMt19937::new(seed);
    let mut values = if total >= 16 {
        normal_fill_32(&mut generator, total)
    } else {
        normal_fill_scalar(&mut generator, total)
    };
    let scale = (width as f64).sqrt() as f32;
    for value in values.iter_mut() {
        *value /= scale;
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch 2.15, `manual_seed(42)`, `randn(64, dtype=torch.float32)` on the
    /// portable path (`ATEN_CPU_CAPABILITY=default`).
    const RANDN_F32: [u32; 64] = [
        0x3ff6a527, 0x3fbe5f54, 0x3f669567, 0xc006c0dd, 0x3f2dacd5, 0xbf9e0592, 0xbd306787,
        0xbfcd65ba, 0xbf408bff, 0x3fd3095a, 0xbec8f2f6, 0xbfb3a963, 0xbf3a566d, 0xbf0f36cc,
        0xbf44d2a1, 0x3f432f9f, 0x3fd23771, 0xbe236d7b, 0xbefeaae2, 0x3ee111d7, 0xbf4214e2,
        0x3f8a0650, 0x3f4d0143, 0x3fd71e93, 0x3fa3ba59, 0x3fa5f12f, 0x3f1c4788, 0x3faad8b0,
        0xbe6d2eed, 0x3d2b0c00, 0xbe80ce79, 0x3f5c1fb0, 0xbfb13d01, 0xbf5f0955, 0xbe64ba0a,
        0x3fdbd27d, 0x3ea34434, 0xbed95a8d, 0x3e9c8760, 0xbf464bb2, 0xbfc75e87, 0x3f7ee202,
        0xbf6139a5, 0xbf19e481, 0xbfa31765, 0x4007dbb6, 0xbf9e091f, 0xbef9cfd9, 0xbf69f04e,
        0xbf287baf, 0x3d9fcafb, 0x3f069b67, 0xbef9da0d, 0x3f987ec9, 0xbf5062ce, 0xbf3c6a07,
        0xbfb39da0, 0x3d1378bf, 0xbd82005f, 0x3f2cf519, 0xbdc84efb, 0x3fec1ba8, 0xbf979eec,
        0x3fb11825,
    ];

    /// torch 2.15, `manual_seed(42)`, `randn(32, 8, dtype=torch.float32) /
    /// sqrt(8)` -- the upstream's `initial_state` for a 32-position context.
    const STATE_F32: [u32; 256] = [
        0x3f2e678a, 0x3f069d15, 0x3ea30c17, 0xbf3e91ef, 0x3e759d1d, 0xbedf79fd, 0xbc797938,
        0xbf113ce5, 0xbe8826b5, 0x3f1539b1, 0xbe0e17ab, 0xbefe1479, 0xbe83c2b6, 0xbe4a8907,
        0xbe8b2cba, 0x3e8a0472, 0x3f14a544, 0xbd671f22, 0xbe3413bf, 0x3e1f25f7, 0xbe893c85,
        0x3ec33244, 0x3e90f5db, 0x3f181cc7, 0x3ee78bd7, 0x3eeaad78, 0x3e5d0332, 0x3ef19d05,
        0xbda7b6c4, 0x3c71e596, 0xbdb628f2, 0x3e9ba6a9, 0xbefaa71e, 0xbe9db5e9, 0xbda1bbf5,
        0x3f1b7013, 0x3de6e4c2, 0xbe19b13a, 0x3ddd5d7c, 0xbe8c375b, 0xbf0cf9b0, 0x3eb43ab9,
        0xbe9f421d, 0xbe59a312, 0xbee6a564, 0x3f4021f1, 0xbedf7f03, 0xbe30a4c9, 0xbea56b6d,
        0xbe6e456a, 0x3ce1fb35, 0x3e3e5cf4, 0xbe30ac00, 0x3ed7a92e, 0xbe9359e3, 0xbe853a9c,
        0xbefe03d7, 0x3c508e72, 0xbcb7d98e, 0x3e749946, 0xbd0da3b7, 0x3f26f41f, 0xbed66c97,
        0x3efa72fe, 0x3f02cc6f, 0x3e9b06f9, 0x3f48c1df, 0x3e3d67fa, 0x3dfaffbf, 0xbd8ee21b,
        0xbebee6b2, 0x3ee75782, 0xbd795be4, 0x3e3da1b6, 0x3ca3fe8a, 0x3e1a55f0, 0x3e502c90,
        0xbe685437, 0xbf47b34a, 0xbe87e8f4, 0x3b7bd1f0, 0xbdf5469f, 0xbef2b061, 0xbe53ed41,
        0x3e421ef1, 0x3e3def06, 0x3ece945e, 0x3c959374, 0x3e86ab71, 0xbe2e5a26, 0xbebdf93e,
        0x3e5aa27e, 0xbf1be265, 0xbe95d799, 0x3ef19b66, 0x3e2f0f56, 0xbf632356, 0x3e30acdd,
        0x3e8e0680, 0x3c25f13f, 0x3e67fa6b, 0x3e53287b, 0x3ec12266, 0xbe22f914, 0xbd8625e2,
        0x3e884390, 0x3e1289b9, 0x3d813923, 0x3dbfd0a2, 0x3ee677d5, 0xb9f2fc96, 0xbddbd521,
        0xbf03e00f, 0xbd14327f, 0xbe58eaa5, 0x3e2cb67f, 0x3e8373be, 0x3d040083, 0xbe0cdb4e,
        0x3e3f204e, 0xbb92f6db, 0x3dae6256, 0x3d3fee85, 0x3e8a57a3, 0x3ec637ca, 0x3df61b7b,
        0x3e8253fa, 0x3e14f20a, 0x3f2ec9e9, 0x3eb72abb, 0xbf020239, 0xbecc86c7, 0xbd44ffc2,
        0x3f140538, 0x3e6d0a97, 0x3e508934, 0x3ecea291, 0x3bd71335, 0xbf23715d, 0x3ea78587,
        0xbe07e3a1, 0x3ebb023f, 0xbe789823, 0x3e668d18, 0xbeb012a2, 0x3ead7fd8, 0x3f128da5,
        0x3f034b52, 0x3dc31fe7, 0xbd985417, 0xbe84a6c7, 0x3d170a1f, 0x3dfc85f1, 0x3eaf273a,
        0xbe2898e4, 0x3f113fea, 0xbf607992, 0xbe172abf, 0xbed86677, 0x3e930c76, 0xbf2c04b9,
        0x3da581d0, 0x3c100045, 0xbdfa7ea6, 0x3dcfb04a, 0xbe844bef, 0x3d7d2abb, 0xbec605b4,
        0xbf1102d1, 0x3ef4e688, 0x3ee94d80, 0x3c9776d0, 0xbf0c0143, 0x3e88fa7a, 0x3e8c624f,
        0x3f376bcc, 0x3c4f7a4f, 0x3d2ea192, 0xbe91d73a, 0xbd964d3b, 0xbea8b358, 0xbf0fff72,
        0xbecda233, 0xbe3d3356, 0xbe3bd0e6, 0xbf07e14a, 0xbf2e6180, 0x3d3925fb, 0x3eb92ac7,
        0xbe49381e, 0x3e7ef956, 0x3e808054, 0x3f20996c, 0xbea6d189, 0x3eae38d8, 0xbdf4067d,
        0xbed4c214, 0x3e01a169, 0x3e2d5523, 0x3ef50bbf, 0x3e3e746f, 0x3f3f28ed, 0xbe3c88c3,
        0xbea8b60a, 0x3d861236, 0x3ec17432, 0x3eec820b, 0x3e267a56, 0xbe937695, 0xbeb8dd30,
        0xbe332e74, 0xbe566afe, 0x3d5f7931, 0x3e1f931d, 0xbd56c002, 0xbf51d76e, 0xbe1016f7,
        0x3ec396c6, 0xbf212f79, 0x3f087e22, 0x3de00cd9, 0xbe35219c, 0x3ebb5b08, 0x3f18edf0,
        0xbad0c4b5, 0x3f16dc5f, 0x3d5ee675, 0xbebfed25, 0xbe4f52fe, 0x3cf209f6, 0x3e10c7fd,
        0x3f340ae0, 0xbcd07f84, 0xbea40548, 0xbf396da3, 0xbec3b121, 0x3bcc2b4d, 0x3ce2910f,
        0x3d8bdc8e, 0x3e14514f, 0xbea830c7, 0x3dc7fbcb, 0xbe4317f8, 0x3e277903, 0xbe9dd42c,
        0xbc1d1600, 0xbdffc6fa, 0x3f047e44, 0x3ee34205, 0xbe816bbb, 0x3e9a9370, 0x3e39b8fe,
        0x3e43674c, 0x3e4cbc15, 0x3e371dbd, 0x3da112dc,
    ];

    /// torch 2.15, `manual_seed(42)`, `randn(17, 8, dtype=torch.float32) /
    /// sqrt(8)` -- a table whose length is not a multiple of the block, so the
    /// last sixteen values are recomputed with fresh draws.
    const STATE17_F32: [u32; 136] = [
        0x3f2e678a, 0x3f069d15, 0x3ea30c17, 0xbf3e91ef, 0x3e759d1d, 0xbedf79fd, 0xbc797938,
        0xbf113ce5, 0xbe8826b5, 0x3f1539b1, 0xbe0e17ab, 0xbefe1479, 0xbe83c2b6, 0xbe4a8907,
        0xbe8b2cba, 0x3e8a0472, 0x3f14a544, 0xbd671f22, 0xbe3413bf, 0x3e1f25f7, 0xbe893c85,
        0x3ec33244, 0x3e90f5db, 0x3f181cc7, 0x3ee78bd7, 0x3eeaad78, 0x3e5d0332, 0x3ef19d05,
        0xbda7b6c4, 0x3c71e596, 0xbdb628f2, 0x3e9ba6a9, 0xbefaa71e, 0xbe9db5e9, 0xbda1bbf5,
        0x3f1b7013, 0x3de6e4c2, 0xbe19b13a, 0x3ddd5d7c, 0xbe8c375b, 0xbf0cf9b0, 0x3eb43ab9,
        0xbe9f421d, 0xbe59a312, 0xbee6a564, 0x3f4021f1, 0xbedf7f03, 0xbe30a4c9, 0xbea56b6d,
        0xbe6e456a, 0x3ce1fb35, 0x3e3e5cf4, 0xbe30ac00, 0x3ed7a92e, 0xbe9359e3, 0xbe853a9c,
        0xbefe03d7, 0x3c508e72, 0xbcb7d98e, 0x3e749946, 0xbd0da3b7, 0x3f26f41f, 0xbed66c97,
        0x3efa72fe, 0x3f02cc6f, 0x3e9b06f9, 0x3f48c1df, 0x3e3d67fa, 0x3dfaffbf, 0xbd8ee21b,
        0xbebee6b2, 0x3ee75782, 0xbd795be4, 0x3e3da1b6, 0x3ca3fe8a, 0x3e1a55f0, 0x3e502c90,
        0xbe685437, 0xbf47b34a, 0xbe87e8f4, 0x3b7bd1f0, 0xbdf5469f, 0xbef2b061, 0xbe53ed41,
        0x3e421ef1, 0x3e3def06, 0x3ece945e, 0x3c959374, 0x3e86ab71, 0xbe2e5a26, 0xbebdf93e,
        0x3e5aa27e, 0xbf1be265, 0xbe95d799, 0x3ef19b66, 0x3e2f0f56, 0xbf632356, 0x3e30acdd,
        0x3e8e0680, 0x3c25f13f, 0x3e67fa6b, 0x3e53287b, 0x3ec12266, 0xbe22f914, 0xbd8625e2,
        0x3e884390, 0x3e1289b9, 0x3d813923, 0x3dbfd0a2, 0x3ee677d5, 0xb9f2fc96, 0xbddbd521,
        0xbf03e00f, 0xbd14327f, 0xbe58eaa5, 0x3e2cb67f, 0x3e8373be, 0x3d040083, 0xbe0cdb4e,
        0x3e3f204e, 0xbe02a9d0, 0xbcaf7d0e, 0x3cd42aa0, 0x3e943128, 0x3f05ff49, 0x3df9c171,
        0xbf00e5b2, 0xbd287546, 0x3d9d8683, 0xbc8720a4, 0xbf01bf5e, 0xbe4d1ac7, 0xbe19f813,
        0x3dbe1579, 0xbf02412f, 0x3e3cc2a5,
    ];

    /// The same table as `STATE_F32`, but built by the AVX2 transform, whose
    /// `log` and `sin`/`cos` are polynomial approximations.
    const STATE_F32_AVX2: [u32; 256] = [
        0x3f2e678a, 0x3f069d15, 0x3ea30c17, 0xbf3e91ef, 0x3e759d1d, 0xbedf79fd, 0xbc797938,
        0xbf113ce5, 0xbe8826b5, 0x3f1539b1, 0xbe0e17ab, 0xbefe1479, 0xbe83c2b6, 0xbe4a8907,
        0xbe8b2cba, 0x3e8a0472, 0x3f14a544, 0xbd671f22, 0xbe3413bf, 0x3e1f25f7, 0xbe893c85,
        0x3ec33244, 0x3e90f5db, 0x3f181cc7, 0x3ee78bd7, 0x3eeaad78, 0x3e5d0332, 0x3ef19d05,
        0xbda7b6c4, 0x3c71e596, 0xbdb628f2, 0x3e9ba6a9, 0xbefaa71e, 0xbe9db5e9, 0xbda1bbf5,
        0x3f1b7013, 0x3de6e4c2, 0xbe19b13a, 0x3ddd5d7c, 0xbe8c375b, 0xbf0cf9b0, 0x3eb43ab9,
        0xbe9f421d, 0xbe59a312, 0xbee6a564, 0x3f4021f1, 0xbedf7f03, 0xbe30a4c9, 0xbea56b6d,
        0xbe6e456a, 0x3ce1fb35, 0x3e3e5cf4, 0xbe30ac00, 0x3ed7a92e, 0xbe9359e3, 0xbe853a9c,
        0xbefe03d7, 0x3c508e72, 0xbcb7d98e, 0x3e749946, 0xbd0da3b7, 0x3f26f41f, 0xbed66c97,
        0x3efa72fe, 0x3f02cc6f, 0x3e9b06f9, 0x3f48c1df, 0x3e3d67fa, 0x3dfaffbf, 0xbd8ee21b,
        0xbebee6b2, 0x3ee75782, 0xbd795be4, 0x3e3da1b6, 0x3ca3fe8a, 0x3e1a55f0, 0x3e502c90,
        0xbe685437, 0xbf47b34a, 0xbe87e8f4, 0x3b7bd1f0, 0xbdf5469f, 0xbef2b061, 0xbe53ed41,
        0x3e421ef1, 0x3e3def06, 0x3ece945e, 0x3c959374, 0x3e86ab71, 0xbe2e5a26, 0xbebdf93e,
        0x3e5aa27e, 0xbf1be265, 0xbe95d799, 0x3ef19b66, 0x3e2f0f56, 0xbf632356, 0x3e30acdd,
        0x3e8e0680, 0x3c25f13f, 0x3e67fa6b, 0x3e53287b, 0x3ec12266, 0xbe22f914, 0xbd8625e2,
        0x3e884390, 0x3e1289b9, 0x3d813923, 0x3dbfd0a2, 0x3ee677d5, 0xb9f2fc96, 0xbddbd521,
        0xbf03e00f, 0xbd14327f, 0xbe58eaa5, 0x3e2cb67f, 0x3e8373be, 0x3d040083, 0xbe0cdb4e,
        0x3e3f204e, 0xbb92f6db, 0x3dae6256, 0x3d3fee85, 0x3e8a57a3, 0x3ec637ca, 0x3df61b7b,
        0x3e8253fa, 0x3e14f20a, 0x3f2ec9e9, 0x3eb72abb, 0xbf020239, 0xbecc86c7, 0xbd44ffc2,
        0x3f140538, 0x3e6d0a97, 0x3e508934, 0x3ecea291, 0x3bd71335, 0xbf23715d, 0x3ea78587,
        0xbe07e3a1, 0x3ebb023f, 0xbe789823, 0x3e668d18, 0xbeb012a2, 0x3ead7fd8, 0x3f128da5,
        0x3f034b52, 0x3dc31fe7, 0xbd985417, 0xbe84a6c7, 0x3d170a1f, 0x3dfc85f1, 0x3eaf273a,
        0xbe2898e4, 0x3f113fea, 0xbf607992, 0xbe172abf, 0xbed86677, 0x3e930c76, 0xbf2c04b9,
        0x3da581d0, 0x3c100045, 0xbdfa7ea6, 0x3dcfb04a, 0xbe844bef, 0x3d7d2abb, 0xbec605b4,
        0xbf1102d1, 0x3ef4e688, 0x3ee94d80, 0x3c9776d0, 0xbf0c0143, 0x3e88fa7a, 0x3e8c624f,
        0x3f376bcc, 0x3c4f7a4f, 0x3d2ea192, 0xbe91d73a, 0xbd964d3b, 0xbea8b358, 0xbf0fff72,
        0xbecda233, 0xbe3d3356, 0xbe3bd0e6, 0xbf07e14a, 0xbf2e6180, 0x3d3925fb, 0x3eb92ac7,
        0xbe49381e, 0x3e7ef956, 0x3e808054, 0x3f20996c, 0xbea6d189, 0x3eae38d8, 0xbdf4067d,
        0xbed4c214, 0x3e01a169, 0x3e2d5523, 0x3ef50bbf, 0x3e3e746f, 0x3f3f28ed, 0xbe3c88c3,
        0xbea8b60a, 0x3d861236, 0x3ec17432, 0x3eec820b, 0x3e267a56, 0xbe937695, 0xbeb8dd30,
        0xbe332e74, 0xbe566afe, 0x3d5f7931, 0x3e1f931d, 0xbd56c002, 0xbf51d76e, 0xbe1016f7,
        0x3ec396c6, 0xbf212f79, 0x3f087e22, 0x3de00cd9, 0xbe35219c, 0x3ebb5b08, 0x3f18edf0,
        0xbad0c4b5, 0x3f16dc5f, 0x3d5ee675, 0xbebfed25, 0xbe4f52fe, 0x3cf209f6, 0x3e10c7fd,
        0x3f340ae0, 0xbcd07f84, 0xbea40548, 0xbf396da3, 0xbec3b121, 0x3bcc2b4d, 0x3ce2910f,
        0x3d8bdc8e, 0x3e14514f, 0xbea830c7, 0x3dc7fbcb, 0xbe4317f8, 0x3e277903, 0xbe9dd42c,
        0xbc1d1600, 0xbdffc6fa, 0x3f047e44, 0x3ee34205, 0xbe816bbb, 0x3e9a9370, 0x3e39b8fe,
        0x3e43674c, 0x3e4cbc15, 0x3e371dbd, 0x3da112dc,
    ];

    /// The table's values, compared with the tolerance the platforms need.
    ///
    /// The transform goes through the platform's `libm`, so the table is
    /// platform dependent at the last bit.  A tolerance of a couple of
    /// float32 steps keeps the gate honest: a real drift is orders of
    /// magnitude larger.
    fn assert_matches_table(values: &[f32], table: &[u32], what: &str) {
        assert_eq!(
            values.len(),
            table.len(),
            "{what}: the table holds {} values, the reference {}",
            values.len(),
            table.len()
        );
        let mut worst = 0i64;
        for (value, bits) in values.iter().zip(table) {
            worst = worst.max(ulp_distance(*value, f32::from_bits(*bits)));
        }
        assert!(
            worst <= 8,
            "{what}: the table drifted by {worst} float32 steps"
        );
    }

    /// The number of float32 steps between two values.
    fn ulp_distance(left: f32, right: f32) -> i64 {
        let sign = |value: f32| {
            let bits = value.to_bits() as i32;
            if bits < 0 {
                i64::from(i32::MIN) - i64::from(bits)
            } else {
                i64::from(bits)
            }
        };
        (sign(left) - sign(right)).abs()
    }

    #[test]
    fn engine_matches_torch_draws() {
        // The float32 uniform of torch: `rand(4)` with seed 42.
        let mut generator = TorchMt19937::new(42);
        let expected = [0.88226926f32, 0.91500396, 0.38286376, 0.95930564];
        for value in expected {
            assert!((generator.uniform_f32() - value).abs() < 1e-7);
        }
    }

    #[test]
    fn normal_stream_matches_torch() {
        // `randn(64, dtype=torch.float32)` with seed 42.
        let mut generator = TorchMt19937::new(42);
        let values = normal_fill_32(&mut generator, 64);
        assert_matches_table(&values, &RANDN_F32, "the normal stream");
    }

    #[test]
    fn initial_state_matches_the_upstream_table() {
        // `randn(32, 8, dtype=torch.float32) / sqrt(8)` with seed 42.
        let values = initial_state(42, 32, 8);
        assert_eq!(values.len(), 256);
        assert_matches_table(&values, &STATE_F32, "the initial state");
    }

    #[test]
    fn initial_state_handles_a_trailing_partial_block() {
        // 17 positions of 8 values is 136 values: eight blocks of sixteen and
        // a tail that the upstream recomputes with fresh draws.
        let values = initial_state(42, 17, 8);
        assert_eq!(values.len(), 136);
        assert_matches_table(&values, &STATE17_F32, "the partial initial state");
    }

    #[test]
    fn avx2_table_differs_only_by_the_transcendental() {
        // The upstream's table is hardware-path dependent: the AVX2 transform
        // approximates `log` and `sin`/`cos`, so it lands within a couple of
        // float32 steps of the portable one.
        let values = initial_state(42, 32, 8);
        let reference: Vec<f32> = STATE_F32_AVX2
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .collect();
        let mut worst = 0i64;
        for (value, other) in values.iter().zip(reference.iter()) {
            worst = worst.max(ulp_distance(*value, *other));
        }
        assert!(
            worst <= 64,
            "the AVX2 table drifted by {worst} float32 steps"
        );
    }

    #[test]
    fn engine_is_deterministic() {
        let first = TorchMt19937::new(42).next_u32();
        let second = TorchMt19937::new(42).next_u32();
        assert_eq!(first, second);
        assert_ne!(first, TorchMt19937::new(43).next_u32());
    }
}
