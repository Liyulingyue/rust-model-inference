//! Runtime CPU capability probes.
//!
//! Why not `std::arch::is_aarch64_feature_detected!`: that macro expands to
//! `true` when the feature is already enabled at compile time (the std docs
//! say so), and the two half-precision assembly blocks in [`crate::ops::dot`]
//! can only be *assembled* with those features turned on:
//!
//! | assembly | compile-time flag | hardware it needs |
//! |---|---|---|
//! | `fmla v.8h` (`dot_f16_half_neon`) | `+fp16` (LLVM `fullfp16`) | FEAT_ASIMDHP |
//! | `fmlal v.4s, v.4h` (`dot_f16_neon`) | `+fhm` (LLVM `fp16fml`) | FEAT_ASIMDFHM |
//!
//! A consumer that wants the crate to build therefore has to pass
//! `-C target-feature=+fp16`, and that turns the runtime probe into a
//! constant `true`. On a CPU without half-precision arithmetic -- a Kirin
//! 970's Cortex-A53/A72, for instance -- the first `fmla` is then a SIGILL.
//! The guard that was supposed to prevent exactly that was short-circuited
//! by the very flag the consumer had to pass to make the crate compile.
//!
//! So this module asks the hardware instead: `AT_HWCAP` (Linux, Android),
//! `sysctlbyname` (macOS) and `std`'s own probe (the rest) say what the CPU
//! actually has, and no compile-time option can change that.
//!
//! The conversions are *not* in this list: `vcvt` (`fcvt`/`fcvtl` between f16
//! and f32) is ARMv8-A baseline -- A64's floating-point conversion set covers
//! half precision, and stdarch's aarch64 `vcvt_f32_f16` only claims `neon`.
//! The paths that use them ([`crate::ops::float`],
//! [`crate::ops::activation::gelu`], [`crate::ops::kernel::f16`]) therefore
//! need no FP16 gate.

use std::sync::OnceLock;

/// `AT_HWCAP`'s `fphp` bit: FEAT_FP16 (half precision).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_FPHP: u64 = 1 << 9;
/// `AT_HWCAP`'s `asimdhp` bit: FEAT_ASIMDHP (vector half-precision arithmetic).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_ASIMDHP: u64 = 1 << 10;
/// `AT_HWCAP`'s `asimdfhm` bit: FEAT_ASIMDFHM (half-precision multiply-add).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_ASIMDFHM: u64 = 1 << 23;

/// What this machine can do with half precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fp16Caps {
    /// FEAT_FP16: half-precision conversion and scalar arithmetic.
    pub fp16: bool,
    /// FEAT_ASIMDHP: vector half-precision arithmetic (`fmla .8h`).
    pub simd: bool,
    /// FEAT_ASIMDFHM: half-precision multiply-add (`fmlal`).
    pub fml: bool,
}

impl Fp16Caps {
    /// The answer when the hardware cannot be asked.
    const NONE: Fp16Caps = Fp16Caps {
        fp16: false,
        simd: false,
        fml: false,
    };

    /// Read the capabilities out of an `AT_HWCAP` word.
    #[cfg(any(
        all(
            target_arch = "aarch64",
            any(target_os = "linux", target_os = "android")
        ),
        test
    ))]
    fn from_hwcap(hwcap: u64) -> Fp16Caps {
        let fp16 = hwcap & HWCAP_FPHP != 0;
        // FEAT_FHM implies FEAT_FP16, so the multiply-add needs both.
        let fml = fp16 && hwcap & HWCAP_ASIMDFHM != 0;
        Fp16Caps {
            fp16,
            simd: hwcap & HWCAP_ASIMDHP != 0,
            fml,
        }
    }
}

/// Does this machine have hardware support for half precision?
///
/// On aarch64 that is FEAT_FP16, on x86_64 it is F16C; every other
/// architecture answers `false`.
///
/// This is a *performance* hint, not a safety gate: the F16 paths fall back
/// to scalar code when the hardware cannot run them, so an F16 KV cache is
/// always safe -- just not always fast. It used to be a safety gate as well,
/// and a wrong one: with `-C target-feature=+fp16` the probe it leaned on
/// answered `true` on hardware that has no half-precision arithmetic at all
/// (see the module docs).
///
/// ```
/// let has_fp16 = rust_model_inference::cpu_has_fp16();
/// println!("this machine has half precision: {has_fp16}");
/// ```
pub fn cpu_has_fp16() -> bool {
    caps().fp16
}

/// Can the vector half-precision arithmetic (`fmla .8h`) run here?
#[cfg(target_arch = "aarch64")]
pub(crate) fn has_fp16_simd() -> bool {
    caps().simd
}

/// Can the half-precision multiply-add (`fmlal`) run here?
#[cfg(target_arch = "aarch64")]
pub(crate) fn has_fp16_fml() -> bool {
    caps().fml
}

#[cfg(target_arch = "aarch64")]
fn caps() -> Fp16Caps {
    static CAPS: OnceLock<Fp16Caps> = OnceLock::new();
    *CAPS.get_or_init(platform_caps)
}

/// The kernel's answer: `AT_HWCAP`, which no compile-time option can change.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn platform_caps() -> Fp16Caps {
    // SAFETY: `getauxval` takes an auxiliary-vector selector and returns the
    // value the kernel put there. `AT_HWCAP` is a valid selector, and the
    // function has no other preconditions.
    let hwcap = unsafe { getauxval(AT_HWCAP) };
    if hwcap != 0 {
        return Fp16Caps::from_hwcap(hwcap);
    }
    // `getauxval` can come back empty (an old libc, or a sandbox that hides
    // the auxiliary vector). `/proc/cpuinfo` names the same capabilities, so
    // read that instead -- and if that fails too, answer "no": the scalar
    // path is always correct.
    cpuinfo_caps().unwrap_or(Fp16Caps::NONE)
}

/// Apple's own answers: macOS has no auxiliary vector, so `sysctlbyname` is
/// the way to ask about the half-precision extensions. These are the same two
/// names `std` reads, so the answer matches what `std`'s macro would say --
/// except that `std`'s macro is a constant `true` once `+fp16` is on the
/// command line.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn platform_caps() -> Fp16Caps {
    let mut caps = Fp16Caps::NONE;
    caps.fp16 = sysctl_flag(c"hw.optional.arm.FEAT_FP16");
    // std has no separate probe for FEAT_ASIMDHP, and FEAT_FP16 implies it:
    // std's own rule is "if half-floats are supported, [AdvSIMD] also
    // requires half-float support".
    caps.simd = caps.fp16;
    caps.fml = sysctl_flag(c"hw.optional.arm.FEAT_FHM");
    caps
}

/// The platforms that are left: FreeBSD, OpenBSD, Windows.
///
/// `std`'s probe knows the answer there (FreeBSD and OpenBSD read the
/// auxiliary vector, Windows has no half-precision feature at all), but only
/// as long as the compile-time flags stay off -- with `+fp16` or `+fhm` the
/// macro is a constant `true` and cannot serve as evidence. So the
/// compile-time-poisoned case answers "no" and takes the scalar path.
#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "linux", target_os = "android", target_os = "macos"))
))]
fn platform_caps() -> Fp16Caps {
    if cfg!(target_feature = "fp16") || cfg!(target_feature = "fhm") {
        return Fp16Caps::NONE;
    }
    let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    Fp16Caps {
        fp16,
        // std has no separate probe for FEAT_ASIMDHP, and FEAT_FP16 implies
        // it: std's own rule is "if half-floats are supported, [AdvSIMD] also
        // requires half-float support".
        simd: fp16,
        fml: std::arch::is_aarch64_feature_detected!("fhm"),
    }
}

/// `AT_HWCAP` is entry 16 of the ELF auxiliary vector.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
const AT_HWCAP: u64 = 16;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
unsafe extern "C" {
    /// The kernel's own answer about the CPU's capabilities.
    fn getauxval(kind: u64) -> u64;
}

/// The half-precision capabilities named by `/proc/cpuinfo`.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn cpuinfo_caps() -> Option<Fp16Caps> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    Some(caps_from_features(features_line(&text)?))
}

/// The `Features` line of a `/proc/cpuinfo` dump.
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn features_line(cpuinfo: &str) -> Option<&str> {
    cpuinfo.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("features") {
            Some(value.trim())
        } else {
            None
        }
    })
}

/// Read the half-precision capabilities out of a `Features` list.
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn caps_from_features(features: &str) -> Fp16Caps {
    let has = |name: &str| features.split_whitespace().any(|f| f == name);
    let fp16 = has("fphp");
    Fp16Caps {
        fp16,
        simd: has("asimdhp"),
        // The kernel prints the multiply-add as `asimdfhm`.
        fml: fp16 && (has("asimdfhm") || has("fhm")),
    }
}

/// Read a boolean `sysctlbyname` flag, the way `std` does.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn sysctl_flag(name: &std::ffi::CStr) -> bool {
    use std::ffi::{c_int, c_void};

    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }

    let mut enabled: c_int = 0;
    let mut enabled_len: usize = std::mem::size_of::<c_int>();
    let enabled_ptr = &mut enabled as *mut c_int as *mut c_void;
    // SAFETY: `sysctlbyname` writes at most `enabled_len` bytes into
    // `enabled_ptr`, which is a valid `c_int` of exactly that size, and
    // `newp` is null with a zero length, so it writes nothing.
    let ret = unsafe {
        sysctlbyname(
            name.as_ptr(),
            enabled_ptr,
            &mut enabled_len,
            std::ptr::null_mut(),
            0,
        )
    };
    ret == 0 && enabled != 0
}

/// On x86_64 the half-precision story is F16C (`vcvtph2ps`), and there is no
/// vector half-precision arithmetic to gate.
#[cfg(target_arch = "x86_64")]
fn caps() -> Fp16Caps {
    static CAPS: OnceLock<Fp16Caps> = OnceLock::new();
    *CAPS.get_or_init(|| Fp16Caps {
        fp16: crate::ops::float::has_f16c(),
        ..Fp16Caps::NONE
    })
}

/// No other architecture has half-precision support in this crate.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn caps() -> Fp16Caps {
    Fp16Caps::NONE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hwcap_bits_map_to_the_documented_capabilities() {
        // FEAT_FP16 alone.
        let caps = Fp16Caps::from_hwcap(HWCAP_FPHP);
        assert!(caps.fp16);
        assert!(!caps.simd);
        assert!(!caps.fml);

        // FEAT_ASIMDHP alone: the vector arithmetic, but not the scalar half
        // precision.
        let caps = Fp16Caps::from_hwcap(HWCAP_ASIMDHP);
        assert!(!caps.fp16);
        assert!(caps.simd);
        assert!(!caps.fml);

        // FEAT_ASIMDFHM without FEAT_FP16: the multiply-add is not usable,
        // because FEAT_FHM implies FEAT_FP16.
        let caps = Fp16Caps::from_hwcap(HWCAP_ASIMDFHM);
        assert!(!caps.fml);

        // All three.
        let caps = Fp16Caps::from_hwcap(HWCAP_FPHP | HWCAP_ASIMDHP | HWCAP_ASIMDFHM);
        assert!(caps.fp16 && caps.simd && caps.fml);

        // Nothing: an ARMv8.0 CPU.
        let caps = Fp16Caps::from_hwcap(0);
        assert!(!caps.fp16 && !caps.simd && !caps.fml);
    }

    #[test]
    fn the_features_line_is_the_one_with_the_capability_names() {
        let cpuinfo = "processor\t: 0\nBogoMIPS\t: 38.40\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32\n\nprocessor\t: 1\n";
        let features = features_line(cpuinfo).expect("the Features line");
        assert!(features.starts_with("fp asimd"));
    }

    #[test]
    fn a_cpu_without_half_precision_has_none_of_it() {
        // The Features line of a Kirin 970.
        let features = "fp asimd evtstrm aes pmull sha1 sha2 crc32";
        let caps = caps_from_features(features);
        assert!(!caps.fp16);
        assert!(!caps.simd);
        assert!(!caps.fml);
    }

    #[test]
    fn a_cpu_with_half_precision_has_all_of_it() {
        let features =
            "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp asimdfhm";
        let caps = caps_from_features(features);
        assert!(caps.fp16);
        assert!(caps.simd);
        assert!(caps.fml);
    }

    #[test]
    fn the_multiply_add_needs_the_scalar_half_precision_too() {
        let features = "fp asimd asimdhp asimdfhm";
        let caps = caps_from_features(features);
        assert!(!caps.fp16);
        assert!(caps.simd);
        assert!(!caps.fml);
    }

    /// The gate has to stay a runtime gate.
    ///
    /// `is_aarch64_feature_detected!("fp16")` is a constant `true` as soon as
    /// `+fp16` is on the command line, and `+fp16` is what the `fmla .8h`
    /// assembly needs to be assembled at all -- so using it here is exactly
    /// the bug this module exists to fix. It is a cheap thing to write
    /// again, so it is pinned by reading the source.
    #[test]
    fn the_half_precision_dispatch_does_not_use_a_compile_time_probe() {
        let dot = code_only(include_str!("dot.rs"));
        for probe in [
            "is_aarch64_feature_detected!(\"fp16\")",
            "is_aarch64_feature_detected!(\"fhm\")",
        ] {
            assert!(
                !dot.contains(probe),
                "`dot.rs` uses {probe}: that macro is a constant `true` when the \
                 feature is enabled at compile time, so it cannot guard the \
                 half-precision assembly"
            );
        }
    }
}

/// The source without its comments: a comment may *mention* the macro to
/// explain why it is not used.
#[cfg(test)]
fn code_only(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    for line in source.lines() {
        let text = match line.find("//") {
            Some(at) => &line[..at],
            None => line,
        };
        code.push_str(text);
        code.push('\n');
    }
    code
}

/// The probe and `std`'s macro have to answer the same question -- except
/// when `std`'s macro is short-circuited by a compile-time feature, which is
/// the whole reason [`crate::ops::capability`] exists.
#[cfg(all(test, target_arch = "aarch64"))]
mod arm_tests {
    use super::*;

    #[test]
    fn the_probe_agrees_with_the_std_macro_when_the_macro_is_honest() {
        if cfg!(target_feature = "fp16") || cfg!(target_feature = "fhm") {
            // `is_aarch64_feature_detected!` is a constant `true` here, so it
            // says nothing about the hardware.
            return;
        }
        assert_eq!(
            cpu_has_fp16(),
            std::arch::is_aarch64_feature_detected!("fp16"),
            "the runtime probe and std's macro disagree about FEAT_FP16"
        );
    }
}
