//! The time the host spends around the device's work.
//!
//! The device is quick and the host is slow in a few places: the checks it
//! runs on the values, the bias it adds to a projection, the copies it makes
//! around a convolution. These counters are what says where a step's host
//! time goes, and they cost one clock read each.

use std::sync::atomic::{AtomicU64, Ordering};

/// The slot of the host profile: the check of a projection's input.
pub(crate) const CHECK_INPUT: usize = 0;
/// The slot of the host profile: the bias the host adds to a projection.
pub(crate) const CHECK_BIAS: usize = 1;
/// The slot of the host profile: the grouped dispatch of a projection.
pub(crate) const CHECK_GROUP: usize = 2;

/// The slot of the convolution profile: writing the input and the weights.
pub(crate) const CONV_WRITE: usize = 0;
/// The slot of the convolution profile: recording, submitting and waiting.
pub(crate) const CONV_SUBMIT: usize = 1;
/// The slot of the convolution profile: reading the output back.
pub(crate) const CONV_READ: usize = 2;

static CHECKS: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static CONVOLUTIONS: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// The time one host-side step of a projection took.
pub(crate) fn add_check(slot: usize, nanos: u64) {
    CHECKS[slot].fetch_add(nanos, Ordering::Relaxed);
}

/// The time one step of a convolution took.
pub(crate) fn add_convolution(slot: usize, nanos: u64) {
    CONVOLUTIONS[slot].fetch_add(nanos, Ordering::Relaxed);
}

/// Print the host's time around the projections and the convolutions.
pub(crate) fn dump() {
    let ms = |value: u64| value as f64 / 1e6;
    let take = |slot: &AtomicU64| ms(slot.swap(0, Ordering::Relaxed));
    eprintln!(
        "[CHECK-PROFILE] input {:.1}ms  bias {:.1}ms  group {:.1}ms",
        take(&CHECKS[CHECK_INPUT]),
        take(&CHECKS[CHECK_BIAS]),
        take(&CHECKS[CHECK_GROUP]),
    );
    eprintln!(
        "[CONV-PROFILE] write {:.1}ms  submit+wait {:.1}ms  read {:.1}ms",
        take(&CONVOLUTIONS[CONV_WRITE]),
        take(&CONVOLUTIONS[CONV_SUBMIT]),
        take(&CONVOLUTIONS[CONV_READ]),
    );
}
