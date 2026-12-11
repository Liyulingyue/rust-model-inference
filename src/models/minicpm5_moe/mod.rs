//! MiniCPM5-15B-A2.5B text decoder.

mod config;
#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
pub(super) mod expert;
mod runtime;
mod session;
pub(crate) mod tool_xml;
mod weights;

pub(crate) use runtime::{load_template, MiniCpm5Runtime};
pub(crate) const ARCH: &str = "minicpm5_moe";

#[cfg(test)]
mod tests;
