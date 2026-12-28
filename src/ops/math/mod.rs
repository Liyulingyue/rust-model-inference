//! Shared mathematical primitives used by model kernels.

pub mod exp;
pub mod exp_exact;
pub mod sigmoid;
pub mod tanh;
pub mod tanh_exact;
pub mod torch28;

pub use exp::{exp_approx_inplace, exp_exact, exp_inplace};
pub use sigmoid::sigmoid_inplace;
pub use tanh::{tanh_approx_inplace, tanh_inplace};
pub use torch28::{torch28_exp, torch28_sigmoid, torch28_tanh};
