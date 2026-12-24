//! Text-to-video dispatch shared by the CLI and HTTP transports.
use super::{fastframes_l, wan21};
use crate::{compute::ComputePolicy, core::tensor::TensorSource};
use std::sync::Arc;

pub struct Video {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
}

pub const MAX_PROMPT_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
pub enum Solver {
    #[default]
    #[serde(rename = "unipc")]
    UniPc,
    #[serde(rename = "dpm++")]
    DpmPlusPlus,
}

impl std::str::FromStr for Solver {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "unipc" => Ok(Self::UniPc),
            "dpm++" => Ok(Self::DpmPlusPlus),
            _ => Err("video solver must be unipc or dpm++".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    FastFrames,
    Wan21,
}

impl Kind {
    pub fn detect(source: &dyn TensorSource) -> Option<Self> {
        if wan21::matches_model(source) {
            Some(Self::Wan21)
        } else if fastframes_l::matches_model(source) {
            Some(Self::FastFrames)
        } else {
            None
        }
    }

    pub fn defaults(self) -> Options {
        match self {
            Self::FastFrames => Options::from_fastframes(fastframes_l::Options::default()),
            Self::Wan21 => Options::from_wan(wan21::Options::default()),
        }
    }

    pub fn accepts_sampling_controls(self) -> bool {
        self == Self::Wan21
    }

    pub(crate) fn compute_notice(self, policy: ComputePolicy) -> Option<&'static str> {
        match (self, policy) {
            (Self::Wan21, ComputePolicy::Vulkan) => Some(
                "compute requested=Vulkan backend=partial arch=wan21 offload=linear,dit_attention \
                 cpu=umt5_relative_bias_attention,rope,normalization,sampler \
                 vae=shared_cpu_vulkan conv_check=cpu_once_per_shape",
            ),
            _ => None,
        }
    }

    pub fn noise_value_count(self, source: &dyn TensorSource, options: &Options) -> usize {
        match self {
            Self::FastFrames => fastframes_l::noise_value_count(source, &options.fastframes()),
            Self::Wan21 => options.wan().noise_count(),
        }
    }
}

#[derive(Clone)]
pub struct Options {
    kind: Kind,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
    pub seed: u64,
    pub sampling: Sampling,
}

#[derive(Clone, Default)]
pub struct Sampling {
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub shift: Option<f64>,
    pub solver: Option<Solver>,
    pub negative_prompt: Option<String>,
}

impl Sampling {
    fn is_empty(&self) -> bool {
        self.steps.is_none()
            && self.guidance.is_none()
            && self.shift.is_none()
            && self.solver.is_none()
            && self.negative_prompt.is_none()
    }
}

impl Options {
    fn from_fastframes(o: fastframes_l::Options) -> Self {
        Self {
            kind: Kind::FastFrames,
            width: o.width,
            height: o.height,
            frames: o.frames,
            fps: o.fps,
            seed: o.seed,
            sampling: Sampling::default(),
        }
    }

    fn from_wan(o: wan21::Options) -> Self {
        Self {
            kind: Kind::Wan21,
            width: o.width,
            height: o.height,
            frames: o.frames,
            fps: o.fps,
            seed: o.seed,
            sampling: Sampling::default(),
        }
    }

    fn fastframes(&self) -> fastframes_l::Options {
        fastframes_l::Options {
            width: self.width,
            height: self.height,
            frames: self.frames,
            fps: self.fps,
            seed: self.seed,
        }
    }

    fn wan(&self) -> wan21::Options {
        let defaults = wan21::Options::default();
        wan21::Options {
            width: self.width,
            height: self.height,
            frames: self.frames,
            fps: self.fps,
            seed: self.seed,
            steps: self.sampling.steps.unwrap_or(defaults.steps),
            guidance: self.sampling.guidance.unwrap_or(defaults.guidance),
            shift: self.sampling.shift.unwrap_or(defaults.shift),
            solver: self.sampling.solver.unwrap_or(defaults.solver),
            negative_prompt: self.sampling.negative_prompt.clone(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self.kind {
            Kind::FastFrames if !self.sampling.is_empty() => {
                Err("FastFrames has a fixed sampling recipe".into())
            }
            Kind::FastFrames => self.fastframes().validate(),
            Kind::Wan21 => self.wan().validate(),
        }
    }
}

pub enum Engine {
    FastFrames(fastframes_l::Engine),
    Wan21(wan21::Engine),
}

impl Engine {
    pub fn load(kind: Kind, source: Arc<dyn TensorSource>, threads: usize) -> Result<Self, String> {
        match kind {
            Kind::FastFrames => fastframes_l::Engine::load(source, threads).map(Self::FastFrames),
            Kind::Wan21 => wan21::Engine::load(source, threads).map(Self::Wan21),
        }
    }

    pub fn generate(
        &self,
        prompt: &str,
        options: &Options,
        policy: ComputePolicy,
        noise: Option<&[f32]>,
    ) -> Result<Video, String> {
        options.validate()?;
        match (self, options.kind) {
            (Self::FastFrames(engine), Kind::FastFrames) => {
                engine.generate(prompt, &options.fastframes(), policy, noise)
            }
            (Self::Wan21(engine), Kind::Wan21) => {
                engine.generate(prompt, &options.wan(), policy, noise)
            }
            _ => Err("video options do not match the loaded model".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_device_notice_is_specific_to_strict_wan() {
        let notice = Kind::Wan21.compute_notice(ComputePolicy::Vulkan).unwrap();
        assert!(notice.contains("backend=partial arch=wan21"));
        assert!(notice.contains("cpu=umt5_relative_bias_attention"));
        assert!(Kind::Wan21.compute_notice(ComputePolicy::Auto).is_none());
        assert!(Kind::Wan21.compute_notice(ComputePolicy::Cpu).is_none());
        assert!(Kind::FastFrames
            .compute_notice(ComputePolicy::Vulkan)
            .is_none());
    }
}
