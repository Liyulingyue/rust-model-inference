use super::config::Config;
use crate::compute::linear::LinearBinding;
use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::ops::nn::{load_float_values, Linear};

#[derive(Clone, Copy)]
pub(super) enum Storage {
    F32,
    F16,
    Bf16,
    Packed(GGMLType),
}

impl Storage {
    pub fn from_file_type(file_type: u32) -> Option<Self> {
        use GGMLType::*;
        Some(match file_type {
            0 => Self::F32,
            1 => Self::F16,
            32 => Self::Bf16,
            2 => Self::Packed(Q4_0),
            3 => Self::Packed(Q4_1),
            7 => Self::Packed(Q8_0),
            14 => Self::Packed(Q4K),
            16 => Self::Packed(Q5K),
            18 => Self::Packed(Q6K),
            _ => return None,
        })
    }

    fn float(self) -> GGMLType {
        match self {
            Self::F32 => GGMLType::F32,
            Self::F16 => GGMLType::F16,
            Self::Bf16 | Self::Packed(_) => GGMLType::BF16,
        }
    }

    fn matrix(self, width: usize) -> GGMLType {
        match self {
            Self::Packed(kind) if width.is_multiple_of(kind.type_traits().0) => kind,
            _ => self.float(),
        }
    }
}

pub(super) struct Matrix<'a> {
    pub linear: Linear<'a>,
    decode_weight_only: bool,
}

impl<'a> Matrix<'a> {
    pub fn binding(&self) -> LinearBinding<'_, 'a> {
        if self.decode_weight_only {
            self.linear.weight_only_binding()
        } else {
            self.linear.binding()
        }
    }
}

pub(super) struct InputWeights<'a> {
    pub video: Matrix<'a>,
    pub video_norm: Vec<f32>,
    pub action: Matrix<'a>,
    pub action_norm: Vec<f32>,
    pub text: Matrix<'a>,
    pub views: Vec<f32>,
    pub null_text: Vec<f32>,
    pub time_in: Matrix<'a>,
    pub time_out: Matrix<'a>,
}

impl<'a> InputWeights<'a> {
    pub fn linears(&self) -> [&Matrix<'a>; 5] {
        [
            &self.video,
            &self.action,
            &self.text,
            &self.time_in,
            &self.time_out,
        ]
    }
}

pub(super) struct Stream<'a> {
    pub modulation: Matrix<'a>,
    pub qkv: Matrix<'a>,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub update: Option<Update<'a>>,
}

pub(super) struct Update<'a> {
    pub projection: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

pub(super) struct Feature<'a> {
    pub slot: usize,
    pub input: Matrix<'a>,
    pub kv: Matrix<'a>,
    pub key_norm: Vec<f32>,
}

pub(super) struct Block<'a> {
    pub streams: [Stream<'a>; 3],
    pub feature: Option<Feature<'a>>,
}

impl<'a> Block<'a> {
    pub fn linears(&self) -> impl Iterator<Item = &Matrix<'a>> {
        self.streams
            .iter()
            .flat_map(|s| {
                [&s.modulation, &s.qkv].into_iter().chain(
                    s.update
                        .iter()
                        .flat_map(|u| [&u.projection, &u.up, &u.down]),
                )
            })
            .chain(self.feature.iter().flat_map(|f| [&f.input, &f.kv]))
    }
}

pub(super) struct Head<'a> {
    pub scale: Matrix<'a>,
    pub output: Matrix<'a>,
}

#[derive(yoke::Yokeable)]
pub(super) struct Weights<'a> {
    pub input: InputWeights<'a>,
    pub blocks: Vec<Block<'a>>,
    pub heads: [Head<'a>; 2],
    #[cfg(feature = "vulkan")]
    pub largest_projection_bytes: usize,
}

impl<'a> Weights<'a> {
    pub fn load(src: &'a dyn TensorSource, cfg: &Config, storage: Storage) -> Result<Self, String> {
        let width = cfg.width;
        let head = cfg.head_width();
        #[cfg(feature = "vulkan")]
        let largest_projection_bytes = std::cell::Cell::new(0usize);
        let values = |name: &str, shape: &[u64]| {
            require_tensor_type(src, name, shape, &[storage.float()])?;
            let values = load_float_values(src, name, shape)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("Non-finite Motubrain tensor: {name}"));
            }
            Ok(values)
        };
        let linear = |name: &str, input: usize, output: usize, bias: bool| {
            let weight = format!("{name}.weight");
            let kind = storage.matrix(input);
            require_tensor_type(src, &weight, &[input as u64, output as u64], &[kind])?;
            #[cfg(feature = "vulkan")]
            if let Some(info) = src.tensor_info(&weight) {
                largest_projection_bytes.set(largest_projection_bytes.get().max(info.nbytes()));
            }
            let bias = bias.then(|| format!("{name}.bias"));
            if let Some(name) = &bias {
                require_tensor_type(src, name, &[output as u64], &[storage.float()])?;
            }
            let layer = Linear::from_source(src, &weight, bias.as_deref(), input, output)?;
            if layer
                .bias()
                .is_some_and(|b| b.iter().any(|v| !v.is_finite()))
            {
                return Err(format!("Non-finite Motubrain bias: {name}"));
            }
            // F16 and block quantization are storage choices. Use the shared
            // weight-only executor to preserve F32 activations, including
            // batches where the prepared F16 path rounds them to F16.
            Ok(Matrix {
                linear: layer,
                decode_weight_only: kind == GGMLType::F16 || kind.type_traits().0 > 1,
            })
        };
        let input = InputWeights {
            video: linear("video_input.0", cfg.video_dim, width, true)?,
            video_norm: values("video_input.1.weight", &[width as u64])?,
            action: linear(
                "action_input.0",
                cfg.action_dim * if cfg.mask_embedding { 2 } else { 1 },
                width,
                true,
            )?,
            action_norm: values("action_input.1.weight", &[width as u64])?,
            text: linear("text_input", cfg.text_dim, width, true)?,
            views: if cfg.view_count == 0 {
                Vec::new()
            } else {
                values("views.weight", &[width as u64, cfg.view_count as u64])?
            },
            null_text: if cfg.null_text_length == 0 {
                Vec::new()
            } else {
                values(
                    "null_text",
                    &[cfg.text_dim as u64, cfg.null_text_length as u64],
                )?
            },
            time_in: linear("time_mlp.0", cfg.time_dim, width, true)?,
            time_out: linear("time_mlp.2", width, width, true)?,
        };
        let mut blocks = Vec::with_capacity(cfg.depth);
        for index in 0..cfg.depth {
            let stream = |stream: usize| -> Result<Stream<'a>, String> {
                let path = format!("blocks.{index}.streams.{stream}");
                let update = if stream == 2 && index + 1 == cfg.depth {
                    None
                } else {
                    Some(Update {
                        projection: linear(&format!("{path}.projection"), width, width, false)?,
                        up: linear(&format!("{path}.up"), width, 2 * cfg.ffn_dim, false)?,
                        down: linear(&format!("{path}.down"), cfg.ffn_dim, width, false)?,
                    })
                };
                Ok(Stream {
                    modulation: linear(&format!("{path}.modulation.1"), width, 4 * width, true)?,
                    qkv: linear(&format!("{path}.qkv"), width, 3 * width, false)?,
                    query_norm: values(&format!("{path}.query_norm.weight"), &[head as u64])?,
                    key_norm: values(&format!("{path}.key_norm.weight"), &[head as u64])?,
                    update,
                })
            };
            let feature = cfg
                .feature_layers
                .iter()
                .position(|&layer| layer == index)
                .map(|slot| {
                    let path = format!("blocks.{index}.features");
                    Ok::<_, String>(Feature {
                        slot,
                        input: linear(&format!("{path}.input"), cfg.feature_dim, width, false)?,
                        kv: linear(&format!("{path}.kv"), width, 2 * width, false)?,
                        key_norm: values(&format!("{path}.key_norm.weight"), &[head as u64])?,
                    })
                })
                .transpose()?;
            blocks.push(Block {
                streams: [stream(0)?, stream(1)?, stream(2)?],
                feature,
            });
        }
        let head = |name: &str, dim| -> Result<Head<'a>, String> {
            Ok(Head {
                scale: linear(&format!("{name}.scale.1"), width, width, true)?,
                output: linear(&format!("{name}.output"), width, dim, true)?,
            })
        };
        Ok(Self {
            input,
            blocks,
            heads: [
                head("video_output", cfg.video_dim)?,
                head("action_output", cfg.action_dim)?,
            ],
            #[cfg(feature = "vulkan")]
            largest_projection_bytes: largest_projection_bytes.get(),
        })
    }
}
