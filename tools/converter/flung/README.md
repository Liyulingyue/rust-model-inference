# FLUNG-8B GGUF converter

Converts the official `black-forest-labs/flung-8b` safetensors directory to a
single GGUF. The official tensor names are preserved, and `config.json`,
`tokenizer.json` and `tokenizer_config.json` are embedded as metadata, so the
GGUF is self-contained for the CLI.

## Usage

```bash
models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py \
  models/FLUNG-8B models/FLUNG-8B-BF16.gguf --type bf16

models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py \
  models/FLUNG-8B models/FLUNG-8B-Q4_K_M.gguf --type q4_k_mixed
```

Formats:

| `--type` | Policy | Payload |
|---|---|---|
| `bf16` | every tensor BF16 | 18.06 GB |
| `q4_k_mixed` | Q4_K when the row width is a multiple of 256, Q4_0 for `mlp.2.weight` (width 9600), BF16 for 1-D norms/biases | 5.08 GB |

The Q4_K reference search is much slower than Q4_0 on 9B parameters; the
checked-in validation uses Q4_0. `q4_k_mixed` remains available for a
quality-first export when the conversion time is acceptable.
| `q4_k` | Q4_K where aligned, BF16 otherwise (leaves all 34 `mlp.2.weight` at BF16) | 6.76 GB |
| `q4_0` | every 2-D projection Q4_0, 1-D BF16 | 5.08 GB |

`q4_k_mixed` is the recommended Q4 export. `mlp.2.weight` is the only 2-D
matrix whose row width (9600) is not a multiple of the Q4_K 256-value
super-block; it is stored as Q4_0 rather than padded or left at BF16.

The writer streams tensor rows and validates the source inventory against the
287-tensor official contract before opening the output.

## Source contract

- `model.safetensors` size: 18,064,204,440 bytes
- SHA-256: `44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e`
- `config.json`: `model_type=flung`, `architectures=["FlungModel"]`
- 34 blocks × 8 tensors + 15 non-block tensors = 287
- Source dtype: BF16

The converter rejects a different inventory, shape, dtype, `linear_bias=true`,
or a config that is not the released FLUNG contract.

## Runtime metadata

The GGUF carries:

- `general.architecture = flung`
- `general.name = FLUNG-8B`
- `general.file_type` (32 for BF16, 14 for Q4_K, 2 for Q4_0)
- `flung.config.json`
- `flung.tokenizer.json`
- `flung.tokenizer_config.json`
- `flung.quantization`
- `flung.converter`

The Rust CLI detects `general.architecture=flung` before the generic GGUF
loader and reads the embedded config/tokenizer.
