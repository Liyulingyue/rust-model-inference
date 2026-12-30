#!/usr/bin/env bash
# The integration tests that run without a checkpoint.
#
# Why an explicit list: the repository has 192 integration test files, and
# most of them are gated on a checkpoint (a GGUF, a safetensors directory,
# an oracle binary). Those gates are *runtime* gates -- the test skips when
# the file is absent -- so on a runner with no `models/` directory they all
# skip, and what they cost is the **build**, not the run.
#
# The build is the expensive part: a debug integration-test binary of this
# crate is ~400 MB with the debug info, and 191 of them is 80 GB -- more
# than a CI runner has. The CI job therefore runs with
# `CARGO_PROFILE_DEV_STRIP=debuginfo`, which takes the same binary to
# ~6 MB (1.2 GB for the whole list).
#
# What the list buys:
# * every integration test file is **compiled** on every push, so a file
#   that rotted (a moved CLI contract, a renamed helper) is caught -- that
#   is how `tests/inference_parity.rs` rotted once (TODO-098);
# * the 628 assertions that need no checkpoint run for real.
#
# `tests/nemotron3_nano_moe.rs` is the one file that is not in the list:
# it is gated on the `parity-trace` feature and produces no test binary
# without it. The suite job runs it separately, with the feature on: its
# contract check needs no checkpoint, and only its two weighted reference
# traces stay ignored.
#
# The list is the one the tests directory holds on 2026-12-12; a new file
# under `tests/` has to be added here, or it is never compiled.
set -uo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$root_dir"

targets=()
while read -r name; do
  targets+=(--test "$name")
done <<'LIST'
_mistral_smoke
_multiturn_prompt_shape
_zephyr_smoke
aion_oracle
arktts_reference
astronex_checkpoint_operators
attn_probe
audio8_gguf
auk_cfmedit_e2e_smoke
auk_cfmedit_smoke
auk_di_t_q4_k_m
auk_dsp_unit
auk_end_to_end
auk_flash_smoke
auk_http_server
auk_pipeline_repeat
bench_yue4
bert_base_uncased
bge_m3
bge_small_en_v1_5
bitnet_embedding_0_6b_e2e_embed
bitnet_embedding_0_6b_q4_k_m
bitnet_embedding_270m_e2e_embed
bitnet_embedding_270m_q4_k_m
body_limit_context
cli_http_agreement
d3_turbo_cli
decision_cli
dory_q5_k_m
dots_tts_reference
dreamx_reference
e5_small_v2
edge0_tokenizer
edgeinstant
embedding_parity
embeddinggemma_2
embeddinggemma_2_audio_smoke
embeddinggemma_2_device_parity
embeddinggemma_2_multimodal_oracle
embeddinggemma_2_smoke
embeddinggemma_2_text_oracle
embeddinggemma_2_vision_smoke
embeddinggemma_300m
ernie_image_di_t_q4_k_m
exaone_q8
falcon_h1_q8
fused_ffn_matmul_parity
gemma2_2b_it_e2e_embed
gemma2_2b_it_q4_k_m
gemma3_1b_it_e2e_embed
gemma3_1b_it_q4_k_m
gemma3_270m_it_e2e_embed
gemma3_270m_it_q4_k_m
gemma3_4b_it_e2e_embed
gemma3_4b_it_iq4_xs
gemma4_reference
gpu_request_scope
gliner2_5_base_v1_adaptive_threshold_parity
gliner2_5_base_v1_assignment_parity
gliner2_5_base_v1_boundary_attention_window_parity
gliner2_5_base_v1_boundary_encoder_parity
gliner2_5_base_v1_boundary_http
gliner2_5_base_v1_boundary_query_head_parity
gliner2_5_base_v1_boundary_schema
gliner2_5_base_v1_boundary_structures_e2e_parity
gliner2_5_base_v1_choice_decode_parity
gliner2_5_base_v1_choice_fields_parity
gliner2_5_base_v1_classification_head_parity
gliner2_5_base_v1_document_candidate_pool_parity
gliner2_5_base_v1_extract_spans_e2e_parity
gliner2_5_base_v1_format_results_parity
gliner2_5_base_v1_forward
gliner2_5_base_v1_long_document_e2e_parity
gliner2_5_base_v1_long_document_parity
gliner2_5_base_v1_overlap_resolution_parity
gliner2_5_base_v1_per_query_thresholds_parity
gliner2_5_base_v1_q8_0_parity
gliner2_5_base_v1_raw_results_parity
gliner2_5_base_v1_record_choice_mentions_parity
gliner2_5_base_v1_record_head_parity
gliner2_5_base_v1_record_specs_parity
gliner2_5_base_v1_records_e2e_parity
gliner2_5_base_v1_regex_validator_parity
gliner2_5_base_v1_relation_dedup_parity
gliner2_5_base_v1_relations_e2e_parity
gliner2_5_base_v1_relations_parity
gliner2_5_base_v1_score_explicit_pairs_parity
gliner2_5_base_v1_score_explicit_spans_full_parity
gliner2_5_base_v1_score_spans
gliner2_5_base_v1_shared_pool_scorer_parity
gliner2_5_base_v1_smoke
gliner2_5_base_v1_word_splitter_parity
gliner2_5_decide_1b_bpe_parity
gliner2_5_decide_1b_parity
gliner2_base_v1
gliner2_base_v1_parity
gliner2_classify_parity
gliner2_cli
gliner2_guardrails_parity
gliner2_large_v1
gliner2_large_v1_parity
gliner2_multi_v1
gliner2_multi_v1_parity
gliner2_spm_parity
gliner_encoder_row_decode
gte_small_en_v1_5
holo4
hy_mt3_text
hy_simulmt
hy_simulmt_entries
inference_parity
intern_decision_0_8b
intern_decision_tokenizer_oracle
intern_decision_vision_oracle
jev_label_tokens
jina_omni_embedding
jina_reranker_v1_turbo_en
jina_v2_base_en
jinja_chat_template_ab
laya_cli
laya_model
laya_request
lfm2_dense_trunk_agreement
lfm2_incremental_decode
lfm2moe_reference
lfm3_reference
lfm3_synthetic
llama32_1b_q8
longcat_cli
longcat_reference
mage_flow_cli
mellum_batched_prefill
mellum_reference
minicpmv_reference
ministral3_3b_instruct_q4_k_m
ministral3_3b_jev
ministral3_3b_reasoning_q4_k_m
ministral3_8b_instruct_q4_k_m
nanbeige
nariq_reference
nemotron3_nano_30b_device
nemotron_h_nano_4b
nemotron_h_parity
nemotron_h_q8
nemotron_reuse_cli
neutrino2_contract
nomic_embed_text_v1_5
nomic_embed_text_v2_moe
ocria_cli
omni_audio_tower_smoke
parity_trace
phi4_mini_q4k
physbrain_1_5_2b
physbrain_tokenizer_oracle
physbrain_vision_oracle
pig_api_compat
pivo_cli
pr169_teacher_forcing
pr169_tokenizer_oracle
pr169_vision_oracle
q5_0_reference
q5_1_reference
q8_0_parallel_matmul
q8_0_row_identity
quantized_inference
qwen2_5_1_5b_instruct_q4_k_m
qwen2_5_1_5b_jev
qwen35_reference
qwen35_visual_jev
qwen3_rerank
qwen3_rerank_http
qwen3_tts_reference
qwen3_vl_vision_device_parity
qwen_drive_planner_reference
qwen_drive_vlm_reference
qwen_image_2_1_pipeline
qwen_image_2_1_reference
qwen_image_2_1_unit
sage_a15
shieldstral_1_0_3b_q4_k_m
silu_ggml_reference
system_one_cli
timestral_cli
timestral_http
todo003_loader_diff
tokenizer_reference
unlimited_ocr_cli
unlimited_svg_cli
vibevoice_encoder_reference
vibevoice_llm_reference
worldseek
worldseek_http
yue2_cli_routing
yue2_reference
z_image_reference
zdt_oracle
zdt_tokenizer_oracle
LIST

CI_SUITE_TARGETS="${targets[*]}" scripts/ci-suite.sh "$@"
