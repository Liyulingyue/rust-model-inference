#!/usr/bin/env bash
# The Python tests under `tools/` that no CI job ran.
#
# Why an explicit list: `tools/` holds 106 test files and the CI named
# **25** of them (measured 2026-12-12 by reading `ci.yml`: six modules
# named outright, plus three `unittest discover` directories). The other
# **81** were never run, and they are not all green.
#
# Two runners, because the two halves import each other differently:
#
# * the **converter** files import each other as `tools.converter....`, so
#   they are collected by **pytest**. Three of them are pytest style
#   (`@pytest.mark.parametrize`, `tmp_path`), and under unittest they
#   either collected nothing at all or ran one case out of many; pytest
#   runs the unittest style classes as well, and finds **442** tests where
#   unittest found 371. `--import-mode=importlib` is required: several
#   directories hold a `test_convert.py`, and the default import mode
#   cannot import two modules with the same basename.
# * the **oracle** files import their siblings by bare name (`import
#   check`), which needs the directory on `sys.path` -- that is what
#   `unittest discover -s <dir>` does.
#
# The pytest runner is invoked as `python -m pytest` **from the repository
# root**: that is what puts the root on `sys.path`, and the converter
# tests import each other as `tools.converter....`. (`--import-mode=importlib`
# deliberately does not touch `sys.path`, so the `python -m` form is the
# load-bearing part.)
#
# `tools/scripts/test_api.py` is **not** in either list: it is the
# acceptance script that drives the local server with the official SDKs,
# not a test. Its module level `raise SystemExit` made pytest's collection
# of the whole tree die with an INTERNALERROR, so it is now
# `tools/scripts/acceptance_api.py`.
#
# A new test file under `tools/` has to be added here, or it is never run.
#
# Usage: scripts/ci-python-suite.sh [extra pytest arguments]
#   CI_PYTHON   the interpreter to use (default: python3)
set -uo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$root_dir"

python_bin=${CI_PYTHON:-python3}

files=()
while read -r name; do
  files+=("$name")
done <<'LIST'
tools/converter/abot_world_iris/test_convert.py
tools/converter/aion/test_convert.py
tools/converter/arktts/test_convert_arktts.py
tools/converter/astronex_world/test_convert_astronex_world.py
tools/converter/bge/test_convert_bge.py
tools/converter/bge/test_convert_bge_visual.py
tools/converter/breeze/test_convert_breeze.py
tools/converter/breeze/test_convert_breeze_plain.py
tools/converter/clm/test_convert_clm.py
tools/converter/d3_turbo/test_convert.py
tools/converter/dots/test_convert_dots_tts.py
tools/converter/dreamx/test_convert_dreamx_creator.py
tools/converter/edge0/test_convert_edge0.py
tools/converter/fastframes_l/test_convert.py
tools/converter/flung/test_convert.py
tools/converter/flux3/test_convert_flux3.py
tools/converter/gliner/test_convert_boundary.py
tools/converter/gliner/test_convert_gliner.py
tools/converter/idol/test_convert_idol.py
tools/converter/kandinsky_imagesr/test_convert.py
tools/converter/laya/test_convert_laya.py
tools/converter/mage_flow/test_convert_mage_flow.py
tools/converter/mage_flow/test_convert_qwen3vl_vision.py
tools/converter/mage_vl/test_convert_mage_vl.py
tools/converter/ming_image/test_convert_ming_image.py
tools/converter/minimind/test_convert_minimind2moe.py
tools/converter/minimind/test_convert_minimind3.py
tools/converter/neohorse/test_convert_neohorse.py
tools/converter/ocria/test_convert_ocria_layout.py
tools/converter/ovisocr3/test_convert_ovisocr3.py
tools/converter/physbrain/test_convert_physbrain.py
tools/converter/pivo/test_convert_pivo.py
tools/converter/pjit/test_convert_pjit.py
tools/converter/qwen4exp/test_convert.py
tools/converter/qwen_drive/test_convert_qwen_drive.py
tools/converter/sensenova_loop/test_convert.py
tools/converter/sensenova_u1/test_convert_sensenova_u1.py
tools/converter/sophon_realtime/test_bundle.py
tools/converter/sophon_realtime/test_code2wav.py
tools/converter/sophon_realtime/test_convert.py
tools/converter/sophon_realtime/test_talker.py
tools/converter/thx02/test_convert_thx02.py
tools/converter/timestral/test_convert_timestral.py
tools/converter/unlimited_ocr/test_convert.py
tools/converter/utils/test_bf16_q8_0.py
tools/converter/utils/test_kquants.py
tools/converter/utils/test_model_metadata.py
tools/converter/utils/test_quantize_gguf.py
tools/converter/vibevoice/test_convert_vibevoice_asr.py
tools/converter/vibevoice/test_convert_vibevoice_asr_original.py
tools/converter/wevisone_vl/test_convert_wevisone_vl.py
tools/converter/yue2/test_convert_yue2.py
LIST

# The oracle directories whose tests are green without a checkpoint. The
# seven that are not are listed in docs/develop/TODO.md with the reason
# each one fails.
dirs=()
while read -r name; do
  dirs+=("$name")
done <<'DIRS'
tools/oracle/arktts
tools/oracle/breeze
tools/oracle/dory
tools/oracle/fastframes_l
tools/oracle/intern_decision
tools/oracle/ming_image
tools/oracle/physbrain
tools/oracle/pjit
tools/oracle/pr169
tools/oracle/sensenova_loop
tools/oracle/timestral
tools/oracle/unlimited_ocr
DIRS

status=0
"$python_bin" -m pytest -q --import-mode=importlib "${files[@]}" "$@" || status=1
for dir in "${dirs[@]}"; do
  "$python_bin" -m unittest discover -s "$dir" -p 'test_*.py' || status=1
done
exit $status
