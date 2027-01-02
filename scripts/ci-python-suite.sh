#!/usr/bin/env bash
# The Python tests under `tools/` that no CI job ran.
#
# Why an explicit list: `tools/` held 106 test files and the CI named
# **25** of them (measured 2026-12-12 by reading `ci.yml`: six modules
# named outright, plus three `unittest discover` directories). The other
# **81** were never run, and they are not all green.
#
# Re-measured 2027-01-02 (D3.1 Nano follow-up, MiniMax-H3 and Majorana 1):
# `tools/` holds **139** test files and this script
# covers **139** of them. The D3 Nano converter/oracle tests, the D3.1 Nano
# oracle tests, the two Search-ASR tests
# (`tools/converter/search_asr/test_convert_search_asr.py`,
# `tools/oracle/search_asr/test_compare_trace.py`), the three MiniMax-H3
# tests (`tools/converter/minimax_h3/test_convert.py`,
# `tools/oracle/minimax_h3/test_cli.py`,
# `tools/oracle/minimax_h3/test_compare.py`), the D3 Nano converter test
# (`tools/converter/d3_nano/test_convert.py`) and the two Majorana 1
# converter tests (`tools/converter/majorana_1/test_convert.py`,
# `tools/converter/majorana_1/test_materialize.py`) were run first and passed.
#
# `scripts/tools_test_audit.py --check` is the gate that keeps it that way:
# a new test file under `tools/` has to be added here, and the audit says
# so instead of letting it rot.
#
# Two runners, because the three groups import each other differently:
#
# * the **converter** files import each other as `tools.converter....`, so
#   they are collected by **pytest**. Three of them are pytest style
#   (`@pytest.mark.parametrize`, `tmp_path`), and under unittest they
#   either collected nothing at all or ran one case out of many; pytest
#   runs the unittest style classes as well, and finds **442** tests where
#   unittest found 371. `--import-mode=importlib` is required: several
#   directories hold a `test_convert.py`, and the default import mode
#   cannot import two modules with the same basename.
# * the **oracle** directories whose helpers use relative imports
#   (`from .oracle import ...`) or package imports
#   (`from tools.oracle.<dir>.<module> import ...`) also go to pytest: a
#   relative import needs
#   a package, and pytest imports them as `tools.oracle.<dir>.<module>`.
# * the other **oracle** directories import their siblings by bare name
#   (`import check`), which needs the directory on `sys.path` -- that is
#   what `unittest discover -s <dir>` does, and pytest cannot do it
#   without putting every directory on `sys.path` at once (which would
#   make the same basename in two directories collide).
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
# `scripts/tools_test_audit.py --check` is the gate that says so.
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
tools/converter/abot_world_iris/test_contract.py
tools/converter/abot_world_iris/test_convert.py
tools/converter/ace_music/test_convert_ace_music.py
tools/converter/aion/test_convert.py
tools/converter/arktts/test_convert_arktts.py
tools/converter/astronex_world/test_convert_astronex_world.py
tools/converter/bge/test_convert_bge.py
tools/converter/bge/test_convert_bge_visual.py
tools/converter/breeze/test_convert_breeze.py
tools/converter/breeze/test_convert_breeze_plain.py
tools/converter/clm/test_convert_clm.py
tools/converter/confucius4_t3po/test_convert.py
tools/converter/d3_nano/test_convert.py
tools/converter/d3_turbo/test_convert.py
tools/converter/dots/test_convert_dots_tts.py
tools/converter/dots_scribe/test_convert_dots_scribe.py
tools/converter/drama3/test_convert.py
tools/converter/dreamx/test_convert_dreamx_creator.py
tools/converter/edge0/test_convert_edge0.py
tools/converter/edgeinstant/test_convert.py
tools/converter/fastframes_l/test_convert.py
tools/converter/flung/test_convert.py
tools/converter/flux3/test_convert_flux3.py
tools/converter/gliner/test_convert_boundary.py
tools/converter/gliner/test_convert_gliner.py
tools/converter/idol/test_convert_idol.py
tools/converter/inkling2_dspark/test_convert_inkling2_dspark.py
tools/converter/kandinsky_imagesr/test_convert.py
tools/converter/kreflux_reward/test_convert.py
tools/converter/laya/test_convert_laya.py
tools/converter/mage_flow/test_convert_mage_flow.py
tools/converter/mage_flow/test_convert_qwen3vl_vision.py
tools/converter/mage_vl/test_convert_mage_vl.py
tools/converter/majorana_1/test_convert.py
tools/converter/majorana_1/test_materialize.py
tools/converter/ming_image/test_convert_ming_image.py
tools/converter/minicpm5_moe/test_convert.py
tools/converter/minimind/test_convert_minimind2moe.py
tools/converter/minimind/test_convert_minimind3.py
tools/converter/minimax_h3/test_convert.py
tools/converter/neohorse/test_convert_neohorse.py
tools/converter/neutrino2/test_convert.py
tools/converter/ocria/test_convert_ocria.py
tools/converter/ocria/test_convert_ocria_layout.py
tools/converter/ovisocr3/test_convert_ovisocr3.py
tools/converter/paddleocr_vl/test_convert.py
tools/converter/physbrain/test_convert_physbrain.py
tools/converter/pivo/test_convert_pivo.py
tools/converter/pjit/test_convert_pjit.py
tools/converter/qwen4exp/test_convert.py
tools/converter/qwen_drive/test_convert_qwen_drive.py
tools/converter/search_asr/test_convert_search_asr.py
tools/converter/sensenova_loop/test_convert.py
tools/converter/sensenova_u1/test_convert_sensenova_u1.py
tools/converter/sophon_realtime/test_bundle.py
tools/converter/sophon_realtime/test_code2wav.py
tools/converter/sophon_realtime/test_convert.py
tools/converter/sophon_realtime/test_talker.py
tools/converter/thx02/test_convert_thx02.py
tools/converter/timestral/test_convert_timestral.py
tools/converter/underdog_woof/test_convert_underdog_woof.py
tools/converter/unimerge/test_convert.py
tools/converter/unlimited_ocr/test_convert.py
tools/converter/utils/test_bf16_q8_0.py
tools/converter/utils/test_kquants.py
tools/converter/utils/test_model_metadata.py
tools/converter/utils/test_quantize_gguf.py
tools/converter/vibevoice/test_convert_vibevoice_asr.py
tools/converter/vibevoice/test_convert_vibevoice_asr_original.py
tools/converter/voxcpm2/test_convert.py
tools/converter/wall_brain/test_convert.py
tools/converter/wan21/test_convert.py
tools/converter/wevisone_vl/test_convert_wevisone_vl.py
tools/converter/yue2/test_convert_yue2.py
LIST

# Oracle tests using package imports. Relative imports (`from .oracle
# import ...`) only resolve when the directory is imported as
# a package, and `unittest discover -s <dir>` imports it as a *top level*
# module -- so it fails with "attempted relative import with no known
# parent package". pytest imports it as `tools.oracle.<dir>.<module>`, which
# is a package, so it works.
pytest_dirs=()
while read -r name; do
  pytest_dirs+=("$name")
done <<'PYTEST_DIRS'
tools/oracle/abot_world_iris
tools/oracle/confucius4_t3po
tools/oracle/idol
tools/oracle/minimax_h3
tools/oracle/motubrain2
tools/oracle/search_asr
tools/oracle/shared
tools/oracle/sophon_realtime
tools/oracle/thx02
tools/oracle/unimerge
tools/oracle/wall_brain
PYTEST_DIRS

# The oracle directories whose tests import their siblings by **bare** name
# (`import check`, `from verify import ...`). That needs the directory on
# `sys.path`, which is what `unittest discover -s <dir>` gives.
unittest_dirs=()
while read -r name; do
  unittest_dirs+=("$name")
done <<'UNITTEST_DIRS'
tools/oracle/arktts
tools/oracle/astronex_world
tools/oracle/bge
tools/oracle/breeze
tools/oracle/d3_turbo
tools/oracle/dory
tools/oracle/drama3
tools/oracle/fastframes_l
tools/oracle/flux3
tools/oracle/holo4
tools/oracle/hy_simulmt
tools/oracle/kandinsky-imagesr
tools/oracle/laya
tools/oracle/lfm3
tools/oracle/mage_vl
tools/oracle/ming_image
tools/oracle/minicpm5_moe
tools/oracle/minicpmv
tools/oracle/nemotron_reuse
tools/oracle/neutrino2
tools/oracle/pjit
tools/oracle/qwen35
tools/oracle/qwen_image_2_1
tools/oracle/sage_a15
tools/oracle/sensenova_loop
tools/oracle/timestral
tools/oracle/unlimited_ocr
tools/oracle/vela3
tools/oracle/wan21
UNITTEST_DIRS

status=0
"$python_bin" -m pytest -q --import-mode=importlib "${files[@]}" "${pytest_dirs[@]}" "$@" || status=1
for dir in "${unittest_dirs[@]}"; do
  "$python_bin" -m unittest discover -s "$dir" -p 'test_*.py' || status=1
done
exit $status
