# Changes against Basalt 0.10.0

The files in Tuff that differ from [Basalt](https://github.com/jesdga95/basalt) 0.10.0, changed in December 2026. The changes come from the
[Lapilli](https://github.com/chris83-dev/lapilli-v100) V100 port and from Tuff itself.

## Changed files (74)

- `.gitattributes`
- `.gitignore`
- `CMakeLists.txt`
- `LICENSE`
- `README.md`
- `cmake/core_libs.cmake`
- `cmake/cpu_prefill_libs.cmake`
- `cmake/requirements.cmake`
- `cmake/target_arch.cmake`
- `cmake/tests_host.cmake`
- `cmake/tests_runs_kernels.cmake`
- `include/basalt/core/cuda_cc.hpp`
- `include/basalt/core/expert_tier.hpp`
- `include/basalt/kernels/native_mmvq.hpp`
- `include/basalt/platform/system.hpp`
- `include/basalt/prefill/moe_mxfp8.hpp`
- `serve/api/anthropic.py`
- `serve/api/responses.py`
- `serve/engine/process_batch.py`
- `serve/frontend.py`
- `serve/handler.py`
- `serve/handler_chat.py`
- `serve/handler_raw.py`
- `serve/models/mistral5.py`
- `serve/monitor.py`
- `serve/prompt.py`
- `serve/security.py`
- `serve/tests/test_grammar.py`
- `serve/tests/test_parallel.py`
- `serve/tests/test_queue_keepalive.py`
- `serve/tests/test_responses.py`
- `serve/tests/test_router.py`
- `serve/tests/test_text_prompt.py`
- `serve/tests/test_tool_result_images.py`
- `serve/util/text.py`
- `src/kernels/cpu/native_expert.cpp`
- `src/kernels/cuda/exl3_kernels.cu`
- `src/kernels/cuda/exl3_rows.cuh`
- `src/kernels/cuda/fp4_cvt.cuh`
- `src/kernels/cuda/iq_kernels.cu`
- `src/kernels/cuda/iq_kernels_mma.cuh`
- `src/kernels/cuda/mx_mma.cuh`
- `src/kernels/cuda/mxfp4_cpasync.cuh`
- `src/kernels/cuda/native_mmvq_mx.cu`
- `src/models/mistral5/experts.cpp`
- `src/models/mistral5/kernels/ops.cu`
- `src/models/mistral5/kernels/sdsa.cu`
- `src/models/mistral5/kernels/sdsa_attend.cuh`
- `src/models/mistral5/kernels/streams.cu`
- `src/models/mistral5/mistral5.cmake`
- `src/models/mistral5/model.cpp`
- `src/models/mistral5/pack.cpp`
- `src/models/mistral5/pack.hpp`
- `src/models/mistral5/prompt.cpp`
- `src/models/mistral5/prompt.hpp`
- `src/models/mistral5/session.cpp`
- `src/models/mistral5/session_forward.cpp`
- `src/models/mistral5/session_internal.hpp`
- `src/models/mistral5/session_prompt.cpp`
- `src/platform/system.cpp`
- `src/prefill/mmq/mma.cuh`
- `src/prefill/mmq/mmq.cuh`
- `src/prefill/mmq/mmq_common.cuh`
- `src/prefill/mmq/mmq_host.cu`
- `src/prefill/mmq/mmq_load_tiles.cuh`
- `src/prefill/moe_mmq.cu`
- `src/prefill/moe_mxfp8.cu`
- `src/program/serve/protocol.cpp`
- `src/program/serve/request_parse.cpp`
- `src/program/serve/session_request.cpp`
- `src/program/serve/slot_window.cpp`
- `tests/kernels/mmvq_mx_parity.cu`
- `tests/kernels/moe_mxfp8_test.cpp`
- `tools/quality_suite/basalt_score.py`

## New files (31)

- `CHANGES.md`
- `GUIDE.md`
- `NOTICES.md`
- `build-windows.cmd`
- `include/basalt/kernels/dense16.hpp`
- `include/basalt/kernels/dense_decode.cuh`
- `include/basalt/kernels/mma884.cuh`
- `include/basalt/kernels/mx_half_decode.cuh`
- `include/basalt/kernels/strata.hpp`
- `include/basalt/kernels/volta_compat.cuh`
- `include/basalt/kernels/volta_sm100.hpp`
- `include/basalt/kernels/volta_smem.hpp`
- `serve/tests/test_half_emoji.py`
- `src/kernels/cpu/strata_cpu.cpp`
- `src/kernels/cuda/mx_tiled.cuh`
- `src/kernels/cuda/native_mmvq_mx_tiled.cu`
- `src/kernels/cuda/volta_norm.cu`
- `src/models/mistral5/kernels/compact.cu`
- `src/models/mistral5/kernels/compact_test.cu`
- `src/models/mistral5/kernels/dense16.cu`
- `src/models/mistral5/kernels/dense16_test.cu`
- `src/models/mistral5/kernels/volta_prompt.cu`
- `src/prefill/mmq/mmq_dp4a_funcs.cuh`
- `src/prefill/mmq/mmq_dp4a_sizes.cuh`
- `src/prefill/mmq/mmq_hmma_funcs.cuh`
- `src/program/serve/draft_copy.hpp`
- `src/program/serve/stop_line.hpp`
- `start-mistral5.ps1`
- `tests/kernels/mmvq_mx_tiled_parity.cu`
- `tests/program/stop_and_drafts_test.cpp`
- `tools/convert_compact.py`

## Left out

- `.github/`, `docs/community/`, `docs/ci/` and `assets/donate/` (559 files)
- `.dockerignore`
- `AGENTS.md`
- `CMakePresets.json`
- `CONTRIBUTING.md`
- `Dockerfile`
