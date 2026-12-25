# Notices

This file says where the code and the weights of Tuff come from and which conditions apply. It summarises the licences in plain words. If the
summary and a licence differ, the licence counts. This is not legal advice.

- [1. The code](#1-the-code)
- [2. The model weights](#2-the-model-weights)
- [3. If you share a converted model file](#3-if-you-share-a-converted-model-file)
- [4. NVIDIA files](#4-nvidia-files)
- [5. Names and responsibility](#5-names-and-responsibility)

## 1. The code

Tuff is a modified version of other people's work, published under the same MIT licence as the original.

| Work | Authors | Licence | Used here for |
|---|---|---|---|
| [Basalt](https://github.com/jesdga95/basalt) 0.10.0 | Copyright (c) 2026 Jesús Gulfo | MIT | The engine, the server and the tools: nearly all of the code |
| [Lapilli](https://github.com/chris83-dev/lapilli-v100) | Copyright (c) 2026 the Lapilli contributors (the V100 port) | MIT | The changes that make Basalt run on a V100, and later fixes |
| [Strata](https://github.com/Niko1221/Strata) | Copyright (c) 2026 Niko1221 and the Strata contributors | MIT | The S2_E8P and S3_K weight formats and the layout of `.strata` files. Basalt itself also comes from Strata |
| Other projects | See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) | MIT, Apache 2.0 and others | Parts of Basalt |

If you copy or change this code, keep [LICENSE](LICENSE), [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and this file with it.

**What was changed.** [CHANGES.md](CHANGES.md) lists every file that differs from Basalt 0.10.0. The main additions are the Compact experts
on the card (`src/models/mistral5/kernels/compact.cu`) and on the processor (`src/kernels/cpu/strata_cpu.cpp`), the FP16 main layers
(`src/models/mistral5/kernels/dense16.cu`) and the converter (`tools/convert_compact.py`).

**What was left out.** Basalt's GitHub workflows, container file, community results, donation links and contributor instructions, because
they belong to the original project.

## 2. The model weights

**This repository contains no weights.** The converter works on files that you download yourself:

| File | Made by | From |
|---|---|---|
| Mistral 5 Nano Preview (the original model) | Mistral AI | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Compact weights | The Strata project, from Mistral's model | [strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) |
| MXFP4 pack | jesdga (Basalt), from Mistral's model | [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) |

All three, **and the file you make with the converter**, are under the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md), a modified MIT
licence. The MIT licence of this code does not cover them. In short:

- You may use, change, convert, publish and sell the model.
- Every copy must carry Mistral's attribution notice ("2026 - Mistral") and the licence text.
- You need a **separate commercial licence from Mistral** before any use if you or an affiliated company
  - run a "Model as a Service" business, which means giving third parties access to the model, for example through an API, in a way that lets
    them control its inputs, parameters or training data; or
  - had more than 1 billion US dollars of revenue in total, with all affiliates, in any 12 months in a row.
- These two cases have exceptions, for example for short internal tests. Read section 3 of the licence.
- The model and its answers come without any warranty.

**Running the server for other people.** Using the model yourself is not the same as offering it to others. Before you give third parties
access to your server, read the "Model as a Service" part of the licence, and ask Mistral if you are not sure: <https://mistral.ai/contact/>

## 3. If you share a converted model file

The licence allows it under the conditions above. Do this:

1. Put Mistral's complete `LICENSE.md` beside the file.
2. Choose "other" as the licence on the model page and link to Mistral's licence. Do not label the file MIT or Apache.
3. Say who made what. You can use this text:

> **Mistral 5 Nano Compact for Tuff, a modified Basalt for the Tesla V100 (unofficial conversion)**
>
> Original model: Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B-Preview), 2026 - Mistral, under the Mistral 5 Ecosystem Open-Weight License
> (see LICENSE.md).
>
> Compact quantization of the experts: the Strata project (strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata).
> Main layers and tokenizer: jesdga's Basalt pack (jesdga/Mistral-5-Nano-Basalt).
>
> Changes: the two files were combined and rearranged for this engine, without compressing the weights again. The Compact weights are
> strongly compressed, so the answers differ from the original model's.
>
> This is not an official release of Mistral AI, Strata or Basalt, and they did not check it.

GitHub refuses files over 100 MB, so a model file belongs on a site such as Hugging Face.

## 4. NVIDIA files

This repository contains no NVIDIA files. Building needs the CUDA toolkit, which has its own licence from NVIDIA. If you publish finished
programs together with NVIDIA's libraries (for example `cublas64_12.dll`), check the redistribution part of the
[CUDA licence](https://docs.nvidia.com/cuda/eula/index.html) first. A finished `basalt.exe` also contains NVIDIA's static runtime library.

## 5. Names and responsibility

Basalt, Lapilli, Strata, Mistral, NVIDIA, Tesla and CUDA are names or trademarks of their owners. They are used here only to say where things come
from and what works together. Tuff is not connected with, approved by or supported by any of them.

The software comes "as is", without any warranty, as the MIT licence says.
