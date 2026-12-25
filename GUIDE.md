# Tuff guide

1. [Build the engine](#1-build-the-engine)
2. [Get and convert the weights](#2-get-and-convert-the-weights)
3. [Run the server](#3-run-the-server)
4. [Use it from a program](#4-use-it-from-a-program)
5. [Settings](#5-settings)
6. [Problems](#6-problems)

Type all commands in PowerShell, in the folder of this repository.

## 1. Build the engine

Install these first:

- [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) (Community is enough) with the workload **Desktop development with C++**.
- The [CUDA toolkit](https://developer.nvidia.com/cuda-toolkit-archive), version **12.6 to 12.9**. CUDA 13 does not support the V100.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and the server's packages.

Then:

```powershell
.\build-windows.cmd
uv sync --python 3.14
```

The first command makes `bin\basalt.exe`. It compiles 6 files at a time; with little RAM, use a smaller number: `.\build-windows.cmd 3`.
The second makes the `.venv` folder. The converter needs Python 3.14, so keep that number.

If CUDA is in an unusual folder, name it before building:

```powershell
$env:CUDA12 = 'D:\CUDA\v12.9'
```

## 2. Get and convert the weights

The converter needs two files:

| File | Size | From |
|---|--:|---|
| `NemoChonk-Nano-95B-A7B-Compact.strata` | 38.2 GB | [strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) |
| `Mistral-5-Nano-Preview-MXFP4.basalt` | 59.2 GB | [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) |

Why both? The compressed experts come from the first file. The main layers, the tokenizer and the settings come from the second.

Download them into a `models` folder:

```powershell
uv tool run --from huggingface-hub hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata NemoChonk-Nano-95B-A7B-Compact.strata --local-dir models
uv tool run --from huggingface-hub hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Convert:

```powershell
.\.venv\Scripts\python.exe tools\convert_compact.py models\NemoChonk-Nano-95B-A7B-Compact.strata models\Mistral-5-Nano-Preview-MXFP4.basalt models\Mistral-5-Nano-Compact.basalt
```

This writes `Mistral-5-Nano-Compact.basalt` (44.3 GB). The two source files are only read.

The converter rearranges the weights without compressing them again, and it checks its own work: every rearranged matrix is put back and
compared with the source, and every section of the finished file is read again. If anything differs, it stops with an error. It has
succeeded when the last line says `all ... section hashes agree`.

If it stops halfway, delete `Mistral-5-Nano-Compact.basalt.partial` and start again. After a successful conversion the server needs only
the new file, so you can delete the two downloads.

To use fewer processor cores, add `--workers 2` (the default is 4).

**This conversion was tested with one version of each file.** Their SHA-256 values are below. If a publisher changes a file, the converter
may refuse it.

```text
27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812  NemoChonk-Nano-95B-A7B-Compact.strata
a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200  Mistral-5-Nano-Preview-MXFP4.basalt
```

To check a file: `Get-FileHash models\NemoChonk-Nano-95B-A7B-Compact.strata`

## 3. Run the server

Close other programs that use the graphics card, then:

```powershell
.\start-mistral5.ps1
```

If Windows refuses to run the script, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-mistral5.ps1
```

When it is ready, it shows the address and the model name. The server keeps running after you close the window.

| Command | What it does |
|---|---|
| `.\start-mistral5.ps1 -Action status` | Shows whether it is running |
| `.\start-mistral5.ps1 -Action key` | Shows the API key |
| `.\start-mistral5.ps1 -Action stop` | Stops it |

The first start makes an API key and saves it in `api-key.txt`. Anyone who has this key can use your server. `.gitignore` keeps the file
out of the repository, so do not add it by hand.

## 4. Use it from a program

Any program that works with the OpenAI API can use the server:

- Address: `http://127.0.0.1:8099/v1`
- Model: `mistral-5-nano`
- API key: the one shown by `-Action key`

A test from PowerShell:

```powershell
$key  = .\start-mistral5.ps1 -Action key
$body = @{ model = 'mistral-5-nano'; max_tokens = 2000; messages = @(@{ role = 'user'; content = 'What is the capital of France?' }) } | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod http://127.0.0.1:8099/v1/chat/completions -Method Post -ContentType 'application/json' -Headers @{ Authorization = "Bearer $key" } -Body $body
$r.choices[0].message.content
```

The model thinks before it answers, and its thoughts count as tokens. If an answer comes back empty, raise `max_tokens`.

## 5. Settings

| Option | Default | Meaning |
|---|---|---|
| `-Context` | 262144 | Longest conversation in tokens, from 1,024 to 1,048,576 |
| `-Pack` | `models\Mistral-5-Nano-Compact.basalt` | The model file |
| `-Port` | 8099 | The server's port |
| `-Gpu` | 0 | The card's number in `nvidia-smi` |
| `-Lan` | off | Lets other devices in your network connect, with the same key |

**Context and RAM.** A larger context takes room on the card, so more of the model moves to system RAM. On the test PC the model took about
12.5 GiB of RAM with 32,768 tokens and 17.7 GiB with 1,048,576. Leave about 3 GiB more for Windows. If there is too little RAM, the server
still starts, but it reads part of the model from the drive and answers more slowly.

**Safety with `-Lan`.** The connection is not encrypted. Use it only in a network you trust, and do not open the port to the internet.
Giving other people access to the model can also need a licence from Mistral: see [NOTICES.md](NOTICES.md).

**The original MXFP4 weights.** Tuff also runs `Mistral-5-Nano-Preview-MXFP4.basalt`: give its place with `-Pack`. Its answers are
closer to the original model, but it needs about 15 GB more memory, so on a PC with 32 GB of RAM part of it is read from the drive.

## 6. Problems

| Message or problem | What to do |
|---|---|
| `The CUDA toolkit 12.6, 12.7, 12.8 or 12.9 is needed` | Install one of these versions. It can stay beside CUDA 13. |
| The build stops with `out of memory` or `out of heap space` | Build fewer files at a time: `.\build-windows.cmd 2` |
| `cublas64_12.dll` is not found | Add the CUDA toolkit's `bin` folder to `PATH`, or copy `cublas64_12.dll` and `cublasLt64_12.dll` from there into this repository's `bin` folder |
| `this converter needs Python 3.14 or newer` | Run `uv sync --python 3.14`, then use `.\.venv\Scripts\python.exe` as shown above |
| `not Strata Compact for this model` | The first file must be the Compact one, not Ultra |
| `MXFP4 matrix differs from the base pack` | The two files do not belong together, or a download is damaged: compare the SHA-256 values |
| `a Strata Compact pack needs a CPU with AVX-512 VNNI` | This processor cannot run Compact |
| The server does not start | Read `logs\server.err` and `logs\server.log`. Often another program holds the card's memory: check with `nvidia-smi` |
| Answers are slow | Start with a smaller `-Context` and close other programs to free RAM |

### For developers

`.\build-windows.cmd 6 tests` also builds two test programs, which compare the Compact calculations with a slow double-precision reference
on real weights:

```powershell
.\build\mistral5_compact_test.exe models\Mistral-5-Nano-Compact.basalt models\Mistral-5-Nano-Preview-MXFP4.basalt
.\build\mistral5_dense16_test.exe models\Mistral-5-Nano-Compact.basalt
```

The documents in [docs](docs) are Basalt's own. They describe the original version, so some of their commands and requirements (Blackwell
cards, CUDA 13) do not apply here.
