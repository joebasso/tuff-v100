# Tuff: Mistral 5 Nano Compact on the Tesla V100

**Tuff 0.1.0** is an unofficial, modified version of [Basalt](https://github.com/jesdga95/basalt) 0.10.0 for the NVIDIA Tesla V100. It runs
Mistral's **Mistral 5 Nano Preview** (95B parameters, about 7B active per token) with the small **Compact** weights published by
[Strata](https://github.com/Niko1221/Strata), and it includes the converter that prepares them.

With Compact weights, the parts of the model that do not fit on a 32 GB card fit in about 12 to 18 GiB of system RAM, so nothing has to
be read from the drive while the model answers.

The name follows Basalt and Lapilli: tuff is the rock that forms when volcanic ash is pressed compact. The program itself is still called
`basalt.exe`, and the model files still end in `.basalt`.

- [GUIDE.md](GUIDE.md): build it, convert the weights, run the server, solve problems
- [NOTICES.md](NOTICES.md): where the code and the weights come from, and the conditions for using and sharing them
- [CHANGES.md](CHANGES.md): the files that differ from Basalt 0.10.0

**No model weights are included.** You download them from their publishers and convert them on your own PC.

## What it adds to Basalt

- The V100 port of Basalt, taken from [Lapilli](https://github.com/chris83-dev/lapilli-v100) (Basalt itself needs a Blackwell card).
- Compact experts (Strata's S2_E8P and S3_K formats, 2 and 3 bits per weight) on the V100 and on the CPU.
- Faster prompt reading on the V100, by running the main layers in FP16.
- `tools/convert_compact.py`, the converter.

## Requirements

| | |
|---|---|
| Graphics card | One Tesla V100 with 32 GB |
| Processor | x86-64 with AVX-512 VNNI (for example AMD Zen 4 or Intel Ice Lake, or newer) |
| System RAM | 32 GB recommended |
| Drive | About 145 GB free for the conversion; the finished model takes 44.3 GB |
| System | Windows 10 or 11, 64-bit |

Tested on one PC only: V100 PCIe 32 GB (250 W, PCIe 3.0 x4), Ryzen 7 7840HS, 32 GB RAM, Windows 11, CUDA 12.9, Visual Studio 2022.
Linux, the 16 GB V100 and other cards have not been tested.

## Measured on that PC

| | |
|---|---|
| Writing, short conversation | 62 to 66 tokens/s |
| Writing after 29,000 tokens | about 50 tokens/s |
| Writing after 98,000 tokens | about 37 tokens/s |
| Reading 29,371 tokens | 33.5 s |
| Reading 98,490 tokens | 203 s |
| Largest context that loads | 1,048,576 tokens (the longest prompt really read was 98,490) |

**Accuracy.** Compact is a strong compression, and it changes the model's answers. On 1,536 positions in 8 conversations, compared with
the original model:

| | Distance from the original (KL, lower is better) | Same most likely word |
|---|--:|--:|
| Compact in Tuff | 0.230 | 83.0% |
| Compact in Strata's engine | 0.218 | 82.9% |
| MXFP4 weights (59 GB) in Tuff | 0.008 | 95.8% |

So the loss comes from the Compact weights, not from the conversion. In one run of a 100-problem test, Compact solved 97 and MXFP4 solved
96, which shows no difference on that kind of task. If you need answers closest to the original, use the MXFP4 pack: Tuff reads it
too, but it needs more memory.

## Comparison

| | Tuff 0.1.0 | Strata 0.1.93 | Lapilli 0.17 | Basalt 0.10.0 |
|---|---|---|---|---|
| Runs on a Tesla V100 | Yes | Yes, marked experimental | Yes | No |
| Runs Mistral 5 Nano on a V100 | Yes | Yes | No | No |
| Runs other models | Not tested | Yes | Yes | Yes |

Tuff and Strata with the Compact weights, on the PC above:

| | Tuff | Strata | Faster or better |
|---|--:|--:|---|
| Writing, short conversation | 62 to 66 tokens/s | 70 to 72 tokens/s | Strata |
| First word after a prompt of about 650 tokens | 2.7 to 3.1 s | 1.4 to 1.5 s | Strata |
| First word after a prompt of about 3,900 tokens | 3.4 s | 6.0 s | Tuff |
| Problems solved, of 100 | 97 | 96 | No real difference |

These are one to three runs of each test, so small differences mean little. The 100 problems were run on a slightly older Strata version. Strata
was set to work without its drafter, which was faster on this PC. Longer prompts were not timed on Strata.

In short: for long prompts, try Tuff. For short chats, Strata is faster. For other models on a V100, use Lapilli or Strata.

## Limits

- Only Mistral 5 Nano is built and tested here.
- Compact runs on one card only.
- The start script serves one request at a time and turns off pictures and speculative decoding, which were not tested with Compact.

## Licence

The code is under the MIT licence (see [LICENSE](LICENSE)). Parts of it have other authors and licences, listed in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The model weights have their own licence with extra conditions: read
[NOTICES.md](NOTICES.md) before you use the model in a business or share the converted file.

Tuff is not made, checked or supported by the Basalt, Lapilli or Strata projects, Mistral AI or NVIDIA. Please report problems with
Tuff here, not to them.
