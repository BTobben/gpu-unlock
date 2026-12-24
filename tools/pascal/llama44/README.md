# Pascal GTX 1070 inference baseline

**A measured llama.cpp/CUDA profile for one 8 GiB GeForce GTX 1070.** The
priority is agreement with stock llama.cpp. This work does not unlock the GPU
or change the NVIDIA driver or firmware. The repository's kernel-module unlock
is a separate project for supported RTX cards.

[Performance](#qwen35-4b-performance) · [Output checks](#output-checks) ·
[Limits](#limits-of-this-baseline) · [Reproduce](#reproduce) ·
[Release](https://github.com/BTobben/gpu-unlock/releases/tag/pascal-gtx1070-baseline-v1.0.0)

---

## Qwen3.5-4B performance

The final phase 44 run compared Qwen3.5-4B Q4_0 against stock llama.cpp
b13525 on the same GTX 1070. Both profiles used the same model and test
prompts. Speeds are tokens per second.

| Input | Stock generation | Phase 44 generation | Stock API | Phase 44 API |
| --- | ---: | ---: | ---: | ---: |
| 8K tokens | 46.40 | 54.24 | 34.72 | 49.10 |
| 16K tokens | 43.66 | 50.72 | 31.01 | 45.20 |

Generation starts at the second output token. API speed includes the first
token and stream completion. Phase 44 improved generation by 16.9% at 8K and
16.2% at 16K in this run. The API did not sustain 50 tokens/s. Background
load and disk cache can affect timings; these figures are measurements, not
guaranteed speeds.

The [full phase 44 report](results/afsluiting.md) includes the method,
earlier profiles, hardware readings and broader model results.

## Output checks

For the phase 44 run, all 14 checked answers per profile matched the stock
reference. A separate comparison found all 50,160,640 checked FP32 scores per
profile identical. Joint verification of two and four known candidate tokens
also matched serial logits and the stored final state. These checks cover the
recorded inputs and settings; they do not prove exact output for every prompt
or model.

Flint v1.1 UD-IQ2_XXS was checked separately using **stock llama.cpp on both
sides**. One server used native auto-fit; three fresh servers used the same
effective CPU/GPU placement pinned. This tests placement reproducibility,
not phase 44 speed or the quality of Flint's quantized weights.

| Flint input | Final answers matching stock | Cache-building replies matching stock | Lowest free GPU memory |
| ---: | ---: | ---: | ---: |
| 8K | 9/9 | — | 679 MiB |
| 16K | 9/9 | — | 597 MiB |
| 32K | 9/9 | 189/189 | 215 MiB |

The comparison requires the same prompt, token IDs, text, stop reason, cache
path and effective placement. [Machine-readable results](results/flint-placement-32k.json)
and the [verifier](validation/verify_flint_placement.py) are included.

## Limits of this baseline

- The phase 44 performance claim is limited to Qwen3.5-4B Q4_0, llama.cpp
  b13525 and the tested GTX 1070. Other models in the [broader test
  report](results/grenstest.md) were mostly run with stock llama.cpp.
- Identical output from the same quantized GGUF does not establish agreement
  with an unquantized model. Free-form instruction following still needs
  application-level checks; see the [final report](results/afsluiting.md).
- Flint at 64K with the **same fixed placement** was not run. llama.cpp
  projected 7,435 MiB of CUDA memory when 7,029 MiB was free in the measured
  desktop session. [Feasibility data](results/flint-placement-64k-feasibility.json)
  records the estimate; it is not an output-comparison result.

## Reproduce

The tagged source contains the CUDA code, validation scripts, model hashes
and summarized results. The release ZIP also includes checked Linux x64
phase 44 binaries and a checksum file. GGUF files, the llama.cpp runtime,
NVIDIA drivers and firmware are not bundled.

Use the pinned llama.cpp b13525 runtime and the documented model hashes.
Follow the [setup and test commands](results/reproduceren.md) to start the
local API or rerun the comparisons. The server binds to `127.0.0.1` and
requires a local API key file. The reference checks keep the tested model
and quantization identical on both sides.
