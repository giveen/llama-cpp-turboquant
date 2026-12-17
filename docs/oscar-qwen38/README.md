# Qwen3.8-27B coherence baseline

2026-12-17, branch `oscar`, commit `e7cc26996`. See the [OSCAR2 review](../../OSCAR-REVIEW.md) and [rendered prompts and all 136 visible responses](responses.md).

**Use 512 as a provisional comparison point and keep 2048 as a regression case.** OSCAR2 produced readable answers on the original GGUF. It consistently returned the wrong shipment details at 2048 on one long prompt. No slash loops or obvious repetitive collapse appeared. This small sample cannot establish long-context reliability or a general advantage over Turbo2.

## What changed with microbatch size

The [2,666-token ledger](responses.md#long_ledger) requested three rows out of 141. Every run returned `009 | 12 | 3817` and `139 | 12 | 8871` correctly. The middle row should read `023 | 6 | 8199`.

| Maximum microbatch | F16 | Turbo2 | OSCAR2 |
| ---: | --- | --- | --- |
| 64 | Correct | Correct | Correct |
| 256 | Correct | Correct | Correct |
| 512 | Correct | Correct | Correct in 3/3 |
| 2048 | Correct | Correct | `023 &#124; 13 &#124; 2420` in 3/3 |

The initial sweep ran each case once. Four fresh OSCAR2 runs alternated 2048 and 512 twice. The repeats establish reproducibility for this input and greedy decoder. They do not distinguish a cache implementation error from numerical variation or quantization effects.

## All tasks

Counts cover the four microbatch settings per cache, excluding repeats. Each row has its own criterion.

| Criterion | F16 | Turbo2 | OSCAR2 |
| --- | ---: | ---: | ---: |
| Capital, Paris | 4/4 | 4/4 | 4/4 |
| Arithmetic, 751 | 4/4 | 4/4 | 4/4 |
| Count 1 through 10 | 4/4 | 4/4 | 4/4 |
| Factorial loop and negative input check, visual review only | 4/4 | 4/4 | 4/4 |
| Scripted conversation, Pixel to Reno on Friday by train | 4/4 | 4/4 | 4/4 |
| 725-token ledger, exact rows | 4/4 | 4/4 | 4/4 |
| 2,666-token ledger, exact rows | 4/4 | 4/4 | 3/4 |
| Marbles with thinking, 16/25 | 4/4 | 4/4 | 4/4 |
| Moving crew email, thinking off, current facts present | 4/4 | 4/4 | 4/4 |
| Moving crew email, thinking on, finished within 640 tokens | 0/4 | 0/4 | 2/4 |
| Lighthouse story, reached end of generation within 512 tokens | 3/4 | 3/4 | 4/4 |
| Lighthouse story, met 220-260 word request | 0/4 | 0/4 | 0/4 |

OSCAR2 added an integer type check to the factorial function at every size. All stories exceeded the word target. F16 and Turbo2 hit the cap at 64. Readable prose sometimes had inconsistent plot details.

### Email cutoffs

The crew needed Jonah, Friday at 14:30, the east entrance, 12 remaining crates of books, and confirmation that six glass crates had already arrived separately. The requested signature was Robin. Some answers also mentioned the closed west entrance despite the request to omit superseded plans.

| Maximum microbatch | F16 with thinking | Turbo2 with thinking | OSCAR2 with thinking |
| ---: | --- | --- | --- |
| 64 | Only "Hi Cedar moving crew" | Empty | Complete |
| 256 | Empty | Empty | Empty |
| 512 | Empty | Empty | Complete |
| 2048 | Empty | Empty | Empty |

All nine empty answers reached the 640-token limit before the thinking block closed. The partial F16 answer also hit the limit. This explains why the visible output was empty without establishing whether more tokens would have produced a correct answer. The [thinking-enabled prompt](responses.md#handoff) has 2,243 tokens because the GGUF template adds an xhigh reasoning instruction. The [direct prompt](responses.md#direct) has 2,203 tokens. Both use literal backslash-n separators between notes. Both completed OSCAR2 emails included the requested facts.

## Run conditions

- NVIDIA RTX 5090, CUDA, flash attention, original `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf`, no baked rotation. Build stamp `f40b1fd26` has the same engine sources as the baseline commit.
- Python ctypes harness using the llama C API, GGUF chat template rendered with Jinja2, fresh 4,096-token context per answer, one sequence, logical batch 2,048. Feed consecutive chunks up to 2,048 tokens, then decode one token at a time by greedy argmax until end of generation or the listed limit. Only marbles and the thinking-enabled email use thinking.
- Set both K and V to the named type. Set `TURBO_AUTO_ASYMMETRIC=0` and `TURBO_LAYER_ADAPTIVE=0`. Leave rotation overrides unset. OSCAR2 uses the mandatory F16 window with `LLAMA_KV_HP_SINK=64` and `LLAMA_KV_HP_RECENT=256`. Turbo2 had no equivalent window. This compares deployed configurations and cannot isolate the codec alone.
- Microbatch is an upper bound. Short inputs may fit a single microbatch and remain entirely inside OSCAR2's protected window. These tests measure visible behavior. They provide no throughput, perplexity or KL comparison.

## Next checks before engine changes

1. Replay the long ledger at 512 and 2048 using identical answer prefixes. Compare logits at the first differing token against F16 and Turbo2. Vary the row position and prompt length around chunk boundaries.
2. Repeat at 8K, 16K, 32K and 64K where memory permits. Include sustained generation and give thinking enough budget to reach a visible answer.
3. Compare equal F16 protection across codecs if supported. The current branch requires the OSCAR2 window. A no-window control would need a separate experimental build.
