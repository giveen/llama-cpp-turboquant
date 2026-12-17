# OSCAR2 review and next experiments

Reviewed 2026-12-17 at `1ea82a4ef` on `oscar`. The [port log](OSCAR-PORT-STATUS.md) records the earlier experiments. This review separates those measurements from source inspection and a synthetic test.

**Recommendation. Keep the experiment, start with an ordinary GGUF, and establish attention correctness before optimizing CUDA.** The most useful comparison is OSCAR2 versus Turbo2 with the same F16 window. That isolates the value of the codec from the benefit of protecting recent tokens.

The [Qwen3.8-27B baseline](docs/oscar-qwen38/README.md) records 136 generations on an ordinary GGUF. OSCAR2 missed one shipment at microbatch 2048 in three attempts and retrieved it correctly at 512 in three attempts. See the [prompts and responses](docs/oscar-qwen38/responses.md) for the exact comparison.

## Can we use the original GGUF?

Yes for the data-free transform on supported CUDA paths. The model weights can stay unchanged. The [CUDA store](ggml/src/ggml-cuda/set-rows.cu#L1304) already centers and transforms each 128-value block. The [attention kernel](ggml/src/ggml-cuda/fattn-oscar2.cuh#L150) transforms Q, accounts for the K means and inverts the transform on the accumulated V output. The [F16 store](ggml/src/ggml-cuda/set-rows.cu#L1434) uses the matching basis. None of these operations needs a matrix from disk.

An ordinary GGUF is the first configuration to test. Use a fresh shell with rotation overrides unset, including `LLAMA_KV_NO_HADAMARD`. The CUDA code checks whether that variable exists, so even setting it to `0` skips the transform.

```sh
./build/bin/llama-cli -m original.gguf -ngl 99 -fa on -c 8192 \
    -ctk oscar2 -ctv oscar2 -p "What is the capital of France?" -n 32
```

This is a smoke test. The [missing rotation warning](src/llama-kv-cache.cpp#L325) refers to optional model tensors. It does not establish that the internal transform is absent. Check actual layer types and placement. [Dedicated CUDA dispatch](ggml/src/ggml-cuda/fattn.cu#L586) requires both caches to be OSCAR2 and K head width 128, 256 or 512. [CPU mixed attention](ggml/src/ggml-cpu/ops.cpp#L9228) aborts. Quality on a given model still needs measurement.

### Proposed implementation

1. **Default to the existing block transform.** Keep the fast transform in the store and attention kernels. No calibration, dense matrix or model conversion is needed. For 256- and 512-wide heads, independent 128-wide transforms differ from one full-head transform. Measure both if full-head mixing helps.
2. **Give each cache owner one explicit rotation configuration.** Resolve K and V separately at context creation and pass the choice to the graph and kernels. Log the source, dimensions and mode. Reject incompatible combinations. A global environment switch cannot express a model with pre-rotated K and ordinary V. Keep existing baked tensors as an explicit compatibility option.
3. **Support calibrated transforms only if they earn their cost.** Collect representative activations in an optional calibration pass, compute the matrices once, then keep them in backend buffers for the context lifetime. A small optional cache keyed by model fingerprint, layer mapping, dimensions, calibration recipe and version can amortize startup. Recompute on a mismatch. A fully in-memory mode can discard the matrices on exit. Neither approach requires rewriting the GGUF. Exact reproduction of a learned rotation requires its matrices or equivalent calibration data and procedure.
4. **Apply the same basis everywhere.** For a graph-managed rotation, apply the owner's K transform to post-RoPE Q and K, including every reader of shared K. Transform V before both stores and invert it per head before the output projection. Skip the corresponding internal transforms. Preserve the codec's mean corrections. Freeze the basis while any cached rows exist and check it on state restore.

Start with ordinary dense attention. Verify shared KV, sliding-window layers, hybrid models and cache reuse separately before claiming support. MLA needs its own validation because K and V can share storage.

## Findings that affect the old conclusions

### 1. Two transforms can remove the outlier spreading

The [data-free generator](scripts/oscar-rotation/generate_and_bake_rot.py#L138) builds a normalized Sylvester Hadamard matrix. [Qwen3](src/models/qwen3.cpp#L110) applies baked matrices before the cache store. For a 128-wide head, applying the same normalized Hadamard twice gives the identity. With mean subtraction between them, the second transform maps the centered vector back to the original coordinates with the first coordinate removed. Most outliers can therefore reappear just before quantization. This argument does not directly cover arbitrary learned rotations or larger heads.

A NumPy simulation gave the following normalized squared reconstruction errors. Lower is better.

| Input | Internal transform only | Baked H plus internal transform |
|---|---:|---:|
| Gaussian | 0.1167 | 0.1168 |
| Gaussian with channel 19 scaled by 20 | 0.1115 | 0.6349 |

Reproduce with Python and NumPy. This models the equations in floating point without FP16 metadata rounding, clipping or attention. It shows a failure mechanism, not how often it occurs in a real model.

```python
import numpy as np

rng = np.random.default_rng(22)
H = np.ones((1, 1))
for _ in range(7):
    H = np.block([[H, H], [H, -H]])
H /= np.sqrt(128)

def codec(x):
    mean = x.mean(axis=1, keepdims=True)
    a = (x - mean) @ H
    d = a.std(axis=1, keepdims=True)
    levels = np.array([-1.510257, -0.452734, 0.452734, 1.510257])
    codes = np.digitize(a / d, [-0.9814955, 0, 0.9814955])
    return (levels[codes] * d) @ H + mean

for scale in (1, 20):
    x = rng.normal(size=(2048, 128))
    x[:, 19] *= scale
    for y in (codec(x), codec(x @ H) @ H):
        print(scale, np.sum((x - y)**2) / np.sum(x**2))
```

### 2. Gemma 4 shared KV can mix coordinate systems

[Gemma 4](src/models/gemma4.cpp#L218) applies baked Q/K rotation and optional V rotation inside the KV-producing branch. The [reuse branch](src/models/gemma4.cpp#L268) passes an unrotated query and omits the V inverse. With a rotated owner this changes attention even with F16 storage. Resolve the [owning layer](src/llama-model.cpp#L2330) and use its transforms for every reader. Compare original and rotated F16 logits before attributing a difference to quantization. The historical impact is unknown.

### 3. Recent precision depends on prefill boundaries

[Slot selection](src/llama-kv-cache.cpp#L1704) uses the last position of each sequence in the microbatch. [Cache updates](src/llama-kv-cache.cpp#L1836) evict old F16 slots before attention. With positions 0-511 in one batch and defaults of 64 sink plus 256 recent, the F16 rows cover 0-63 and 256-511. At query 200, causal masking hides all of 256-511. Positions 64-200 are already INT2, although token-by-token processing would keep them in F16.

Define the recent window relative to each query. Use a slow per-query reference first. For batched prefill, retain prior recent rows and the current chunk's full-precision values until their last reader finishes. Select exactly one tier per visible position and commit the final ring state after attention. Measure temporary memory. Test multiple sequences sharing a stream because the [low-precision exclusion set](src/llama-kv-cache.cpp#L2548) is keyed by stream and position.

### 4. Calibration samples the wrong stage for its stated objective

The [callback](tools/oscar-calib/oscar-calib.cpp#L124) selects raw projection names including `Qcur` and `wqkv`. [Gemma 4](src/models/gemma4.cpp#L204) labels post-RoPE Q as `Qcur_pos`. [Qwen3](src/models/qwen3.cpp#L89) normalizes and applies RoPE after projection. Add explicit observation points immediately before rotation and check sample counts, head grouping, strides and covariance dimensions. The [layer-zero K check](tools/oscar-calib/oscar-calib.cpp#L260) measures CPU reconstruction only. A value near 0.117 cannot rule out errors in attention scores, masking, V or CUDA execution.

## Evidence and limitations

- Commit `1ea82a4ef` reports Gemma 4 mean KL divergence falling from 6.27 to 0.100 at 512 tokens with the F16 tier. The [port log](OSCAR-PORT-STATUS.md) also records 0.28. Preserve the exact command, model, corpus and revision with each result. The original rotated models and logs were unavailable for a rerun.
- The five [backend cases](tests/test-backend-ops.cpp#L10054) cover ordinary OSCAR2 attention with 96 or 256 KV rows. They do not execute the [mixed operation](src/llama-graph.cpp#L3000). A 128-token example fits entirely inside today's default F16 coverage. Allocating a 256K context for a short prompt does not exercise long history.
- [The shell suite](run_oscar_tests.sh#L60) hides CUDA, requests zero offloaded layers and ignores command failures. [The Python KL helper](scripts/oscar-rotation/kld_local_logit.py#L26) is a stub. [The C++ helper](kld_measure.cpp#L40) failed a syntax check against this branch's headers and [generates independent continuations](kld_measure.cpp#L84). After divergence the next-token distributions condition on different prefixes. These issues do not establish which tool produced the historical figures.
- The port log records about 52 tokens/s for OSCAR2 and 93 for F16 under different context allocations. Rebenchmark with equal populated histories. No new model quality or GPU speed measurements were made in this review.

## Memory tradeoff

[OSCAR2](ggml/src/ggml-common.h#L300) uses 36 bytes per 128 values versus 34 for Turbo2 and 256 for F16. The [F16 tier](src/llama-kv-cache.cpp#L567) duplicates rows already allocated in INT2. For one full-attention stream with N allocated rows and 320 F16 slots, the payload compression ratio is `256*N / (36*N + 256*320)`. This excludes padding, work buffers, weights and any extra rotation matrices.

| Allocated rows | 512 | 4096 | 8192 | 32768 | 131072 |
|---|---:|---:|---:|---:|---:|
| Compression vs F16 | 1.31x | 4.57x | 5.57x | 6.65x | 6.99x |

The asymptotic limit is 7.11x. Report actual per-layer allocations for sliding-window models. OSCAR2 needs a quality or throughput advantage to justify its larger payload relative to Turbo2.

## Order of work and decision points

1. **Build a trustworthy reference.** Use fixed token IDs and saved F16 logits with `llama-perplexity --kl-divergence`. Record model and corpus hashes, commit, GPU, flags, environment, batch sizes, evaluated positions and actual kernel dispatch. Compare F16 with itself to establish numerical noise. Require rotated F16 parity within that measured tolerance, including shared layers.
2. **Test the mixed operation directly.** Compare CUDA to a reference that reconstructs each visible row from the selected tier and computes a single softmax. Cover widths 128/256/512, grouped-query attention, one-token decode, partial tiles, split KV, sliding windows and ring wrap. Check positions around 64, 256 and 320 with microbatch sizes 1, 64, 256 and 512. Fail on skipped cases, duplicate or missing rows, non-finite output or unexplained batch dependence.
3. **Isolate the benefit.** Run F16, Turbo2, Turbo3 and ordinary-GGUF OSCAR2. Compare OSCAR2 with and without the F16 tier, then add a matched Turbo2 plus F16 experiment. That last combination requires implementation. Test calibration only after the data-free path passes. Evaluate actual 4K, 8K, 32K and 128K histories where supported. Report KL by position, perplexity, top-token agreement, retrieval accuracy, prompt and decode throughput, and peak VRAM. Include retrieval targets outside both protected windows.
4. **Decide before optimizing.** If Turbo2 with the same window matches quality at equal or lower memory and latency, carry the window forward. If OSCAR2 wins reproducibly, optimize the measured bottleneck and repeat the quality gates. When porting to the newer TurboQuant branch, resolve the type ID conflict first. OSCAR2 uses 48 here and Q8_CR uses 48 at `ca28b4bc0`. Keep KV types runtime-only.
