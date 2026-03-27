# llama.cpp integration checklist

This document is the **next-step checklist** for porting the current standalone `tq4_mse_128` scaffold into `llama.cpp`.

## Phase 1 — GGML type registration

Add a new experimental KV-cache type, for example:

- `GGML_TYPE_TQ4_MSE_128`

Plumbing points to touch:

1. `ggml/include/ggml.h`
   - add the enum value

2. `ggml/src/ggml-common.h`
   - add the block struct definition

3. `ggml/src/ggml.c`
   - add the type registration entry:
     - type name
     - block size
     - type size
     - quantized flag
     - `to_float`
     - `from_float_ref`

4. `ggml/src/ggml-cpu/ggml-cpu.c`
   - add CPU traits for the new type

## Phase 2 — CPU reference row functions

Port these functions from this scaffold into `ggml` style row APIs:

- `quantize_row_tq4_mse_128_ref`
- `dequantize_row_tq4_mse_128`

Recommended first restriction:

- only allow row sizes divisible by 128

## Phase 3 — llama.cpp KV cache acceptance

Plumb the new type into context and KV-cache setup.

Files and areas to inspect:

- `include/llama.h`
  - `llama_context_params` already carries `type_k` and `type_v`

- `src/llama-context.cpp`
  - KV-cache initialization path
  - shape validation for quantized KV
  - type-based logging / reporting

Recommended first restriction:

- require `n_embd_head_k % 128 == 0`
- require `n_embd_head_v % 128 == 0`

## Phase 4 — CLI / argument plumbing

Expose the new experimental type through the same user-facing options that currently accept KV cache types:

- `--cache-type-k`
- `--cache-type-v`

Also update help strings and the README entry for the CLI tool.

## Phase 5 — CPU correctness path

Before adding any GPU code, validate:

- encode/decode roundtrip
- correctness on prompt processing
- correctness on generation
- slot save/restore compatibility if applicable
- mixed `type_k/type_v` behavior

## Phase 6 — Flash Attention / GPU path

After the new type is stable in the CPU reference path:

1. add backend recognition for the new type
2. extend the quantized KV dispatch path
3. add a specialized K/V decode path inside Flash Attention kernels
4. benchmark prompt processing and decode separately

## Recommended order after this scaffold

1. `tq4_mse_128` on CPU only
2. `tq4_mse_128` as both K and V
3. GPU support for symmetric K/V types
4. K-only dot-product-aware residual correction
5. optional separate V format
6. optional effective 3.5-bit / 2.5-bit variants

## Do not do on day one

Avoid these in the first integration PR:

- variable-length entropy coding
- outlier split
- asymmetric K/V GPU path
- QJL residual correction
- mixed block sizes
- CUDA-only implementation without CPU reference
