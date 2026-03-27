# Architecture notes

## Goal

Use this project as a **safe CPU sandbox** for the first TurboQuant-style KV-cache format before touching `llama.cpp`.

## Block format

Current prototype block:

```cpp
struct BlockTQ4MSE128 {
    std::uint16_t norm_f16;
    std::array<std::uint8_t, 64> qs;
};
```

Interpretation:

- `norm_f16`: L2 norm of the original 128-D block
- `qs`: 128 x 4-bit codebook indices, packed as 64 bytes

Total bytes per 128 values:

- `2` bytes norm
- `64` bytes packed indices
- total = `66` bytes

Effective storage:

- `66 * 8 / 128 = 4.125 bits/value`

That overhead is expected in this first prototype because we keep one norm per 128 values.

## Encode path

For one 128-D block:

1. compute L2 norm
2. normalize the input vector
3. apply deterministic sign mask
4. apply normalized Walsh-Hadamard transform
5. quantize each coordinate to a 4-bit codebook entry
6. store norm + packed indices

## Decode path

1. unpack 4-bit indices
2. map indices back to codebook centroids
3. apply inverse transform
4. rescale by the stored norm

## Why this layout is useful

It mirrors the shape of what later becomes a `ggml` quantized row/block type:

- fixed-size block
- deterministic pack/unpack
- cheap addressing
- easy to test
- easy to port to a CPU reference implementation inside `ggml`

## Design choices in this scaffold

### Why Walsh-Hadamard instead of a dense random matrix

A dense random orthogonal matrix is not practical for a starter project because it adds a lot of code and runtime cost. A normalized Hadamard transform plus a deterministic sign mask is much easier to test and later port.

### Why FP16 norm

A separate block norm is enough for a first end-to-end scaffold. It also keeps the payload close to the kind of metadata you would likely carry in an early `ggml` block prototype.

### Why no entropy coding yet

Entropy coding makes addressing variable-length and complicates runtime access patterns. For KV-cache work, fixed-size blocks are the easier place to start.

## Immediate experiments you can run in this scaffold

- swap the codebook
- try different block sizes
- add a blockwise or rowwise permutation
- add a separate K-only residual payload
- evaluate dot-product bias versus MSE
