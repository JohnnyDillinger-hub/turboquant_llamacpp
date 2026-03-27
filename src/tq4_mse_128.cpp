#include "tqkv/tq4_mse_128.h"

#include "tqkv/fp16.h"
#include "tqkv/hadamard128.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace tqkv {

namespace {

const std::array<float, kTQ4MSE128CodebookSize> kPlaceholderCodebook = {
    -0.30f, -0.26f, -0.22f, -0.18f,
    -0.14f, -0.10f, -0.06f, -0.02f,
     0.02f,  0.06f,  0.10f,  0.14f,
     0.18f,  0.22f,  0.26f,  0.30f
};

float l2_norm_128(const float * input) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < kTQ4MSE128Dim; ++i) {
        sum += input[i] * input[i];
    }
    return std::sqrt(sum);
}

std::uint8_t nearest_codebook_index(const float value) {
    float best_distance = std::numeric_limits<float>::infinity();
    std::uint8_t best_index = 0;

    for (std::size_t i = 0; i < kPlaceholderCodebook.size(); ++i) {
        const float diff = value - kPlaceholderCodebook[i];
        const float dist = diff * diff;
        if (dist < best_distance) {
            best_distance = dist;
            best_index = static_cast<std::uint8_t>(i);
        }
    }

    return best_index;
}

} // namespace

const std::array<float, kTQ4MSE128CodebookSize> & default_codebook() {
    return kPlaceholderCodebook;
}

void quantize_block_tq4_mse_128(const float * input128, BlockTQ4MSE128 & block) {
    std::array<float, kTQ4MSE128Dim> normalized {};
    std::array<float, kTQ4MSE128Dim> rotated {};

    const float norm = l2_norm_128(input128);
    block.norm_f16 = float_to_fp16_bits(norm);

    if (norm <= std::numeric_limits<float>::epsilon()) {
        std::fill(block.qs.begin(), block.qs.end(), static_cast<std::uint8_t>(0));
        return;
    }

    const float inv_norm = 1.0f / norm;
    for (std::size_t i = 0; i < kTQ4MSE128Dim; ++i) {
        normalized[i] = input128[i] * inv_norm;
    }

    rotate_128(normalized.data(), rotated.data());

    for (std::size_t i = 0; i < kTQ4MSE128Dim; i += 2U) {
        const std::uint8_t idx0 = nearest_codebook_index(rotated[i]);
        const std::uint8_t idx1 = nearest_codebook_index(rotated[i + 1U]);
        block.qs[i / 2U] = static_cast<std::uint8_t>((idx0 & 0x0FU) | ((idx1 & 0x0FU) << 4U));
    }
}

void dequantize_block_tq4_mse_128(const BlockTQ4MSE128 & block, float * output128) {
    std::array<float, kTQ4MSE128Dim> rotated_hat {};
    std::array<float, kTQ4MSE128Dim> normalized_hat {};

    for (std::size_t i = 0; i < kTQ4MSE128Dim; i += 2U) {
        const std::uint8_t packed = block.qs[i / 2U];
        const std::uint8_t idx0 = static_cast<std::uint8_t>(packed & 0x0FU);
        const std::uint8_t idx1 = static_cast<std::uint8_t>((packed >> 4U) & 0x0FU);

        rotated_hat[i] = kPlaceholderCodebook[idx0];
        rotated_hat[i + 1U] = kPlaceholderCodebook[idx1];
    }

    inverse_rotate_128(rotated_hat.data(), normalized_hat.data());

    const float norm = fp16_bits_to_float(block.norm_f16);
    for (std::size_t i = 0; i < kTQ4MSE128Dim; ++i) {
        output128[i] = normalized_hat[i] * norm;
    }
}

std::vector<BlockTQ4MSE128> quantize_row_tq4_mse_128(const float * input, const std::size_t dim) {
    if (dim == 0 || (dim % kTQ4MSE128Dim) != 0U) {
        throw std::invalid_argument("quantize_row_tq4_mse_128: dim must be a non-zero multiple of 128");
    }

    std::vector<BlockTQ4MSE128> blocks(dim / kTQ4MSE128Dim);
    for (std::size_t block_idx = 0; block_idx < blocks.size(); ++block_idx) {
        quantize_block_tq4_mse_128(input + block_idx * kTQ4MSE128Dim, blocks[block_idx]);
    }
    return blocks;
}

void dequantize_row_tq4_mse_128(const std::vector<BlockTQ4MSE128> & blocks, float * output, const std::size_t dim) {
    if (dim == 0 || (dim % kTQ4MSE128Dim) != 0U) {
        throw std::invalid_argument("dequantize_row_tq4_mse_128: dim must be a non-zero multiple of 128");
    }
    if (blocks.size() != dim / kTQ4MSE128Dim) {
        throw std::invalid_argument("dequantize_row_tq4_mse_128: blocks.size() does not match dim");
    }

    for (std::size_t block_idx = 0; block_idx < blocks.size(); ++block_idx) {
        dequantize_block_tq4_mse_128(blocks[block_idx], output + block_idx * kTQ4MSE128Dim);
    }
}

float cosine_similarity(const float * a, const float * b, const std::size_t dim) {
    float dot = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;

    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }

    if (na <= std::numeric_limits<float>::epsilon() || nb <= std::numeric_limits<float>::epsilon()) {
        return 0.0f;
    }

    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float mean_squared_error(const float * a, const float * b, const std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum / static_cast<float>(dim);
}

EvalMetrics evaluate_roundtrip(const float * input, const std::size_t dim) {
    const auto blocks = quantize_row_tq4_mse_128(input, dim);
    std::vector<float> restored(dim, 0.0f);
    dequantize_row_tq4_mse_128(blocks, restored.data(), dim);

    EvalMetrics metrics {};
    metrics.cosine_similarity = cosine_similarity(input, restored.data(), dim);
    metrics.mean_squared_error = mean_squared_error(input, restored.data(), dim);
    return metrics;
}

std::string block_summary() {
    std::ostringstream oss;
    oss << "BlockTQ4MSE128 { "
        << "values = " << kTQ4MSE128Dim
        << ", packed_bytes = " << kTQ4MSE128PackedBytes
        << ", bytes_per_block = " << sizeof(BlockTQ4MSE128)
        << ", effective_bits_per_value = " << (8.0 * static_cast<double>(sizeof(BlockTQ4MSE128)) / static_cast<double>(kTQ4MSE128Dim))
        << " }";
    return oss.str();
}

} // namespace tqkv
