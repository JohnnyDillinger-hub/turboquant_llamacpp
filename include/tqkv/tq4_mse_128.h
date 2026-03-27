#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqkv {

constexpr std::size_t kTQ4MSE128Dim = 128;
constexpr std::size_t kTQ4MSE128PackedBytes = kTQ4MSE128Dim / 2;
constexpr std::size_t kTQ4MSE128CodebookSize = 16;

struct BlockTQ4MSE128 {
    std::uint16_t norm_f16 {};
    std::array<std::uint8_t, kTQ4MSE128PackedBytes> qs {};
};

struct EvalMetrics {
    float cosine_similarity = 0.0f;
    float mean_squared_error = 0.0f;
};

const std::array<float, kTQ4MSE128CodebookSize> & default_codebook();

void quantize_block_tq4_mse_128(const float * input128, BlockTQ4MSE128 & block);
void dequantize_block_tq4_mse_128(const BlockTQ4MSE128 & block, float * output128);

std::vector<BlockTQ4MSE128> quantize_row_tq4_mse_128(const float * input, std::size_t dim);
void dequantize_row_tq4_mse_128(const std::vector<BlockTQ4MSE128> & blocks, float * output, std::size_t dim);

float cosine_similarity(const float * a, const float * b, std::size_t dim);
float mean_squared_error(const float * a, const float * b, std::size_t dim);
EvalMetrics evaluate_roundtrip(const float * input, std::size_t dim);

std::string block_summary();

} // namespace tqkv
