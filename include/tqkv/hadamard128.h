#pragma once

#include <cstddef>

namespace tqkv {

constexpr std::size_t kHadamard128Dim = 128;

void hadamard_transform_128(const float * input, float * output);
void rotate_128(const float * input, float * output);
void inverse_rotate_128(const float * input, float * output);
float sign_mask_value(std::size_t index);

} // namespace tqkv
