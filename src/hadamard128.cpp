#include "tqkv/hadamard128.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace tqkv {

namespace {

constexpr std::uint32_t mix_bits(std::uint32_t x) {
    x ^= x >> 16U;
    x *= 0x7FEB352DU;
    x ^= x >> 15U;
    x *= 0x846CA68BU;
    x ^= x >> 16U;
    return x;
}

} // namespace

float sign_mask_value(const std::size_t index) {
    const auto mixed = mix_bits(static_cast<std::uint32_t>(index + 1U));
    return (mixed & 1U) != 0U ? 1.0f : -1.0f;
}

void hadamard_transform_128(const float * input, float * output) {
    std::array<float, kHadamard128Dim> temp {};
    std::copy(input, input + kHadamard128Dim, temp.begin());

    for (std::size_t step = 1; step < kHadamard128Dim; step <<= 1U) {
        for (std::size_t base = 0; base < kHadamard128Dim; base += (step << 1U)) {
            for (std::size_t i = 0; i < step; ++i) {
                const float a = temp[base + i];
                const float b = temp[base + step + i];
                temp[base + i] = a + b;
                temp[base + step + i] = a - b;
            }
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(kHadamard128Dim));
    for (std::size_t i = 0; i < kHadamard128Dim; ++i) {
        output[i] = temp[i] * scale;
    }
}

void rotate_128(const float * input, float * output) {
    std::array<float, kHadamard128Dim> signed_input {};
    for (std::size_t i = 0; i < kHadamard128Dim; ++i) {
        signed_input[i] = input[i] * sign_mask_value(i);
    }

    hadamard_transform_128(signed_input.data(), output);
}

void inverse_rotate_128(const float * input, float * output) {
    std::array<float, kHadamard128Dim> temp {};
    hadamard_transform_128(input, temp.data());

    for (std::size_t i = 0; i < kHadamard128Dim; ++i) {
        output[i] = temp[i] * sign_mask_value(i);
    }
}

} // namespace tqkv
