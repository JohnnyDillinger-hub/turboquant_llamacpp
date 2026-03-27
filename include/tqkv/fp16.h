#pragma once

#include <cstdint>
#include <cstring>

namespace tqkv {

inline std::uint16_t float_to_fp16_bits(float value) {
    std::uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(float));

    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    std::int32_t exponent = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
    std::uint32_t mantissa = x & 0x7FFFFFU;

    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }

        mantissa |= 0x800000U;
        const std::uint32_t shifted = mantissa >> static_cast<std::uint32_t>(1 - exponent);
        const std::uint32_t rounded = (shifted + 0x1000U) >> 13U;
        return static_cast<std::uint16_t>(sign | rounded);
    }

    if (exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }

    const std::uint32_t rounded_mantissa = (mantissa + 0x1000U) >> 13U;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10U) | (rounded_mantissa & 0x03FFU));
}

inline float fp16_bits_to_float(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16U;
    std::uint32_t exponent = (static_cast<std::uint32_t>(h) >> 10U) & 0x1FU;
    std::uint32_t mantissa = static_cast<std::uint32_t>(h) & 0x03FFU;

    std::uint32_t f = 0;

    if (exponent == 0) {
        if (mantissa == 0) {
            f = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400U) == 0U) {
                mantissa <<= 1U;
                --exponent;
            }
            mantissa &= 0x03FFU;
            exponent = exponent + (127U - 15U);
            f = sign | (exponent << 23U) | (mantissa << 13U);
        }
    } else if (exponent == 0x1FU) {
        f = sign | 0x7F800000U | (mantissa << 13U);
    } else {
        exponent = exponent + (127U - 15U);
        f = sign | (exponent << 23U) | (mantissa << 13U);
    }

    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

} // namespace tqkv
