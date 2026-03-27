#include "tqkv/fp16.h"
#include "tqkv/tq4_mse_128.h"

#include <cmath>
#include <exception>
#include <iostream>
#include <random>
#include <vector>

namespace {

int require(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    int failures = 0;

    {
        const float values[] = {0.0f, 1.0f, -2.5f, 13.75f};
        for (const float value : values) {
            const std::uint16_t h = tqkv::float_to_fp16_bits(value);
            const float roundtrip = tqkv::fp16_bits_to_float(h);
            failures += require(std::fabs(roundtrip - value) < 0.02f, "fp16 roundtrip drifted too far");
        }
    }

    {
        float zero_block[tqkv::kTQ4MSE128Dim] = {};
        tqkv::BlockTQ4MSE128 block {};
        tqkv::quantize_block_tq4_mse_128(zero_block, block);

        std::vector<float> restored(tqkv::kTQ4MSE128Dim, 1.0f);
        tqkv::dequantize_block_tq4_mse_128(block, restored.data());

        for (const float value : restored) {
            failures += require(std::fabs(value) < 1e-6f, "zero block did not dequantize to zero");
        }
    }

    {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        constexpr std::size_t dim = 256;
        std::vector<float> input(dim, 0.0f);

        double cos_sum = 0.0;
        double mse_sum = 0.0;
        constexpr std::size_t samples = 200;

        for (std::size_t sample = 0; sample < samples; ++sample) {
            for (float & value : input) {
                value = dist(rng);
            }
            const auto metrics = tqkv::evaluate_roundtrip(input.data(), dim);
            cos_sum += static_cast<double>(metrics.cosine_similarity);
            mse_sum += static_cast<double>(metrics.mean_squared_error);
        }

        const double avg_cos = cos_sum / static_cast<double>(samples);
        const double avg_mse = mse_sum / static_cast<double>(samples);

        failures += require(avg_cos > 0.985, "average cosine similarity is lower than expected");
        failures += require(avg_mse < 0.030, "average mean squared error is higher than expected");
    }

    {
        bool threw = false;
        try {
            std::vector<float> bad(96, 0.0f);
            (void) tqkv::quantize_row_tq4_mse_128(bad.data(), bad.size());
        } catch (const std::invalid_argument &) {
            threw = true;
        } catch (...) {
            threw = false;
        }
        failures += require(threw, "expected invalid_argument for dim not divisible by 128");
    }

    if (failures == 0) {
        std::cout << "[PASS] all tqkv starter tests passed\n";
        return 0;
    }

    std::cerr << "[FAIL] total failures: " << failures << '\n';
    return 1;
}
