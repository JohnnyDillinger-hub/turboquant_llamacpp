#include "tqkv/tq4_mse_128.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

std::size_t parse_arg_or_default(char ** begin, char ** end, const std::string & name, const std::size_t fallback) {
    for (char ** it = begin; it != end; ++it) {
        if (name == *it && (it + 1) != end) {
            return static_cast<std::size_t>(std::strtoull(*(it + 1), nullptr, 10));
        }
    }
    return fallback;
}

} // namespace

int main(int argc, char ** argv) {
    const std::size_t dim = parse_arg_or_default(argv, argv + argc, "--dim", 256);
    const std::size_t samples = parse_arg_or_default(argv, argv + argc, "--samples", 200);
    const std::size_t seed = parse_arg_or_default(argv, argv + argc, "--seed", 1234);

    if (dim == 0 || (dim % tqkv::kTQ4MSE128Dim) != 0U) {
        std::cerr << "error: --dim must be a non-zero multiple of 128\n";
        return 1;
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> input(dim, 0.0f);

    double cos_sum = 0.0;
    double mse_sum = 0.0;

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

    std::cout << "TurboQuant llama.cpp starter demo\n";
    std::cout << "---------------------------------\n";
    std::cout << tqkv::block_summary() << '\n';
    std::cout << "dim                : " << dim << '\n';
    std::cout << "samples            : " << samples << '\n';
    std::cout << "seed               : " << seed << '\n';
    std::cout << "avg cosine         : " << std::fixed << std::setprecision(6) << avg_cos << '\n';
    std::cout << "avg mse            : " << std::fixed << std::setprecision(6) << avg_mse << '\n';
    std::cout << "codebook entries   :";
    for (const float value : tqkv::default_codebook()) {
        std::cout << ' ' << std::fixed << std::setprecision(2) << value;
    }
    std::cout << '\n';

    return 0;
}
