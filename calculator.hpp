#pragma once

#include <stdexcept>
#include <vector>

// Computes the element-wise equal-weight average across N client weight cubes (FedAvg)
// Uses 64-bit double accumulation and division to prevent floating-point precision loss.
inline std::vector<float> average_cubes(const std::vector<std::vector<float>>& cubes) {
    if (cubes.empty()) {
        throw std::invalid_argument("Cannot average an empty list of cubes");
    }

    const size_t n_clients = cubes.size();
    const size_t n_weights = cubes[0].size();
    if (n_weights == 0) {
        throw std::invalid_argument("Weight cubes cannot have zero elements");
    }

    std::vector<double> acc(n_weights, 0.0);

    for (size_t c = 0; c < n_clients; ++c) {
        if (cubes[c].size() != n_weights) {
            throw std::invalid_argument("Cube dimension mismatch across clients");
        }
        const float* src = cubes[c].data();
        for (size_t i = 0; i < n_weights; ++i) {
            acc[i] += static_cast<double>(src[i]);
        }
    }

    const double denom = static_cast<double>(n_clients);
    std::vector<float> avg(n_weights);
    for (size_t i = 0; i < n_weights; ++i) {
        avg[i] = static_cast<float>(acc[i] / denom);
    }

    return avg;
}