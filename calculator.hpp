#pragma once
#include <vector>
#include <stdexcept>

// Computes the element-wise average across N client weight cubes (FedAvg)
inline std::vector<float> average_cubes(const std::vector<std::vector<float>>& cubes) {
    if (cubes.empty()) {
        throw std::invalid_argument("Cannot average an empty list of cubes");
    }

    size_t n_clients = cubes.size();
    size_t n_weights = cubes[0].size();
    std::vector<float> avg(n_weights, 0.0f);

    for (size_t c = 0; c < n_clients; ++c) {
        if (cubes[c].size() != n_weights) {
            throw std::invalid_argument("Cube dimension mismatch across clients");
        }
        for (size_t i = 0; i < n_weights; ++i) {
            avg[i] += cubes[c][i];
        }
    }

    float inv_n = 1.0f / static_cast<float>(n_clients);
    for (size_t i = 0; i < n_weights; ++i) {
        avg[i] *= inv_n;
    }

    return avg;
}