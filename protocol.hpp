#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <winsock2.h>
#include <ws2tcpip.h>

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "protocol.hpp requires a little-endian host architecture."
#endif

#pragma pack(push, 1)
struct FrameHeader {
    char H;                 // 'P', 'M', 'S', 'R', 'C', 'D', 'T', 'W', 'A', 'L'
    uint64_t payload_bytes; // Exact byte count following this header
};

struct TrainConfig {
    int32_t num_clients;
    int32_t num_epochs;
    int32_t max_batches;
    int32_t batch_size;
    float learning_rate;
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == 9, "FrameHeader must be 9 bytes");
static_assert(sizeof(TrainConfig) == 20, "TrainConfig must be 20 bytes");

struct DatasetPackage {
    TrainConfig cfg{};
    std::vector<int32_t> dims;
    int32_t num_samples = 0;
    int32_t num_features = 0;
    std::vector<float> X;     // Flattened row-major [num_samples * num_features]
    std::vector<int64_t> y;   // Class indices [num_samples]
};

inline bool hasCube(char H) {
    return H == 'W' || H == 'A' || H == 'L';
}

inline bool sendAll(SOCKET fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        int chunk = (n > 0x7FFFFFFF) ? 0x7FFFFFFF : static_cast<int>(n);
        int k = send(fd, p, chunk, 0);
        if (k <= 0) return false;
        p += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

inline bool recvAll(SOCKET fd, void* buf, size_t n) {
    char* p = static_cast<char*>(buf);
    while (n > 0) {
        int chunk = (n > 0x7FFFFFFF) ? 0x7FFFFFFF : static_cast<int>(n);
        int k = recv(fd, p, chunk, 0);
        if (k <= 0) return false;
        p += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

// Sends 0-payload control signal ('P', 'T')
inline bool sendSignal(SOCKET fd, char H) {
    FrameHeader hdr{H, 0};
    return sendAll(fd, &hdr, sizeof(hdr));
}

// Sends text instruction/notice/rejection message ('M', 'S', 'R')
inline bool sendTextMessage(SOCKET fd, char H, const std::string& msg) {
    FrameHeader hdr{H, static_cast<uint64_t>(msg.size())};
    if (!sendAll(fd, &hdr, sizeof(hdr))) return false;
    if (!msg.empty() && !sendAll(fd, msg.data(), msg.size())) return false;
    return true;
}

// Sends self-describing float cube ('W', 'A', 'L')
inline bool sendCube(SOCKET fd, char H, const float* data, size_t count) {
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(float);
    FrameHeader hdr{H, bytes};
    if (!sendAll(fd, &hdr, sizeof(hdr))) return false;
    if (bytes == 0) return true;
    return sendAll(fd, data, static_cast<size_t>(bytes));
}

inline bool sendCube(SOCKET fd, char H, const std::vector<float>& cube) {
    return sendCube(fd, H, cube.data(), cube.size());
}

// Serializes and sends Master Config ('C') or Client Partition ('D')
inline bool sendDatasetPackage(SOCKET fd, char H, const DatasetPackage& pkg) {
    int32_t num_layers = static_cast<int32_t>(pkg.dims.size());
    uint64_t payload_bytes =
        sizeof(TrainConfig) +
        sizeof(int32_t) + static_cast<uint64_t>(num_layers) * sizeof(int32_t) +
        sizeof(int32_t) + sizeof(int32_t) +
        static_cast<uint64_t>(pkg.X.size()) * sizeof(float) +
        static_cast<uint64_t>(pkg.y.size()) * sizeof(int64_t);

    FrameHeader hdr{H, payload_bytes};
    if (!sendAll(fd, &hdr, sizeof(hdr))) return false;
    if (!sendAll(fd, &pkg.cfg, sizeof(TrainConfig))) return false;
    if (!sendAll(fd, &num_layers, sizeof(int32_t))) return false;
    if (num_layers > 0 && !sendAll(fd, pkg.dims.data(), static_cast<size_t>(num_layers) * sizeof(int32_t))) return false;
    if (!sendAll(fd, &pkg.num_samples, sizeof(int32_t))) return false;
    if (!sendAll(fd, &pkg.num_features, sizeof(int32_t))) return false;
    if (!pkg.X.empty() && !sendAll(fd, pkg.X.data(), pkg.X.size() * sizeof(float))) return false;
    if (!pkg.y.empty() && !sendAll(fd, pkg.y.data(), pkg.y.size() * sizeof(int64_t))) return false;
    return true;
}

inline bool parseDatasetPackage(const std::vector<char>& buf, DatasetPackage& pkg) {
    size_t offset = 0;
    auto read_bytes = [&](void* dst, size_t len) -> bool {
        if (offset + len > buf.size()) return false;
        std::memcpy(dst, buf.data() + offset, len);
        offset += len;
        return true;
    };

    if (!read_bytes(&pkg.cfg, sizeof(TrainConfig))) return false;

    int32_t num_layers = 0;
    if (!read_bytes(&num_layers, sizeof(int32_t)) || num_layers <= 0) return false;
    pkg.dims.resize(static_cast<size_t>(num_layers));
    if (!read_bytes(pkg.dims.data(), static_cast<size_t>(num_layers) * sizeof(int32_t))) return false;

    if (!read_bytes(&pkg.num_samples, sizeof(int32_t)) || pkg.num_samples < 0) return false;
    if (!read_bytes(&pkg.num_features, sizeof(int32_t)) || pkg.num_features <= 0) return false;

    size_t x_count = static_cast<size_t>(pkg.num_samples) * static_cast<size_t>(pkg.num_features);
    size_t y_count = static_cast<size_t>(pkg.num_samples);
    pkg.X.resize(x_count);
    pkg.y.resize(y_count);

    if (x_count > 0 && !read_bytes(pkg.X.data(), x_count * sizeof(float))) return false;
    if (y_count > 0 && !read_bytes(pkg.y.data(), y_count * sizeof(int64_t))) return false;
    return offset == buf.size();
}

// Generic frame reader: reads 9-byte FrameHeader + exact payload_bytes
inline bool recvFrame(SOCKET fd, char& H, std::vector<char>& raw_payload) {
    FrameHeader hdr{};
    if (!recvAll(fd, &hdr, sizeof(hdr))) return false;
    H = hdr.H;
    raw_payload.resize(static_cast<size_t>(hdr.payload_bytes));
    if (hdr.payload_bytes > 0) {
        if (!recvAll(fd, raw_payload.data(), static_cast<size_t>(hdr.payload_bytes))) {
            return false;
        }
    }
    return true;
}