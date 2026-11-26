#pragma once
#include <cstdint>
#include <vector>
#include <winsock2.h>
#include <ws2tcpip.h>

#pragma pack(push, 1)
struct MsgSignal {
    char H;               // 'P', 'T' -> 1 B
};

struct MsgArchHeader {
    char H;               // 'S' -> 1 B
    int32_t layers;       // number of elements in D -> 4 B
};                        // followed by int32_t D[layers]
#pragma pack(pop)

static_assert(sizeof(MsgSignal)     == 1, "MsgSignal");
static_assert(sizeof(MsgArchHeader) == 5, "MsgArchHeader");

inline bool hasCube(char H) {
    return H == 'W' || H == 'A' || H == 'L';
}

// Computes total float count in CubeW for any architecture dims = [d0, d1, ..., dn]
inline size_t calcCubeFloats(const std::vector<int32_t>& dims) {
    size_t total = 0;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        size_t in_dim  = static_cast<size_t>(dims[i]);
        size_t out_dim = static_cast<size_t>(dims[i + 1]);
        total += (out_dim * in_dim) + out_dim; // W[out][in] + b[out]
    }
    return total;
}

inline bool sendAll(SOCKET fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        int k = send(fd, p, static_cast<int>(n), 0);
        if (k <= 0) return false;
        p += k;
        n -= k;
    }
    return true;
}

inline bool recvAll(SOCKET fd, void* buf, size_t n) {
    char* p = static_cast<char*>(buf);
    while (n > 0) {
        int k = recv(fd, p, static_cast<int>(n), 0);
        if (k <= 0) return false;
        p += k;
        n -= k;
    }
    return true;
}

// Sends 1-byte signal ('P' or 'T')
inline bool sendSignal(SOCKET fd, char H) {
    MsgSignal m{H};
    return sendAll(fd, &m, sizeof(m));
}

// Sends 'S' + layers + D[]
inline bool sendArch(SOCKET fd, const std::vector<int32_t>& dims) {
    MsgArchHeader hdr{'S', static_cast<int32_t>(dims.size())};
    if (!sendAll(fd, &hdr, sizeof(hdr))) return false;
    return sendAll(fd, dims.data(), dims.size() * sizeof(int32_t));
}

// Sends 'W', 'A', or 'L' + flat float cube
inline bool sendCube(SOCKET fd, char H, const std::vector<float>& cube) {
    if (!sendAll(fd, &H, 1)) return false;
    return sendAll(fd, cube.data(), cube.size() * sizeof(float));
}

// Reads 1 byte; dispatches 'S' -> dims, 'W'/'A'/'L' -> cube, 'P'/'T' -> signal only
inline bool recvMsg(SOCKET fd, char& H, std::vector<int32_t>& dims, std::vector<float>& cube, size_t expected_floats) {
    if (!recvAll(fd, &H, 1)) return false;

    if (H == 'S') {
        int32_t layers = 0;
        if (!recvAll(fd, &layers, sizeof(layers)) || layers <= 0) return false;
        dims.resize(layers);
        return recvAll(fd, dims.data(), static_cast<size_t>(layers) * sizeof(int32_t));
    }
    if (hasCube(H)) {
        cube.resize(expected_floats);
        return recvAll(fd, cube.data(), expected_floats * sizeof(float));
    }
    return true;
}