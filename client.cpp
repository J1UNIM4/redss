#include <iostream>
#include <vector>
#include <deque>
#include <thread>
#include <mutex>
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "protocol.hpp"

namespace py = pybind11;

struct IncomingMsg {
    char H;
    std::vector<int32_t> dims;
    std::vector<float> cube;
};

SOCKET sock_fd = INVALID_SOCKET;
std::mutex queue_mutex;
std::deque<IncomingMsg> msg_queue;
size_t expected_cube_floats = 0;

void receive_loop(SOCKET s) {
    char H;
    std::vector<int32_t> dims;
    std::vector<float> cube;

    while (recvMsg(s, H, dims, cube, expected_cube_floats)) {
        if (H == 'S') {
            expected_cube_floats = calcCubeFloats(dims);
        }
        std::lock_guard<std::mutex> lock(queue_mutex);
        msg_queue.push_back({H, dims, cube});
    }
    std::cout << "[Client] Disconnected from server.\n";
}

bool connect_client(const std::string& host, int port) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;

    sock_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (sock_fd == INVALID_SOCKET) return false;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (connect(sock_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return false;

    std::thread(receive_loop, sock_fd).detach();
    return sendSignal(sock_fd, 'P');
}

py::tuple poll_msg() {
    std::lock_guard<std::mutex> lock(queue_mutex);
    if (msg_queue.empty()) {
        return py::make_tuple("", std::vector<int32_t>{}, py::none());
    }

    IncomingMsg m = std::move(msg_queue.front());
    msg_queue.pop_front();

    std::string h_str(1, m.H);
    if (hasCube(m.H)) {
        py::array_t<float> arr(m.cube.size());
        std::memcpy(arr.mutable_data(), m.cube.data(), m.cube.size() * sizeof(float));
        return py::make_tuple(h_str, m.dims, arr);
    }
    return py::make_tuple(h_str, m.dims, py::none());
}

bool send_cube(const std::string& header, py::array_t<float, py::array::c_style | py::array::forcecast> flat_weights) {
    if (header.empty()) return false;
    py::buffer_info info = flat_weights.request();
    std::vector<float> buf(static_cast<float*>(info.ptr),
                           static_cast<float*>(info.ptr) + info.size);
    return sendCube(sock_fd, header[0], buf);
}

void close_client() {
    if (sock_fd != INVALID_SOCKET) {
        closesocket(sock_fd);
        sock_fd = INVALID_SOCKET;
    }
    WSACleanup();
}

PYBIND11_MODULE(fl_client, m) {
    m.def("connect_client", &connect_client, py::arg("host"), py::arg("port"));
    m.def("poll_msg", &poll_msg);
    m.def("send_cube", &send_cube, py::arg("header"), py::arg("flat_weights"));
    m.def("close_client", &close_client);
}