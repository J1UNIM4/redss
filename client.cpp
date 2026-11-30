#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "protocol.hpp"

namespace py = pybind11;

struct IncomingFrame {
    char H;
    std::vector<char> payload;
};

SOCKET sock_fd = INVALID_SOCKET;
std::atomic<bool> running{false};
std::thread recv_thread;

std::mutex queue_mutex;
std::condition_variable queue_cv;
std::deque<IncomingFrame> msg_queue;

void receive_loop(SOCKET s) {
    char H = 0;
    std::vector<char> payload;

    while (running.load() && recvFrame(s, H, payload)) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            msg_queue.push_back({H, std::move(payload)});
        }
        queue_cv.notify_one();
    }
    running.store(false);
    queue_cv.notify_all();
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

    running.store(true);
    recv_thread = std::thread(receive_loop, sock_fd);
    return sendSignal(sock_fd, 'P');
}

py::tuple wait_msg(int timeout_ms = 100) {
    IncomingFrame frame;
    {
        std::unique_lock<std::mutex> lock(queue_mutex);
        if (msg_queue.empty()) {
            queue_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [] {
                return !msg_queue.empty() || !running.load();
            });
        }
        if (msg_queue.empty()) {
            return py::make_tuple("", py::none());
        }
        frame = std::move(msg_queue.front());
        msg_queue.pop_front();
    }

    std::string h_str(1, frame.H);

    // Master instruction ('M'), Slave notice ('S'), or Rejection ('R')
    if (frame.H == 'M' || frame.H == 'S' || frame.H == 'R') {
        std::string text(frame.payload.begin(), frame.payload.end());
        return py::make_tuple(h_str, text);
    }

    if (frame.H == 'D') {
        DatasetPackage pkg;
        if (!parseDatasetPackage(frame.payload, pkg)) {
            throw std::runtime_error("Failed to parse 'D' dataset package from server.");
        }

        py::dict config_dict;
        config_dict["num_clients"] = pkg.cfg.num_clients;
        config_dict["num_epochs"] = pkg.cfg.num_epochs;
        config_dict["max_batches"] = pkg.cfg.max_batches;
        config_dict["batch_size"] = pkg.cfg.batch_size;
        config_dict["learning_rate"] = pkg.cfg.learning_rate;
        config_dict["arch_dims"] = pkg.dims;

        py::array_t<float> X_arr({pkg.num_samples, pkg.num_features});
        if (!pkg.X.empty()) {
            std::memcpy(X_arr.mutable_data(), pkg.X.data(), pkg.X.size() * sizeof(float));
        }

        py::array_t<int64_t> y_arr(pkg.num_samples);
        if (!pkg.y.empty()) {
            std::memcpy(y_arr.mutable_data(), pkg.y.data(), pkg.y.size() * sizeof(int64_t));
        }

        py::dict out;
        out["config"] = config_dict;
        out["X"] = X_arr;
        out["y"] = y_arr;
        return py::make_tuple(h_str, out);
    }

    if (hasCube(frame.H)) {
        size_t n_floats = frame.payload.size() / sizeof(float);
        py::array_t<float> arr(n_floats);
        if (n_floats > 0) {
            std::memcpy(arr.mutable_data(), frame.payload.data(), n_floats * sizeof(float));
        }
        return py::make_tuple(h_str, arr);
    }

    return py::make_tuple(h_str, py::none());
}

bool send_config_and_data(
    int num_clients,
    const std::vector<int32_t>& arch_dims,
    int num_epochs,
    int max_batches,
    int batch_size,
    float learning_rate,
    py::array_t<float, py::array::c_style | py::array::forcecast> X,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> y
) {
    py::buffer_info x_info = X.request();
    py::buffer_info y_info = y.request();
    if (x_info.ndim != 2 || y_info.ndim != 1 || x_info.shape[0] != y_info.shape[0]) {
        throw std::invalid_argument("X must be 2D [N, F] and y must be 1D [N].");
    }

    DatasetPackage pkg;
    pkg.cfg.num_clients = num_clients;
    pkg.cfg.num_epochs = num_epochs;
    pkg.cfg.max_batches = max_batches;
    pkg.cfg.batch_size = batch_size;
    pkg.cfg.learning_rate = learning_rate;
    pkg.dims = arch_dims;
    pkg.num_samples = static_cast<int32_t>(x_info.shape[0]);
    pkg.num_features = static_cast<int32_t>(x_info.shape[1]);

    const float* x_ptr = static_cast<const float*>(x_info.ptr);
    pkg.X.assign(x_ptr, x_ptr + static_cast<size_t>(pkg.num_samples) * pkg.num_features);

    const int64_t* y_ptr = static_cast<const int64_t*>(y_info.ptr);
    pkg.y.assign(y_ptr, y_ptr + static_cast<size_t>(pkg.num_samples));

    return sendDatasetPackage(sock_fd, 'C', pkg);
}

bool send_cube(const std::string& header, py::array_t<float, py::array::c_style | py::array::forcecast> flat_weights) {
    if (header.empty()) return false;
    py::buffer_info info = flat_weights.request();
    return sendCube(sock_fd, header[0], static_cast<const float*>(info.ptr), static_cast<size_t>(info.size));
}

void close_client() {
    running.store(false);
    if (sock_fd != INVALID_SOCKET) {
        shutdown(sock_fd, SD_BOTH);
        closesocket(sock_fd);
        sock_fd = INVALID_SOCKET;
    }
    if (recv_thread.joinable()) {
        recv_thread.join();
    }
    WSACleanup();
}

PYBIND11_MODULE(fl_client, m) {
    m.def("connect_client", &connect_client, py::arg("host"), py::arg("port"));
    m.def("wait_msg", &wait_msg, py::arg("timeout_ms") = 100);
    m.def("send_config_and_data", &send_config_and_data,
          py::arg("num_clients"),
          py::arg("arch_dims"),
          py::arg("num_epochs"),
          py::arg("max_batches"),
          py::arg("batch_size"),
          py::arg("learning_rate"),
          py::arg("X"),
          py::arg("y"));
    m.def("send_cube", &send_cube, py::arg("header"), py::arg("flat_weights"));
    m.def("close_client", &close_client);
}