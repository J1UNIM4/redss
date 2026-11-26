#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <algorithm>
#include "protocol.hpp"
#include "calculator.hpp"

const int MIN_CLIENTS = 3;
// Fully dynamic: add/remove layers or change neuron counts freely (e.g., {14, 128, 64, 3})
const std::vector<int32_t> ARCH_DIMS = {8, 16, 16, 2};
const size_t EXPECTED_FLOATS = calcCubeFloats(ARCH_DIMS);

std::vector<SOCKET> clients;
std::vector<std::vector<float>> received_cubes;
std::mutex server_mutex;
int ready_clients = 0;
int epoch_round = 0;
bool started = false;

void broadcastArchAndTrain() {
    std::lock_guard<std::mutex> lock(server_mutex);
    std::cout << "[Server] Broadcasting 'S' (" << ARCH_DIMS.size()
              << " dims, " << EXPECTED_FLOATS << " floats) and 'T'...\n";
    for (SOCKET fd : clients) {
        sendArch(fd, ARCH_DIMS);
        sendSignal(fd, 'T');
    }
}

void broadcastCube(char H, const std::vector<float>& cube) {
    std::lock_guard<std::mutex> lock(server_mutex);
    std::cout << "[Server] Epoch Round " << epoch_round << " -> Broadcasting '" << H << "' ("
              << cube.size() * sizeof(float) << " bytes) to " << clients.size() << " clients...\n";
    for (SOCKET fd : clients) {
        sendCube(fd, H, cube);
    }
}

void handle_client(SOCKET client_fd) {
    char H;
    std::vector<int32_t> dims;
    std::vector<float> cube;

    while (recvMsg(client_fd, H, dims, cube, EXPECTED_FLOATS)) {
        switch (H) {
            case 'P': {
                bool should_start = false;
                {
                    std::lock_guard<std::mutex> lock(server_mutex);
                    ready_clients++;
                    std::cout << "[Server] 'P' from FD " << client_fd
                              << " (" << ready_clients << "/" << MIN_CLIENTS << ")\n";
                    if (ready_clients >= MIN_CLIENTS && !started) {
                        started = true;
                        should_start = true;
                    }
                }
                if (should_start) {
                    broadcastArchAndTrain();
                }
                break;
            }
            case 'W':
            case 'L': {
                std::vector<float> avg_cube;
                bool ready_to_average = false;
                char reply_header = (H == 'L') ? 'L' : 'A';
                {
                    std::lock_guard<std::mutex> lock(server_mutex);
                    received_cubes.push_back(cube);
                    std::cout << "[Server] Received '" << H << "' from FD " << client_fd
                              << " (" << received_cubes.size() << "/" << MIN_CLIENTS << " cubes)\n";

                    if (static_cast<int>(received_cubes.size()) >= MIN_CLIENTS) {
                        epoch_round++;
                        avg_cube = average_cubes(received_cubes);
                        received_cubes.clear();
                        ready_to_average = true;
                    }
                }
                if (ready_to_average) {
                    broadcastCube(reply_header, avg_cube);
                    if (reply_header == 'L') {
                        std::cout << "[Server] Final 'L' broadcast complete. Federated training finished!\n";
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    std::lock_guard<std::mutex> lock(server_mutex);
    clients.erase(std::remove(clients.begin(), clients.end(), client_fd), clients.end());
    closesocket(client_fd);
    std::cout << "[Server] Client disconnected (FD: " << client_fd << ")\n";
}

int main() {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;

    SOCKET server_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(8080);

    if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        std::cerr << "Bind failed.\n";
        return 1;
    }

    listen(server_fd, 10);
    std::cout << "[Server] Listening on port 8080 (waiting for " << MIN_CLIENTS << " clients)...\n";

    while (true) {
        SOCKET client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd != INVALID_SOCKET) {
            {
                std::lock_guard<std::mutex> lock(server_mutex);
                clients.push_back(client_fd);
            }
            std::thread(handle_client, client_fd).detach();
        }
    }

    closesocket(server_fd);
    WSACleanup();
    return 0;
}