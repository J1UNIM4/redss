#include <algorithm>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "protocol.hpp"
#include "calculator.hpp"

std::mutex server_mutex;
std::vector<SOCKET> registered_clients;
std::vector<SOCKET> active_clients;

bool coordinator_assigned = false;
bool config_received = false;
bool training_started = false;

DatasetPackage master_pkg;
int expected_clients = 0;

std::vector<std::vector<float>> received_cubes;
int epoch_round = 0;

void tryDistributeAndStart() {
    std::vector<SOCKET> participants;
    DatasetPackage pkg_copy;

    {
        std::lock_guard<std::mutex> lock(server_mutex);
        if (training_started || !config_received) {
            return;
        }

        int current_count = static_cast<int>(registered_clients.size());
        if (current_count < expected_clients) {
            std::cout << "[Server] Waiting for minimum clients: "
                      << current_count << "/" << expected_clients << " connected.\n";
            return;
        }

        // Lock admission: training starts now and no further clients can join
        training_started = true;
        active_clients = registered_clients;
        participants = active_clients;
        pkg_copy = master_pkg;
    }

    int N = static_cast<int>(participants.size());
    int total_samples = pkg_copy.num_samples;
    int feat = pkg_copy.num_features;
    int base_chunk = total_samples / N;
    int remainder = total_samples % N;

    std::cout << "[Server] Minimum reached (" << N << " clients). Admission CLOSED. "
              << "Partitioning " << total_samples << " samples and broadcasting 'D' + 'T'...\n";

    int cursor = 0;
    for (int i = 0; i < N; ++i) {
        int count = base_chunk + (i < remainder ? 1 : 0);

        DatasetPackage slice;
        slice.cfg = pkg_copy.cfg;
        slice.dims = pkg_copy.dims;
        slice.num_samples = count;
        slice.num_features = feat;

        slice.X.assign(
            pkg_copy.X.begin() + static_cast<size_t>(cursor) * feat,
            pkg_copy.X.begin() + static_cast<size_t>(cursor + count) * feat
        );
        slice.y.assign(
            pkg_copy.y.begin() + cursor,
            pkg_copy.y.begin() + (cursor + count)
        );
        cursor += count;

        sendDatasetPackage(participants[i], 'D', slice);
        sendSignal(participants[i], 'T');
    }
}

void broadcastCube(char H, const std::vector<float>& cube) {
    std::vector<SOCKET> targets;
    int round_num = 0;
    {
        std::lock_guard<std::mutex> lock(server_mutex);
        targets = active_clients;
        round_num = epoch_round;
    }

    std::cout << "[Server] Epoch Round " << round_num << " -> Broadcasting '" << H
              << "' (" << cube.size() * sizeof(float) << " bytes) to "
              << targets.size() << " clients...\n";

    for (SOCKET fd : targets) {
        sendCube(fd, H, cube);
    }
}

void handle_client(SOCKET client_fd) {
    char H = 0;
    std::vector<char> payload;

    while (recvFrame(client_fd, H, payload)) {
        switch (H) {
            case 'P': {
                bool rejected = false;
                bool is_master = false;
                size_t total_reg = 0;

                {
                    std::lock_guard<std::mutex> lock(server_mutex);
                    if (training_started) {
                        rejected = true;
                    } else {
                        registered_clients.push_back(client_fd);
                        total_reg = registered_clients.size();
                        if (!coordinator_assigned) {
                            coordinator_assigned = true;
                            is_master = true;
                        }
                    }
                }

                if (rejected) {
                    std::cout << "[Server] Rejected late client (FD: " << client_fd
                              << ") — training already started.\n";
                    sendTextMessage(client_fd, 'R',
                        "Training has already started. Server is not admitting new clients.");
                    closesocket(client_fd);
                    return;
                }

                std::cout << "[Server] Client registered (FD: " << client_fd
                          << ", total registered: " << total_reg << ")\n";

                if (is_master) {
                    std::cout << "[Server] Assigning FD " << client_fd << " as MASTER ('M').\n";
                    std::string instructions =
                        "You are the MASTER client.\n"
                        "Enter the federation hyperparameters in your terminal:\n"
                        "  1. num_min_clients (e.g., 3)\n"
                        "  2. num_layers      (e.g., 4)\n"
                        "  3. layers          (space-separated neuron counts, e.g., 9 16 16 2)\n"
                        "  4. num_epochs      (e.g., 5)\n"
                        "  5. batch_size      (e.g., 2)\n"
                        "  6. dataset         (CSV filename, e.g., dataset_diabetes.csv)";
                    sendTextMessage(client_fd, 'M', instructions);
                } else {
                    std::cout << "[Server] Informing FD " << client_fd << " that a MASTER already exists ('S').\n";
                    sendTextMessage(client_fd, 'S',
                        "There is already a MASTER client connected. Waiting for master configuration and minimum clients...");
                    tryDistributeAndStart();
                }
                break;
            }
            case 'C': {
                DatasetPackage incoming;
                if (!parseDatasetPackage(payload, incoming) || incoming.cfg.num_clients <= 0) {
                    std::cerr << "[Server] Invalid 'C' config package from FD " << client_fd << "\n";
                    break;
                }
                {
                    std::lock_guard<std::mutex> lock(server_mutex);
                    if (training_started) {
                        std::cerr << "[Server] Ignoring 'C' because training already started.\n";
                        break;
                    }
                    master_pkg = std::move(incoming);
                    expected_clients = master_pkg.cfg.num_clients;
                    config_received = true;
                    std::cout << "[Server] Received Master config 'C': "
                              << "min_clients=" << expected_clients
                              << ", layers=" << master_pkg.dims.size()
                              << ", epochs=" << master_pkg.cfg.num_epochs
                              << ", batch_size=" << master_pkg.cfg.batch_size
                              << ", samples=" << master_pkg.num_samples
                              << " (currently registered: " << registered_clients.size() << ").\n";
                }
                tryDistributeAndStart();
                break;
            }
            case 'W':
            case 'L': {
                if (payload.size() % sizeof(float) != 0) {
                    std::cerr << "[Server] Corrupted cube byte size from FD " << client_fd << "\n";
                    break;
                }
                size_t num_floats = payload.size() / sizeof(float);
                std::vector<float> cube(num_floats);
                if (num_floats > 0) {
                    std::memcpy(cube.data(), payload.data(), payload.size());
                }

                std::vector<std::vector<float>> batch_to_avg;
                char reply_header = (H == 'L') ? 'L' : 'A';
                bool ready = false;

                {
                    std::lock_guard<std::mutex> lock(server_mutex);
                    if (!training_started) break;

                    // Only accept cubes from admitted active_clients
                    if (std::find(active_clients.begin(), active_clients.end(), client_fd) == active_clients.end()) {
                        break;
                    }

                    int quorum = static_cast<int>(active_clients.size());
                    received_cubes.push_back(std::move(cube));
                    std::cout << "[Server] Received '" << H << "' from FD " << client_fd
                              << " (" << received_cubes.size() << "/" << quorum << " cubes)\n";

                    if (quorum > 0 && static_cast<int>(received_cubes.size()) >= quorum) {
                        epoch_round++;
                        batch_to_avg = std::move(received_cubes);
                        received_cubes.clear();
                        ready = true;
                    }
                }

                if (ready) {
                    std::vector<float> avg_cube = average_cubes(batch_to_avg);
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

    {
        std::lock_guard<std::mutex> lock(server_mutex);
        registered_clients.erase(
            std::remove(registered_clients.begin(), registered_clients.end(), client_fd),
            registered_clients.end()
        );
        active_clients.erase(
            std::remove(active_clients.begin(), active_clients.end(), client_fd),
            active_clients.end()
        );
    }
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

    listen(server_fd, 32);
    std::cout << "[Server] Listening on port 8080 (waiting for Master client)...\n";

    while (true) {
        SOCKET client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd != INVALID_SOCKET) {
            bool reject_now = false;
            {
                std::lock_guard<std::mutex> lock(server_mutex);
                if (training_started) {
                    reject_now = true;
                }
            }

            if (reject_now) {
                std::cout << "[Server] Rejected connection (FD: " << client_fd
                          << ") — training already in progress.\n";
                sendTextMessage(client_fd, 'R',
                    "Training has already started. Server is not admitting new clients.");
                closesocket(client_fd);
                continue;
            }

            std::thread(handle_client, client_fd).detach();
        }
    }

    closesocket(server_fd);
    WSACleanup();
    return 0;
}