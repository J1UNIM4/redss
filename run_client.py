import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np
import pandas as pd
import fl_client


class MulticlassClassifier(nn.Module):
    def __init__(self, dims: list[int]):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        last_dim = dims[-1]
        num_classes = dims[-1]
        self.class_logits = nn.Linear(last_dim, num_classes)
        self.class_log_vars = nn.Linear(last_dim, num_classes)

    def forward(self, x: torch.Tensor):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        features = F.relu(x)
        logits = self.class_logits(features)
        log_vars = self.class_log_vars(features)
        return logits, log_vars


def pack_cube(model: MulticlassClassifier) -> np.ndarray:
    parts = []
    for layer in model.layers:
        parts.append(layer.weight.detach().cpu().numpy().astype("<f4").ravel())
        parts.append(layer.bias.detach().cpu().numpy().astype("<f4").ravel())
    return np.concatenate(parts)


def unpack_cube(model: MulticlassClassifier, flat_cube: np.ndarray):
    pos = 0
    with torch.no_grad():
        for layer in model.layers:
            w_size = layer.weight.numel()
            W = flat_cube[pos : pos + w_size].reshape(layer.weight.shape)
            pos += w_size

            b_size = layer.bias.numel()
            b = flat_cube[pos : pos + b_size]
            pos += b_size

            layer.weight.copy_(torch.from_numpy(W))
            layer.bias.copy_(torch.from_numpy(b))


def prompt_master_hyperparameters() -> dict:
    print("\n--- Configure Federation Hyperparameters ---")
    while True:
        try:
            num_min_clients = int(input("Enter num_min_clients (e.g., 3): ").strip())
            if num_min_clients < 1:
                raise ValueError("num_min_clients must be at least 1.")

            num_layers = int(input("Enter num_layers (e.g., 4): ").strip())
            if num_layers < 2:
                raise ValueError("num_layers must be at least 2 (input + output).")

            raw_layers = input(f"Enter {num_layers} layer sizes separated by spaces (e.g., 9 16 16 2): ").strip()
            arch_dims = [int(v) for v in raw_layers.split()]
            if len(arch_dims) != num_layers:
                raise ValueError(f"Expected {num_layers} numbers, got {len(arch_dims)}.")

            num_epochs = int(input("Enter num_epochs (e.g., 5): ").strip())
            if num_epochs < 1:
                raise ValueError("num_epochs must be at least 1.")

            batch_size = int(input("Enter batch_size (e.g., 2): ").strip())
            if batch_size < 1:
                raise ValueError("batch_size must be at least 1.")

            csv_path = input("Enter dataset filename (e.g., dataset_diabetes.csv): ").strip()
            if not csv_path:
                csv_path = "dataset_diabetes.csv"

            return {
                "num_clients": num_min_clients,
                "arch_dims": arch_dims,
                "num_epochs": num_epochs,
                "max_batches": 0,
                "batch_size": batch_size,
                "learning_rate": 0.001,
                "csv_path": csv_path,
            }
        except ValueError as err:
            print(f"[Input Error] {err} Please try again.\n")


def load_full_dataset(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    input_dim = cfg["arch_dims"][0]
    num_classes = cfg["arch_dims"][-1]
    csv_path = cfg["csv_path"]

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, header=None, skiprows=1)
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        X_np = df.iloc[:, :input_dim].values.astype("<f4")
        y_np = df.iloc[:, -1].values.astype("<i8")
        print(f"[Master] Loaded {len(df)} rows ({input_dim} features) from '{csv_path}'")
        return X_np, y_np

    num_samples = 1200
    rng = np.random.default_rng(42)
    X_np = rng.standard_normal((num_samples, input_dim)).astype("<f4")
    y_np = rng.integers(0, num_classes, size=(num_samples,), dtype="<i8")
    print(f"[Master] '{csv_path}' not found; generated {num_samples} synthetic samples ({input_dim} features).")
    return X_np, y_np


def wait_for_server_cube():
    while True:
        H, payload = fl_client.wait_msg(200)
        if H in ("A", "L"):
            return H, payload


# --- 1. Connect to FL Server & Negotiate Role ---
if not fl_client.connect_client("127.0.0.1", 8080):
    raise SystemExit("Could not connect to FL server.")

dist_data = None
started = False

try:
    while not (dist_data is not None and started):
        H, payload = fl_client.wait_msg(200)
        if H == "R":
            print(f"\n[Server Rejected Connection] {payload}")
            raise SystemExit(0)
        elif H == "M":
            print(f"\n[Server Notice]\n{payload}")
            master_cfg = prompt_master_hyperparameters()
            X_full, y_full = load_full_dataset(master_cfg)
            print("[Master] Sending hyperparameters and dataset ('C') to server...")
            fl_client.send_config_and_data(
                num_clients=master_cfg["num_clients"],
                arch_dims=master_cfg["arch_dims"],
                num_epochs=master_cfg["num_epochs"],
                max_batches=master_cfg["max_batches"],
                batch_size=master_cfg["batch_size"],
                learning_rate=master_cfg["learning_rate"],
                X=X_full,
                y=y_full,
            )
        elif H == "S":
            print(f"\n[Server Notice] {payload}")
        elif H == "D":
            dist_data = payload
            print(f"[Client] Received distributed dataset 'D': {len(dist_data['X'])} samples, "
                  f"config={dist_data['config']}")
        elif H == "T":
            started = True
            print("[Client] Received start signal 'T'")

    cfg = dist_data["config"]
    arch_dims = cfg["arch_dims"]
    num_classes = arch_dims[-1]
    batch_size = cfg["batch_size"]
    num_epochs = cfg["num_epochs"]
    max_batches = cfg["max_batches"]
    lr = cfg["learning_rate"]

    # --- 2. Build Local DataLoaders from Server-Assigned Partition ---
    X = torch.from_numpy(dist_data["X"].copy())
    y = F.one_hot(torch.from_numpy(dist_data["y"].copy()), num_classes=num_classes).float()

    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # --- 3. Initialize Model from Master Architecture ---
    model = MulticlassClassifier(arch_dims)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_tracker, test_tracker, accuracy_tracker = [], [], []
    training_finished = False

    # --- 4. Federated Training Loop ---
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        batches_run = 0

        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break

            optimizer.zero_grad()
            logits, log_vars = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches_run += 1

        is_last_epoch = (epoch == num_epochs - 1)
        send_header = "L" if is_last_epoch else "W"
        fl_client.send_cube(send_header, pack_cube(model))

        reply_H, avg_cube = wait_for_server_cube()
        unpack_cube(model, avg_cube)
        print(f"[Epoch {epoch+1}/{num_epochs} | {batches_run} batches done] "
              f"Sent '{send_header}' -> Received '{reply_H}'")

        if reply_H == "L":
            training_finished = True

        train_tracker.append(epoch_loss / max(batches_run, 1))
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_tracker[-1]:.4f} | ", end="")

        model.eval()
        test_loss = 0.0
        total = 0
        num_correct = 0
        y_true, y_pred = [], []

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                logits, log_vars = model(batch_x)
                loss = criterion(logits, batch_y)
                test_loss += loss.item()

                predictions = torch.argmax(logits, dim=1)
                targets = torch.argmax(batch_y, dim=1)
                total += batch_x.size(0)
                num_correct += (predictions == targets).sum().item()

                y_true.extend(targets.tolist())
                y_pred.extend(predictions.tolist())

        test_tracker.append(test_loss / max(len(test_loader), 1))
        accuracy_tracker.append(num_correct / max(total, 1))
        print(f"Test loss: {test_tracker[-1]:.4f} | Accuracy: {accuracy_tracker[-1]:.4f}")

        if training_finished:
            print("[Client] Received final 'L' from server. Training finished!")
            break

finally:
    fl_client.close_client()

# --- 5. Plots & Classification Report ---
plt.figure(figsize=(8, 4))
plt.plot(train_tracker, marker='o', label='Training loss')
plt.plot(test_tracker, label='Test loss')
plt.plot(accuracy_tracker, label='Test accuracy')
plt.title("Federated Training Metrics Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(num_classes)))
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, digits=3))