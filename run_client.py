import os
import time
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
        super(MulticlassClassifier, self).__init__()
        # Shared dynamic backbone synchronized with the server via weight cubes
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        # Local-only training heads (never packed or sent to the server)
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
    # Packs ONLY model.layers so cube size matches server's ARCH_DIMS
    parts = []
    for layer in model.layers:
        parts.append(layer.weight.detach().cpu().numpy().astype("<f4").ravel())
        parts.append(layer.bias.detach().cpu().numpy().astype("<f4").ravel())
    return np.concatenate(parts)

def unpack_cube(model: MulticlassClassifier, flat_cube: np.ndarray):
    # Updates ONLY model.layers from server's averaged cube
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

def wait_for_server_cube():
    while True:
        H, _, cube = fl_client.poll_msg()
        if H in ("A", "L"):
            return H, cube
        time.sleep(0.01)

# --- 1. Connect to FL Server & Receive Architecture ('S') and Start Signal ('T') ---
if not fl_client.connect_client("127.0.0.1", 8080):
    raise SystemExit("Could not connect to FL server.")

arch_dims = None
started = False
while not (arch_dims is not None and started):
    H, msg_dims, _ = fl_client.poll_msg()
    if H == "S":
        arch_dims = msg_dims
        print(f"[Client] Received architecture 'S': {arch_dims}")
    elif H == "T":
        started = True
        print("[Client] Received start signal 'T'")
    time.sleep(0.02)

input_dim = arch_dims[0]
num_classes = arch_dims[-1]
batch_size = 50
num_epochs = 5
max_batches = 2

# --- 2. Load Dataset (falls back to synthetic data if CSV path is missing locally) ---
import sys

# Usage: python run_client.py 0   (or 1, or 2)
client_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
num_clients = 3

# --- 2. Load Dataset & Slice Partition for This Client ---
csv_path = "Dataset of Diabetes .csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path, header=None, skiprows=1)
    # Deterministic shuffle before partitioning so classes are balanced across clients
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Split rows evenly into num_clients chunks
    chunks = np.array_split(df, num_clients)
    client_df = chunks[client_id]
    print(f"[Client {client_id}] Loaded {len(client_df)} rows (out of {len(df)} total)")

    X_np = client_df.iloc[:, :input_dim].values.astype(np.float32)
    labels_np = client_df.iloc[:, -1].values.astype(np.int64)
    X = torch.tensor(X_np)
    y = F.one_hot(torch.tensor(labels_np), num_classes=num_classes).float()
else:
    num_samples = 1000
    X = torch.randn(num_samples, input_dim)
    active_indices = torch.randint(0, num_classes, (num_samples,))
    y = F.one_hot(active_indices, num_classes=num_classes).float()

dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# --- 3. Initialize Model from Server Architecture ---
model = MulticlassClassifier(arch_dims)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

train_tracker, test_tracker, accuracy_tracker = [], [], []
training_finished = False

try:
    # --- 4. Federated Training Loop (5 Epochs, 2 Batches per Epoch) ---
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        batches_run = 0

        # Run all batches (2 backpropagations) for this epoch
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            if batch_idx >= max_batches:
                break

            optimizer.zero_grad()
            logits, log_vars = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches_run += 1

        # After the batch loop finishes, send ONLY model.layers ('W', or 'L' on the final epoch)
        is_last_epoch = (epoch == num_epochs - 1)
        send_header = "L" if is_last_epoch else "W"

        fl_client.send_cube(send_header, pack_cube(model))

        # Wait for server's averaged cube ('A' or final 'L') before next epoch / finish
        reply_H, avg_cube = wait_for_server_cube()
        unpack_cube(model, avg_cube)
        print(f"[Epoch {epoch+1}/{num_epochs} | {batches_run} batches done] "
              f"Sent '{send_header}' -> Received '{reply_H}'")

        if reply_H == "L":
            training_finished = True

        train_tracker.append(epoch_loss / batches_run)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_tracker[-1]:.4f} | ", end="")

        # Evaluation on test set
        model.eval()
        test_loss = 0.0
        total = 0
        num_correct = 0
        y_true = []
        y_pred = []
        log_vars_all = []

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
                log_vars_all.append(log_vars)

        test_tracker.append(test_loss / len(test_loader))
        accuracy_tracker.append(num_correct / total)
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