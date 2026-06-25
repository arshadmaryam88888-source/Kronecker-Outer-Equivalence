"""
Minimal training example using AdaFisher on synthetic data.
Replace the dataset with torchvision.datasets.MNIST for real use.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adafisher import AdaFisher, AdaFisherW


# ── Model ────────────────────────────────────────────────────────────────────

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


# ── Training loop ─────────────────────────────────────────────────────────────

def train(model, optimizer, loader, criterion, epochs=5):
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0.0, 0, 0
        for x, y in loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        print(f"Epoch {epoch:2d} | loss={total_loss/total:.4f} | acc={100*correct/total:.2f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)

    # Synthetic dataset (replace with real data)
    x = torch.randn(1024, 784)
    y = torch.randint(0, 10, (1024,))
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

    criterion = nn.CrossEntropyLoss()

    print("=== AdaFisher (use_optimized=True) ===")
    model = SimpleMLP()
    optimizer = AdaFisher(model, lr=1e-3, beta=0.9, Lambda=1e-3, gamma=0.8, TCov=100)
    train(model, optimizer, loader, criterion)

    print("\n=== AdaFisherW (use_optimized=True) ===")
    model = SimpleMLP()
    optimizer = AdaFisherW(model, lr=1e-3, beta=0.9, Lambda=1e-3, gamma=0.8, TCov=100, weight_decay=1e-4)
    train(model, optimizer, loader, criterion)
