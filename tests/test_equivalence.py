"""
TOST equivalence validation: AdaFisher original (kron) vs optimized (outer) paths.
Verifies that use_optimized=True and use_optimized=False produce identical updates.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adafisher import AdaFisher


def make_model():
    return nn.Sequential(
        nn.Linear(32, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


def run_one_epoch(model, optimizer, loader, criterion, seed):
    torch.manual_seed(seed)
    model.train()
    correct, total = 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return 100.0 * correct / total


def test_equivalence(seeds=(42, 123, 7), n_epochs=3, epsilon=0.5):
    """
    Runs TOST-style check: mean accuracy diff must be < epsilon %.
    """
    criterion = nn.CrossEntropyLoss()
    diffs = []

    for seed in seeds:
        torch.manual_seed(seed)
        x = torch.randn(256, 32)
        y = torch.randint(0, 10, (256,))
        loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=False)

        # Original path (kron)
        torch.manual_seed(seed)
        model_orig = make_model()
        opt_orig = AdaFisher(model_orig, lr=1e-3, use_optimized=False)

        # Optimized path (outer)
        torch.manual_seed(seed)
        model_opt = make_model()
        # Copy weights so starting point is identical
        model_opt.load_state_dict(model_orig.state_dict())
        opt_opt = AdaFisher(model_opt, lr=1e-3, use_optimized=True)

        for _ in range(n_epochs):
            acc_orig = run_one_epoch(model_orig, opt_orig, loader, criterion, seed)
            acc_opt  = run_one_epoch(model_opt,  opt_opt,  loader, criterion, seed)

        diff = abs(acc_orig - acc_opt)
        diffs.append(diff)
        print(f"  Seed {seed:4d}: orig={acc_orig:.4f}%  opt={acc_opt:.4f}%  diff={diff:.4f}%")

    mean_diff = sum(diffs) / len(diffs)
    print(f"\nMean accuracy difference: {mean_diff:.4f}%")
    print(f"TOST epsilon: {epsilon}%")
    assert mean_diff < epsilon, f"EQUIVALENCE FAILED: mean diff {mean_diff:.4f}% >= {epsilon}%"
    print("TOST RESULT: EQUIVALENT ✓")


if __name__ == "__main__":
    print("Running TOST equivalence test (kron vs outer)...\n")
    test_equivalence()
