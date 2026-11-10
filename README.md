<<<<<<< HEAD
# AdaFisher

**KOFIM**
**Fisher Information-based Adaptive Optimizers for PyTorch**

AdaFisher and AdaFisherW are second-order optimizers that leverage the **diagonal Fisher Information Matrix (FIM)** to adaptively scale gradient updates, enabling faster convergence and improved generalization on deep learning tasks.

---

## Key Features

- **Second-order information**: Uses Kronecker-factored diagonal FIM approximation via `H_D ⊗ S_D`
- **Algebraic equivalence**: Kronecker outer-product identity (`kron` ≡ `outer`) proven and validated
- **Optimized implementation**: `torch.outer()` path is **1.71× faster on GPU**, **5.50× faster on CPU** vs. the original `kron()` path
- **Drop-in replacement**: Same interface as standard PyTorch optimizers
- **Multi-GPU support**: Distributed aggregation of Kronecker factors via `torch.distributed`
- **Broad layer support**: `Linear`, `Conv2d`, `BatchNorm2d`, `LayerNorm`

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/adafisher.git
cd adafisher
pip install -e .
```

**Requirements:** Python ≥ 3.8, PyTorch ≥ 1.13

---

## Quick Start

```python
import torch
from adafisher import AdaFisher

model = MyModel()
optimizer = AdaFisher(
    model,
    lr=1e-3,
    beta=0.9,
    Lambda=1e-3,
    gamma=0.8,
    TCov=100,
    weight_decay=0,
    use_optimized=True,   # True  → torch.outer() (fast)
                          # False → torch.kron()   (original)
)

for inputs, targets in dataloader:
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
```

---

## Optimizers

| Class | Weight Decay Style |
|---|---|
| `AdaFisher` | Decoupled (AdaGrad-style) |
| `AdaFisherW` | Coupled (AdamW-style) |

Both share the same `AdaFisherBackBone` and accept identical constructor arguments.

---

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `lr` | `1e-3` | Learning rate |
| `beta` | `0.9` | EMA coefficient for first moment |
| `Lambda` | `1e-3` | Damping / regularization |
| `gamma` | `0.8` | EMA coefficient for Kronecker factors |
| `TCov` | `100` | Steps between covariance updates |
| `weight_decay` | `0` | L2 regularization coefficient |
| `dist` | `False` | Enable multi-GPU aggregation |
| `use_optimized` | `True` | Use `torch.outer()` instead of `kron()` |

---

## Mathematical Background

The FIM diagonal approximation is factored as:

```
F̃ = S_D ⊗ H_D + λI
```

where `H_D` is the diagonal of the activation covariance and `S_D` is the diagonal of the gradient covariance. The Kronecker product of two diagonal vectors equals their outer product reshaped — this algebraic identity is the core theoretical contribution of the accompanying paper.

**Paper:** *Kronecker–Outer Product Equivalence in AdaFisher: Algebraic Identity and CUDA Kernel Optimizations*  
SEECS, NUST — Maryam Arshad, Muhammad Khuram Shahzad

---

## Repository Structure

```
adafisher/
├── adafisher/
│   ├── __init__.py       # Package exports
│   └── optimizer.py      # Core implementation
├── tests/
│   └── test_equivalence.py   # TOST equivalence validation
├── examples/
│   └── mnist_example.py      # Minimal training example
├── benchmarks/
│   └── benchmark_outer_vs_kron.py  # Speed comparison
├── docs/
│   └── math_derivation.md    # Kronecker–outer identity proof
├── requirements.txt
├── setup.py
└── README.md
```

---

## Equivalence Validation

The `use_optimized=True` and `use_optimized=False` modes produce **mathematically identical updates**. Validated via TOST (Two One-Sided Tests) across multiple seeds:

```
Mean accuracy difference: 0.0000% across all seeds
TOST result: EQUIVALENT within ε = 0.5%
```

Run validation yourself:
```bash
python tests/test_equivalence.py
```

---

## License

MIT License — see [LICENSE](LICENSE)
=======
# KOFIM: Kronecker-Outer Equivalence for Fisher Information Matrix Optimization and Redundancy Elimination

An optimized implementation of **KOFIM: Kronecker-Outer Equivalence for Fisher Information Matrix Optimization and Redundancy Elimination** for accelerating **second-order deep learning optimization** by replacing redundant **Kronecker product operations** with mathematically equivalent **outer product computations**.

## Overview

This repository implements an optimized version of the **AdaFisher/AdaFisherW optimizer** using the **Fisher Information Matrix (FIM)** approximation. The proposed **Kronecker–Outer Equivalence** reformulates the conventional Kronecker-based FIM block computation:
>>>>>>> 9bb71c66976ada8f510327c96e1625280d210951
