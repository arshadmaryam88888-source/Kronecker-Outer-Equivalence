"""
AdaFisher: Fisher Information-based Adaptive Optimizers for PyTorch
"""

from .optimizer import (
    AdaFisher,
    AdaFisherW,
    AdaFisherBackBone,
    Compute_H_D,
    Compute_S_D,
    MinMaxNormalization,
    update_running_avg,
    smart_detect_inf,
)

__version__ = "1.0.0"
__author__ = "Maryam Arshad, Muhammad Khuram Shahzad"
__all__ = ["AdaFisher", "AdaFisherW", "AdaFisherBackBone"]
