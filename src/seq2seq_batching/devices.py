"""Waiting for a device, and keeping the memory of the Apple GPU within what a small Mac has."""
from __future__ import annotations

import torch

MOST_RESERVED = 3 * 2**30


def synchronize(device: str) -> None:
    if device != "cpu":
        getattr(torch, device).synchronize()


def reserved(device: str) -> int | None:
    """What PyTorch has taken from the system for this device: memory in use, and freed pieces that it keeps."""
    return torch.mps.driver_allocated_memory() if device == "mps" else torch.cuda.memory_reserved() if device == "cuda" else None


def return_free_memory(device: str, most: int = MOST_RESERVED) -> bool:
    """Called after every batch: gives freed pieces of Apple GPU memory back to the system, if more than ``most`` is reserved.

    Batches of many different shapes leave pieces of many different sizes, and PyTorch keeps them all. It starts to clean up by
    itself at 1.4 times the size that Apple recommends for the GPU. On a Mac with 8 GB that is 7.6 GB, more than there is: a
    trial with random batches of 64 was slowed down by swapping and then ended by the system. Cleaning takes time, and a
    strategy needs it more often, the more different shapes it has. So this cost belongs to the strategy.
    """
    if device != "mps" or torch.mps.driver_allocated_memory() <= most:
        return False
    torch.mps.synchronize()  # memory that the GPU still works with cannot be returned
    torch.mps.empty_cache()
    return True
