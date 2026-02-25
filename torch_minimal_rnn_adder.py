"""PyTorch minimal ReLU-RNN adder for exact base-10 digit-wise addition."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def _as_float_tensor(value: Any, device: torch.device) -> Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


class MinimalAdderCell(nn.Module):
    """Single recurrent cell implementing one digit-addition step."""

    def __init__(self) -> None:
        super().__init__()
        # Explicitly store constants so scalar counting is transparent.
        self.register_buffer("sum_weights", torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("thresholds", torch.tensor([9.0, 10.0], dtype=torch.float32))
        self.register_buffer("ten", torch.tensor(10.0, dtype=torch.float32))

    def forward(self, a: Any, b: Any, c: Any) -> tuple[Tensor, Tensor]:
        device = self.sum_weights.device
        a_t = _as_float_tensor(a, device)
        b_t = _as_float_tensor(b, device)
        c_t = _as_float_tensor(c, device)

        s = self.sum_weights[0] * a_t + self.sum_weights[1] * b_t + self.sum_weights[2] * c_t
        u = torch.relu(s - self.thresholds[0])
        v = torch.relu(s - self.thresholds[1])
        carry = u - v
        digit = s - self.ten * carry
        return digit, carry


class MinimalAdderRNN(nn.Module):
    """Iterates MinimalAdderCell over LSD->MSD digit sequences."""

    def __init__(self, cell: MinimalAdderCell | None = None) -> None:
        super().__init__()
        self.cell = cell if cell is not None else MinimalAdderCell()

    def _normalize_digit_tensor(self, value: Any, name: str) -> Tensor:
        device = self.cell.sum_weights.device
        t = _as_float_tensor(value, device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.ndim != 2:
            raise ValueError(f"{name} must have shape (batch, seq) or (seq,)")
        return t

    def _normalize_carry(self, value: Any, batch_size: int, device: torch.device) -> Tensor:
        t = _as_float_tensor(value, device)
        if t.ndim == 0:
            return t.expand(batch_size)
        if t.ndim == 1 and t.shape[0] == batch_size:
            return t
        raise ValueError("initial_carry must be a scalar or shape (batch,)")

    def forward(
        self,
        a_digits: Any,
        b_digits: Any,
        initial_carry: Any | None = None,
    ) -> tuple[Tensor, Tensor]:
        a_t = self._normalize_digit_tensor(a_digits, "a_digits")
        b_t = self._normalize_digit_tensor(b_digits, "b_digits")

        batch_a, seq_a = a_t.shape
        batch_b, seq_b = b_t.shape
        if batch_a != batch_b:
            raise ValueError("a_digits and b_digits must have the same batch size")

        device = self.cell.sum_weights.device
        batch_size = batch_a
        max_seq = seq_a if seq_a >= seq_b else seq_b
        zeros = torch.zeros(batch_size, device=device, dtype=torch.float32)

        if initial_carry is None:
            carry = zeros.clone()
        else:
            carry = self._normalize_carry(initial_carry, batch_size, device)

        out_digits = []
        for i in range(max_seq):
            da = a_t[:, i] if i < seq_a else zeros
            db = b_t[:, i] if i < seq_b else zeros
            digit, carry = self.cell(da, db, carry)
            out_digits.append(digit)

        if out_digits:
            digits = torch.stack(out_digits, dim=1)
        else:
            digits = torch.zeros((batch_size, 0), device=device, dtype=torch.float32)
        return digits, carry


def count_params(module: nn.Module | None = None) -> dict[str, int]:
    """Report parameter counts under three conventions."""
    if module is None:
        module = MinimalAdderCell()

    trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    stored_scalar_constants = sum(b.numel() for b in module.buffers())

    if hasattr(module, "thresholds") and isinstance(getattr(module, "thresholds"), Tensor):
        non_obvious_constants = int(getattr(module, "thresholds").numel())
    else:
        non_obvious_constants = 2

    return {
        "trainable_params": int(trainable_params),
        "stored_scalar_constants": int(stored_scalar_constants),
        "non_obvious_constants": int(non_obvious_constants),
    }


def count_neurons() -> dict[str, int]:
    """Report neuron/unit counts for the minimal recurrent cell."""
    return {
        "input_units": 3,       # a, b, carry_in
        "relu_units": 2,        # ReLU(s-9), ReLU(s-10)
        "state_units": 1,       # carry state
        "output_units": 2,      # digit_out, carry_out
    }


__all__ = ["MinimalAdderCell", "MinimalAdderRNN", "count_params", "count_neurons"]
