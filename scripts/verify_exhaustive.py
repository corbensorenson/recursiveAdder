#!/usr/bin/env python3
"""Exhaustive verification for fixed-width decimal addition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_rnn_adder import add_str
from torch_minimal_rnn_adder import MinimalAdderRNN


def to_lsd_digits(value: int, width: int) -> list[int]:
    return [ord(ch) - 48 for ch in f"{value:0{width}d}"[::-1]]


def decode_row(digits_row: torch.Tensor, carry_value: float) -> str:
    chars = [str(int(x)) for x in digits_row.tolist()]
    if int(carry_value) == 1:
        chars.append("1")
    return "".join(reversed(chars)).lstrip("0") or "0"


def verify_pure_python(width: int) -> int:
    limit = 10 ** width
    checked = 0
    for a in range(limit):
        sa = f"{a:0{width}d}"
        for b in range(limit):
            sb = f"{b:0{width}d}"
            got = add_str(sa, sb)
            exp = str(a + b)
            if got != exp:
                raise AssertionError(f"Pure-Python mismatch: {sa}+{sb} -> {got} != {exp}")
            checked += 1
    return checked


def verify_torch(width: int) -> int:
    limit = 10 ** width
    model = MinimalAdderRNN()
    b_values = list(range(limit))
    b_rows = [to_lsd_digits(b, width) for b in b_values]
    b_t = torch.tensor(b_rows, dtype=torch.float32)

    checked = 0
    for a in range(limit):
        a_row = torch.tensor(to_lsd_digits(a, width), dtype=torch.float32).unsqueeze(0)
        a_t = a_row.expand(limit, -1).clone()
        digits, carry = model(a_t, b_t)
        for idx, b in enumerate(b_values):
            got = decode_row(digits[idx], carry[idx].item())
            exp = str(a + b)
            if got != exp:
                raise AssertionError(f"Torch mismatch: {a:0{width}d}+{b:0{width}d} -> {got} != {exp}")
            checked += 1
    return checked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exhaustive fixed-width verification")
    parser.add_argument("--n", type=int, default=3, help="Digit width (default: 3)")
    parser.add_argument(
        "--impl",
        choices=("both", "python", "torch"),
        default="both",
        help="Implementation(s) to verify (default: both)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n < 1:
        raise ValueError("--n must be >= 1")

    if args.impl in ("both", "python"):
        py_cases = verify_pure_python(args.n)
        print(f"PY_EXHAUSTIVE_OK n={args.n} cases={py_cases}")

    if args.impl in ("both", "torch"):
        torch_cases = verify_torch(args.n)
        print(f"TORCH_EXHAUSTIVE_OK n={args.n} cases={torch_cases}")


if __name__ == "__main__":
    main()
