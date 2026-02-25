#!/usr/bin/env python3
"""Long-sequence verification for decimal addition."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_rnn_adder import add_str
from torch_minimal_rnn_adder import MinimalAdderRNN


def random_fixed_width_decimal(rng: random.Random, digits: int) -> str:
    first = str(rng.randint(1, 9))
    rest = "".join(str(rng.randint(0, 9)) for _ in range(digits - 1))
    return first + rest


def to_lsd_tensor(value: str) -> torch.Tensor:
    row = [ord(ch) - 48 for ch in value[::-1]]
    return torch.tensor([row], dtype=torch.float32)


def decode_row(digits_row: torch.Tensor, carry_value: float) -> str:
    chars = [str(int(x)) for x in digits_row.tolist()]
    if int(carry_value) == 1:
        chars.append("1")
    return "".join(reversed(chars)).lstrip("0") or "0"


def verify_case(digits: int, seed: int) -> None:
    rng = random.Random(seed)
    a = random_fixed_width_decimal(rng, digits)
    b = random_fixed_width_decimal(rng, digits)
    expected = str(int(a) + int(b))

    got_python = add_str(a, b)
    if got_python != expected:
        raise AssertionError("Pure-Python long-case mismatch")

    model = MinimalAdderRNN()
    a_t = to_lsd_tensor(a)
    b_t = to_lsd_tensor(b)
    out_digits, out_carry = model(a_t, b_t)
    got_torch = decode_row(out_digits[0], out_carry[0].item())
    if got_torch != expected:
        raise AssertionError("Torch long-case mismatch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-sequence verification")
    parser.add_argument("--digits", type=int, default=5000, help="Digits per operand")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.digits < 1:
        raise ValueError("--digits must be >= 1")

    # Python 3.11+ may cap str->int digits unless disabled.
    if hasattr(sys, "set_int_max_str_digits"):
        try:
            sys.set_int_max_str_digits(0)
        except ValueError:
            pass

    verify_case(args.digits, args.seed)
    print(f"LONG_OK digits={args.digits} seed={args.seed}")


if __name__ == "__main__":
    main()
