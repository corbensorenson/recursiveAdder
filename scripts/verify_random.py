#!/usr/bin/env python3
"""Random fixed-width verification for decimal addition."""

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


def to_lsd_tensor(values: list[str]) -> torch.Tensor:
    rows = [[ord(ch) - 48 for ch in value[::-1]] for value in values]
    return torch.tensor(rows, dtype=torch.float32)


def decode_row(digits_row: torch.Tensor, carry_value: float) -> str:
    chars = [str(int(x)) for x in digits_row.tolist()]
    if int(carry_value) == 1:
        chars.append("1")
    return "".join(reversed(chars)).lstrip("0") or "0"


def verify_python(cases: int, digits: int, seed: int) -> int:
    rng = random.Random(seed)
    for i in range(cases):
        a = random_fixed_width_decimal(rng, digits)
        b = random_fixed_width_decimal(rng, digits)
        got = add_str(a, b)
        exp = str(int(a) + int(b))
        if got != exp:
            raise AssertionError(f"Pure-Python mismatch at {i}: {a}+{b} -> {got} != {exp}")
    return cases


def verify_torch(cases: int, digits: int, seed: int, batch_size: int) -> int:
    rng = random.Random(seed)
    model = MinimalAdderRNN()
    checked = 0

    while checked < cases:
        m = min(batch_size, cases - checked)
        a_values = [random_fixed_width_decimal(rng, digits) for _ in range(m)]
        b_values = [random_fixed_width_decimal(rng, digits) for _ in range(m)]
        a_t = to_lsd_tensor(a_values)
        b_t = to_lsd_tensor(b_values)
        digits_t, carry_t = model(a_t, b_t)

        for i in range(m):
            got = decode_row(digits_t[i], carry_t[i].item())
            exp = str(int(a_values[i]) + int(b_values[i]))
            if got != exp:
                raise AssertionError(
                    f"Torch mismatch at {checked+i}: {a_values[i]}+{b_values[i]} -> {got} != {exp}"
                )
        checked += m

    return checked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random fixed-width verification")
    parser.add_argument("--digits", type=int, default=10, help="Number of digits per operand")
    parser.add_argument("--N", type=int, default=100000, help="Number of random cases")
    parser.add_argument("--seed", type=int, default=9090, help="Random seed")
    parser.add_argument("--batch-size", type=int, default=2000, help="Torch batch size")
    parser.add_argument(
        "--impl",
        choices=("both", "python", "torch"),
        default="both",
        help="Implementation(s) to verify (default: both)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.digits < 1:
        raise ValueError("--digits must be >= 1")
    if args.N < 1:
        raise ValueError("--N must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    if args.impl in ("both", "python"):
        py_cases = verify_python(args.N, args.digits, args.seed)
        print(f"PY_RANDOM_OK digits={args.digits} seed={args.seed} cases={py_cases}")

    if args.impl in ("both", "torch"):
        torch_cases = verify_torch(args.N, args.digits, args.seed, args.batch_size)
        print(f"TORCH_RANDOM_OK digits={args.digits} seed={args.seed} cases={torch_cases}")


if __name__ == "__main__":
    main()
