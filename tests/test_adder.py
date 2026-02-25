import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimal_rnn_adder import add_int, add_str, relu_step
from torch_minimal_rnn_adder import MinimalAdderCell, MinimalAdderRNN, count_neurons, count_params


def _to_lsd_tensor(values: list[str]) -> torch.Tensor:
    max_len = max(len(v) for v in values) if values else 0
    rows = []
    for value in values:
        digits = [ord(ch) - 48 for ch in reversed(value)]
        digits.extend([0] * (max_len - len(digits)))
        rows.append(digits)
    return torch.tensor(rows, dtype=torch.float32)


def _from_lsd_tensor(digits: torch.Tensor, carry: torch.Tensor) -> list[str]:
    out = []
    for i in range(digits.shape[0]):
        chars = [str(int(x)) for x in digits[i].tolist()]
        if int(carry[i].item()) == 1:
            chars.append("1")
        total = "".join(reversed(chars)).lstrip("0")
        out.append(total or "0")
    return out


def test_single_step_exhaustive_python_and_torch():
    cell = MinimalAdderCell()
    for a in range(10):
        for b in range(10):
            for c in (0, 1):
                s = a + b + c
                expected_digit = s % 10
                expected_carry = s // 10

                py_digit, py_carry = relu_step(a, b, c)
                assert py_digit == expected_digit
                assert py_carry == expected_carry

                torch_digit, torch_carry = cell(float(a), float(b), float(c))
                assert torch_digit.item() == float(expected_digit)
                assert torch_carry.item() == float(expected_carry)


def test_random_multi_digit_add_str():
    rng = random.Random(12345)
    for _ in range(500):
        len_a = rng.randint(1, 50)
        len_b = rng.randint(1, 50)
        a = "".join(str(rng.randint(0, 9)) for _ in range(len_a))
        b = "".join(str(rng.randint(0, 9)) for _ in range(len_b))
        assert int(add_str(a, b)) == int(a) + int(b)


def test_edge_cases():
    assert add_str("0", "0") == "0"
    assert add_str("0000", "000") == "0"
    assert add_str("9", "1") == "10"
    assert add_str("9999999999", "9999999999") == str(9999999999 + 9999999999)
    assert add_int(0, 0) == 0
    assert add_int(123, 456) == 579


def test_carry_chain():
    for k in (1, 2, 10, 100, 1000):
        a = "9" * k
        b = "1"
        assert add_str(a, b) == str(int(a) + 1)


def test_very_long_numbers_5000_digits():
    rng = random.Random(2026)
    a = "".join(str(rng.randint(0, 9)) for _ in range(5000))
    b = "".join(str(rng.randint(0, 9)) for _ in range(5000))
    assert int(add_str(a, b)) == int(a) + int(b)


def test_torch_rnn_batch_matches_python_reference():
    pairs = [
        ("0", "0"),
        ("9", "1"),
        ("12345", "67890"),
        ("999999999", "1"),
        ("000123", "000007"),
    ]
    a_values = [p[0] for p in pairs]
    b_values = [p[1] for p in pairs]

    model = MinimalAdderRNN()
    a_t = _to_lsd_tensor(a_values)
    b_t = _to_lsd_tensor(b_values)
    digits, carry = model(a_t, b_t)
    got = _from_lsd_tensor(digits, carry)
    expected = [add_str(a, b) for a, b in pairs]
    assert got == expected


def test_count_params_reporting():
    counts = count_params(MinimalAdderCell())
    assert counts["trainable_params"] == 0
    assert counts["stored_scalar_constants"] == 0
    assert counts["full_scalar_constants_convention"] == 6
    assert counts["non_obvious_constants"] == 2


def test_count_neurons_reporting():
    neurons = count_neurons()
    assert neurons["input_units"] == 3
    assert neurons["relu_units"] == 2
    assert neurons["state_units"] == 1
    assert neurons["output_units"] == 2


def test_cell_has_zero_stored_state():
    cell = MinimalAdderCell()
    assert sum(p.numel() for p in cell.parameters()) == 0
    assert sum(b.numel() for b in cell.buffers()) == 0


def test_fixed_10_digit_numbers_python_and_torch():
    rng = random.Random(777)
    n = 5000
    a_values = []
    b_values = []

    for _ in range(n):
        a = str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))
        b = str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))
        a_values.append(a)
        b_values.append(b)

    for a, b in zip(a_values, b_values):
        assert int(add_str(a, b)) == int(a) + int(b)

    model = MinimalAdderRNN()
    a_t = _to_lsd_tensor(a_values)
    b_t = _to_lsd_tensor(b_values)
    digits, carry = model(a_t, b_t)
    got = _from_lsd_tensor(digits, carry)
    expected = [str(int(a) + int(b)) for a, b in zip(a_values, b_values)]
    assert got == expected
