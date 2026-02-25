"""Pure Python minimal ReLU-RNN adder for base-10 nonnegative integers."""

from __future__ import annotations


def _validate_digit_string(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string of decimal digits")
    if value == "":
        raise ValueError(f"{name} must be a non-empty string of decimal digits")
    if not value.isdigit():
        raise ValueError(f"{name} must contain only decimal digits")
    return value


def relu_step(a_digit: int, b_digit: int, carry_in: int) -> tuple[int, int]:
    """One exact addition step using the minimal ReLU carry indicator."""
    if not (0 <= a_digit <= 9):
        raise ValueError("a_digit must be in [0, 9]")
    if not (0 <= b_digit <= 9):
        raise ValueError("b_digit must be in [0, 9]")
    if carry_in not in (0, 1):
        raise ValueError("carry_in must be 0 or 1")

    s = a_digit + b_digit + carry_in
    u = max(0, s - 9)
    v = max(0, s - 10)
    carry_out = u - v
    digit_out = s - 10 * carry_out
    return digit_out, carry_out


def add_str(a: str, b: str) -> str:
    """Add two nonnegative base-10 integers represented as digit strings."""
    a = _validate_digit_string(a, "a")
    b = _validate_digit_string(b, "b")

    a_digits = [ord(ch) - 48 for ch in reversed(a)]
    b_digits = [ord(ch) - 48 for ch in reversed(b)]
    len_a = len(a_digits)
    len_b = len(b_digits)
    max_len = len_a if len_a >= len_b else len_b

    out_lsd_first: list[str] = []
    carry = 0
    for i in range(max_len):
        da = a_digits[i] if i < len_a else 0
        db = b_digits[i] if i < len_b else 0
        digit, carry = relu_step(da, db, carry)
        out_lsd_first.append(chr(digit + 48))

    if carry == 1:
        out_lsd_first.append("1")

    result = "".join(reversed(out_lsd_first)).lstrip("0")
    return result or "0"


def add_int(a: int, b: int) -> int:
    """Add two nonnegative Python integers via the string-based adder."""
    if isinstance(a, bool) or not isinstance(a, int):
        raise TypeError("a must be an int")
    if isinstance(b, bool) or not isinstance(b, int):
        raise TypeError("b must be an int")
    if a < 0 or b < 0:
        raise ValueError("a and b must be nonnegative")
    return int(add_str(str(a), str(b)))


__all__ = ["add_str", "add_int", "relu_step"]
