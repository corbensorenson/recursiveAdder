# Minimal ReLU-RNN Adder (Exact, Arbitrary Length)

This project implements exact base-10 addition of arbitrarily long nonnegative integers using a minimal recurrent neural cell with ReLU activations.

## Files

- `minimal_rnn_adder.py`: pure Python reference implementation (`add_str`, `add_int`) using the same equations as the neural cell.
- `torch_minimal_rnn_adder.py`: PyTorch `MinimalAdderCell` and `MinimalAdderRNN`.
- `proof.md`: formal correctness argument.
- `PAPER.md`: full paper-style writeup with proofs, minimality discussion, and replication protocol.
- `scripts/verify_exhaustive.py`: exhaustive fixed-width verification (`--n 3` by default).
- `scripts/verify_random.py`: seeded random fixed-width verification.
- `scripts/verify_long.py`: seeded long-sequence stress verification.
- `tests/test_adder.py`: exhaustive and stress tests.

## Core Cell

For one digit pair and carry-in:

- `s = a + b + c`
- `u = ReLU(s - 9)`
- `v = ReLU(s - 10)`
- `carry = u - v`
- `digit = s - 10*carry`

On integer `s in {0,...,19}`, `carry` is exactly `0` or `1`:

- `0` when `s <= 9`
- `1` when `s >= 10`

So `digit = s mod 10`, and recurrence over positions (LSD to MSD) gives exact full addition.

## Run Tests

```bash
pytest -q
```

Replication scripts:

```bash
python scripts/verify_exhaustive.py --n 3
python scripts/verify_random.py --digits 10 --N 100000 --seed 9090
python scripts/verify_long.py --digits 5000 --seed 123
```

## Parameter Counting Conventions

`count_params()` reports three conventions:

1. `trainable_params`:
   - number of learnable parameters (`requires_grad=True`).
   - in this implementation: `0`.
2. `stored_scalar_constants`:
   - serialized scalar tensors in module state (`parameters + buffers`).
   - here: `0` (ultra-minimal state: constants are literals in equations, not serialized tensors).
3. `full_scalar_constants_convention`:
   - theoretical full scalar count for the equations (`[1,1,1]`, `9`, `10`, and `10` scale).
   - here: `6`.
4. `non_obvious_constants`:
   - threshold constants only.
   - here: `2`.

This avoids claiming one convention is uniquely correct while making all counts explicit.

`count_neurons()` reports the structural unit count:

- `input_units=3`, `relu_units=2`, `state_units=1`, `output_units=2`.
