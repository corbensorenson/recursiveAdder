# Minimal ReLU Recurrent Networks for Exact Arbitrary-Length Decimal Addition (Public Release v1)

## Abstract

We present a recurrent neural construction that adds two arbitrary-length nonnegative base-10 integers exactly, digit by digit, with no training. The recurrent cell uses two ReLU activations to compute the carry indicator exactly on integer inputs in the range required by decimal digit addition. The same cell is reused across digit positions from least significant digit (LSD) to most significant digit (MSD), with one recurrent carry state. We prove correctness for all input lengths by induction and report empirical verification with exhaustive single-step checks, exhaustive 3-digit pair checks (1,000,000 pairs), seeded random 10-digit checks (100,000 pairs), and a 5,000-digit stress test. Under a clearly defined admissible class (affine operations + ReLU + one recurrent state, without lookup/quantization shortcuts), two ReLUs are sufficient for exact carry behavior and one ReLU hidden unit is insufficient.

## 1. Problem Statement

Given decimal strings `A` and `B` representing nonnegative integers of arbitrary length, compute `A + B` exactly.

### 1.1 Admissible Computation Model

Allowed:

1. A fixed recurrent cell, applied sequentially from LSD to MSD.
2. Inside the cell: affine operations and ReLU only.
3. Outside the cell: a length-dependent loop that reuses the same cell.

Disallowed inside the cell:

1. Lookup tables indexed by digit combinations.
2. Per-digit case branching on `(a_i, b_i, c_i)` values.
3. Rounding, floor, modulo, integer division, quantization, or float-to-int casting.

This excludes "calculator table" behavior while preserving a legitimate neural recurrent computation.

## 2. Model

At step `i`, inputs are:

- `a_i, b_i in {0, ..., 9}`
- carry-in `c_i in {0, 1}`

Define:

`s_i = a_i + b_i + c_i`, so `s_i in {0, ..., 19}`.

Cell equations:

1. `u_i = ReLU(s_i - 9)`
2. `v_i = ReLU(s_i - 10)`
3. `c_{i+1} = u_i - v_i`
4. `d_i = s_i - 10 * c_{i+1}`

where `d_i` is the emitted digit at position `i`.

The full adder applies this cell for `i = 0, ..., n-1`, where `n = max(|A|, |B|)`, treating missing digits as zero. A final carry digit is appended iff `c_n = 1`.

## 3. Correctness Proof

### Lemma 1 (Carry indicator from two ReLUs)

For integer `s`:

`ReLU(s - 9) - ReLU(s - 10) = 0` if `s <= 9`, and `= 1` if `s >= 10`.

Proof. If `s <= 9`, both ReLU inputs are nonpositive, so both outputs are `0`. If `s >= 10`, outputs are `s - 9` and `s - 10`, whose difference is `1`. QED.

### Lemma 2 (Per-step decimal addition)

For `s_i in {0, ..., 19}`, the cell outputs:

`c_{i+1} = floor(s_i / 10)` and `d_i = s_i mod 10`.

Proof. By Lemma 1, `c_{i+1} = 1[s_i >= 10]`, which equals `floor(s_i / 10)` over `{0, ..., 19}`. Then `d_i = s_i - 10*c_{i+1} = s_i mod 10`. QED.

### Theorem 1 (Arbitrary-length exactness)

Let emitted digits be LSD-first: `d_0, d_1, ...`, and define:

`D_n = sum_{k=0}^{n-1} d_k * 10^k`.

For all `n >= 0`:

`(A mod 10^n) + (B mod 10^n) = D_n + 10^n * c_n`.

After processing all digits and appending a final carry iff `c_n = 1`, the output equals `A + B`.

Proof (induction on `n`). Base case `n = 0`: both sides are `0`. Inductive step `n -> n+1`: expand `A mod 10^(n+1)` and `B mod 10^(n+1)` into lower `n` digits plus digit `n`, apply Lemma 2 to `a_n + b_n + c_n = d_n + 10*c_{n+1}`, substitute the induction hypothesis, and regroup. QED.

## 4. Minimality Discussion (Without Calculator Shortcuts)

We analyze carry submodules in the admissible scalar class: affine maps + ReLU, with no rounding/quantization/modulo/floor and no lookup tables.

### 4.1 State lower bound

Streaming LSD-to-MSD addition requires at least one bit of state because overflow at position `i` affects position `i+1`. A one-bit carry state is sufficient and necessary.

### 4.2 One-ReLU lower bound for exact carry plateau

Required carry behavior is a binary plateau on intervals:

- `carry(s) = 0` for all real `s in [0, 9]`
- `carry(s) = 1` for all real `s in [10, 19]`

Consider any one-hidden-unit scalar ReLU form:

`g(s) = alpha * ReLU(beta*s + gamma) + delta`.

This class is continuous piecewise-linear with at most one kink. A function in this class cannot be constant `0` on `[0, 9]` and constant `1` on `[10, 19]` without a discontinuous jump. Discontinuous jumps are excluded by the admissible operation set (no quantization/rounding). Therefore one ReLU hidden unit is insufficient; two ReLUs are sufficient via Lemma 1.

Remark. The algorithm is evaluated on integer `s`, but forbidding discretization operations prevents discrete-only snapping tricks.

## 5. Implemented System and Accounting

Repository layout (relative):

- `minimal_rnn_adder.py`
- `torch_minimal_rnn_adder.py`
- `tests/test_adder.py`
- `proof.md`
- `scripts/verify_exhaustive.py`
- `scripts/verify_random.py`
- `scripts/verify_long.py`

Parameter/state conventions:

1. Trainable parameters: `0`.
2. Serialized module parameters/buffers (`state_dict` scalars): `0`.
3. Full constant-scalar convention: `6` (`[1,1,1]` for forming `s`, thresholds `9` and `10`, and scale `10`).
4. Non-obvious constants: `2` (thresholds only).

Network structure per step:

- Inputs: 3 scalars (`a_i, b_i, c_i`)
- ReLU units: 2
- Recurrent state: 1 carry scalar (binary on valid inputs)
- Outputs: 2 scalars (`d_i, c_{i+1}`)

## 6. Empirical Results

All results below were produced on CPU in this repository:

1. Test suite: `pytest -q` -> `10 passed`.
2. Exhaustive 1-step verification (`10 * 10 * 2 = 200` cases): all correct.
3. Exhaustive 3-digit whole-number pairs (leading zeros included):
   - Pure Python: `1,000,000 / 1,000,000` correct.
   - Torch recurrent model: `1,000,000 / 1,000,000` correct.
4. Seeded random 10-digit pairs (`seed=9090`, `N=100000`):
   - Pure Python: `100,000 / 100,000` correct.
   - Torch recurrent model: `100,000 / 100,000` correct.
5. Long-sequence stress (`digits=5000`, seeded) against Python big-int oracle: pass.

These experiments are consistency checks; full arbitrary-length correctness follows from Theorem 1.

## 7. Reproducibility Protocol

Environment:

- Python 3.9+ (observed: 3.9.7)
- PyTorch (observed: 2.7.1)
- pytest (observed: 8.3.5)

Commands:

```bash
pytest -q
python -c "from torch_minimal_rnn_adder import count_params, count_neurons; print(count_params()); print(count_neurons())"
python scripts/verify_exhaustive.py --n 3
python scripts/verify_random.py --digits 10 --N 100000 --seed 9090
python scripts/verify_long.py --digits 5000 --seed 123
```

The verification scripts are deterministic under the provided seeds.

## 8. Numerical Exactness Note

The proof is symbolic, independent of floating-point implementation details. In this construction, per-step values remain in small integer ranges (`s_i in {0, ..., 19}` and affine transforms thereof), which are exactly representable in `float32`; ReLU and affine updates preserve exactness in this regime.

## 9. Conclusion

Under a ReLU-only admissible model (affine + ReLU recurrent cell, one recurrent carry state, no lookup/discretization shortcuts), a two-ReLU cell is sufficient for exact arbitrary-length decimal addition and a one-ReLU carry module is insufficient. The implementation has zero trainable parameters, zero serialized module scalars, a short formal correctness proof, and reproducible exhaustive/seeded validation.
