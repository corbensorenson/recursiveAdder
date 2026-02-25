# Minimal ReLU Recurrent Networks for Exact Arbitrary-Length Decimal Addition (v2)

## Abstract

We give a constructive recurrent neural computation for exact addition of two arbitrary-length nonnegative base-10 integers. Each recurrent step processes one digit pair and a one-bit carry state. Carry is computed exactly on integer inputs using two ReLU activations; no training, lookup tables, rounding, modulo, floor, or integer division is used inside the cell. We prove exactness for all input lengths by induction and report reproducible empirical verification: exhaustive single-step checks, exhaustive 3-digit pairs (1,000,000 cases), seeded random 10-digit tests (100,000 cases), and long-sequence stress (5,000 digits). Under a clearly defined admissible class (affine maps + ReLU + one recurrent state), one ReLU is insufficient for the carry plateau, while two ReLUs suffice.

## 1. Problem Statement

Given decimal strings \(A\) and \(B\) representing nonnegative integers of arbitrary length, compute \(A+B\) exactly.

### 1.1 Admissible Computation Model

The implementation is considered valid if it satisfies all of the following:

1. A fixed recurrent cell is applied from least significant digit (LSD) to most significant digit (MSD).
2. Inside the cell, only affine operations and ReLU are used.
3. A length-dependent loop outside the cell is allowed to reuse the same cell across digit positions.

Disallowed operations inside the cell:

1. Digit-dependent case logic (for example, `if a==7 and b==3`).
2. Lookup tables indexed by \((a,b,c)\) or any equivalent table encoding.
3. Rounding, floor, modulo, integer division, or float-to-int casting.

This definition rules out "calculator table" behavior while keeping a legitimate neural (ReLU-network) recurrent mechanism.

## 2. Recurrent Cell

At step \(i\):

- \(a_i,b_i \in \{0,\dots,9\}\)
- \(c_i \in \{0,1\}\)
- \(s_i = a_i + b_i + c_i \in \{0,\dots,19\}\)

Cell equations:

\[
u_i = \operatorname{ReLU}(s_i - 9), \quad
v_i = \operatorname{ReLU}(s_i - 10)
\]
\[
c_{i+1} = u_i - v_i, \quad
d_i = s_i - 10\,c_{i+1}.
\]

The emitted digit at position \(i\) is \(d_i\), and \(c_{i+1}\) is the next carry.

## 3. Correctness

### Lemma 1 (Two-ReLU carry indicator)

For integer \(s\),
\[
\operatorname{ReLU}(s-9)-\operatorname{ReLU}(s-10)=
\begin{cases}
0,& s\le 9,\\
1,& s\ge 10.
\end{cases}
\]

Proof. If \(s\le 9\), both ReLU inputs are nonpositive, so both outputs are 0. If \(s\ge 10\), outputs are \(s-9\) and \(s-10\), so the difference is 1. QED.

### Lemma 2 (Per-step decimal decomposition)

For \(s_i \in \{0,\dots,19\}\),
\[
c_{i+1} = \left\lfloor \frac{s_i}{10} \right\rfloor, \quad
d_i = s_i \bmod 10.
\]

Proof. By Lemma 1, \(c_{i+1}=1[s_i\ge 10]=\lfloor s_i/10 \rfloor\) on \(\{0,\dots,19\}\). Then \(d_i=s_i-10c_{i+1}=s_i \bmod 10\). QED.

### Theorem 1 (Exact arbitrary-length addition)

Let
\[
D_n=\sum_{k=0}^{n-1} d_k 10^k.
\]
For all \(n\ge 0\):
\[
(A \bmod 10^n) + (B \bmod 10^n) = D_n + 10^n c_n.
\]
Therefore, after processing all digits and appending final carry if \(c_n=1\), the output equals \(A+B\).

Proof. By induction on \(n\). Base case \(n=0\) is immediate. For the step \(n\to n+1\), write:
\[
A \bmod 10^{n+1} = (A \bmod 10^n) + a_n 10^n,\quad
B \bmod 10^{n+1} = (B \bmod 10^n) + b_n 10^n.
\]
Apply Lemma 2 to \(a_n+b_n+c_n=d_n+10c_{n+1}\), substitute the induction hypothesis, and regroup. QED.

## 4. Minimality Under the Admissible Class

### 4.1 State lower bound

Any streaming LSD->MSD adder requires at least one bit of recurrent state to propagate overflow information. The carry bit is both necessary and sufficient.

### 4.2 One-ReLU insufficiency for exact carry plateau

Consider the scalar one-hidden-unit ReLU family:
\[
g(s)=\alpha\,\operatorname{ReLU}(\beta s+\gamma)+\delta.
\]
This family is continuous and piecewise-linear with at most one kink.

Required carry behavior in our admissible class (no discretization operators) is plateau behavior on intervals:

- \(g(s)=0\) for all \(s\in[0,9]\)
- \(g(s)=1\) for all \(s\in[10,19]\)

A continuous one-kink function cannot be constant with value 0 on one interval and constant with value 1 on a disjoint interval without a discontinuous jump. Therefore one ReLU is insufficient for this carry map in the admissible class. Two ReLUs are sufficient by Lemma 1.

Remark on domain: the algorithm is used on integer \(s\), but excluding rounding/quantization prevents exploiting discrete-only discontinuous tricks.

## 5. Parameter/State Accounting

From `count_params()` and `count_neurons()` in this repository:

- `trainable_params = 0`
- `serialized_module_scalars = 0` in effect, reported as `stored_scalar_constants = 0`
  - meaning: zero parameters and zero buffers in `state_dict`
  - this does **not** mean the mathematical computation has no constants
- `full_scalar_constants_convention = 6`
  - three unit coefficients for forming \(s\), thresholds \(9,10\), and scale \(10\)
- `non_obvious_constants = 2` (thresholds \(9,10\))
- neuron structure: `input_units=3`, `relu_units=2`, `state_units=1`, `output_units=2`

This separates serialization accounting from mathematical-constant accounting.

## 6. Empirical Verification

All numbers below were produced from this repository on CPU:

1. `pytest -q`: `10 passed`.
2. Exhaustive single-step \((a,b,c)\in\{0,\dots,9\}\times\{0,\dots,9\}\times\{0,1\}\): `200/200`.
3. Exhaustive 3-digit whole-number pairs (leading zeros included):
   - Pure Python: `1,000,000 / 1,000,000`.
   - Torch recurrent model: `1,000,000 / 1,000,000`.
4. Seeded random 10-digit pairs (`seed=9090`, `N=100000`):
   - Pure Python: `100,000 / 100,000`.
   - Torch recurrent model: `100,000 / 100,000`.
5. Long stress (`digits=5000`, seeded): pass against Python big-int oracle.

These experiments support implementation fidelity; formal arbitrary-length exactness is given by Theorem 1.

## 7. Reproducibility

### 7.1 Repository Layout

- `minimal_rnn_adder.py`
- `torch_minimal_rnn_adder.py`
- `tests/test_adder.py`
- `proof.md`
- `scripts/verify_exhaustive.py`
- `scripts/verify_random.py`
- `scripts/verify_long.py`

### 7.2 Environment

Observed run environment:

- Python `3.9.7`
- PyTorch `2.7.1`
- pytest `8.3.5`

### 7.3 Commands

```bash
pytest -q
python scripts/verify_exhaustive.py --n 3
python scripts/verify_random.py --digits 10 --N 100000 --seed 9090
python scripts/verify_long.py --digits 5000 --seed 123
```

Each script is deterministic under the provided seed arguments.

## 8. Numerical Note

The proof is symbolic and independent of floating-point idiosyncrasies. Empirically, `float32` is sufficient here because all intermediate values stay within small exactly representable integers in the tested regime.

## 9. Conclusion

Within the admissible class (affine + ReLU cell, one recurrent state, no lookup/discretization shortcuts), a two-ReLU carry module with one carry state achieves exact arbitrary-length decimal addition with:

- zero trainable parameters,
- zero serialized module scalars,
- formal correctness proof,
- reproducible empirical validation.

This is a minimal neural recurrent adder in a precise, non-calculator sense.
