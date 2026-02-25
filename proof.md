# Correctness Proof for the Minimal ReLU-RNN Adder

## Setup

At each digit position (processed LSD to MSD), inputs are:

- `a_i, b_i ∈ {0,1,...,9}`
- carry-in `c_i ∈ {0,1}`

Define:

- `s_i = a_i + b_i + c_i`, so `s_i ∈ {0,1,...,19}`.

The cell computes:

- `u_i = ReLU(s_i - 9)`
- `v_i = ReLU(s_i - 10)`
- `c_{i+1} = u_i - v_i`
- `d_i = s_i - 10*c_{i+1}`

where `d_i` is the output digit at position `i`.

## Lemma (Carry Indicator from Two ReLUs)

For every integer `s`,

`ReLU(s-9) - ReLU(s-10) = 1` iff `s ≥ 10`, and `0` iff `s ≤ 9`.

Proof:

- If `s ≤ 9`, then `s-9 ≤ 0` and `s-10 ≤ -1`, so both ReLUs are `0`; difference is `0`.
- If `s ≥ 10`, then `ReLU(s-9)=s-9` and `ReLU(s-10)=s-10`; difference is `1`.

So for integer `s`, the expression is exactly the indicator `1[s ≥ 10]`. ∎

## Per-Step Correctness

For `s_i ∈ {0,...,19}`, `floor(s_i/10)` is `0` for `s_i ≤ 9` and `1` for `s_i ≥ 10`.
By the lemma, `c_{i+1} = floor(s_i/10)`.

Then:

`d_i = s_i - 10*c_{i+1} = s_i - 10*floor(s_i/10) = s_i mod 10`.

Hence each step outputs exactly the grade-school digit and next carry.

## Induction Over Digit Positions

Let:

- `A_i = A mod 10^i`
- `B_i = B mod 10^i`
- `D_i = sum_{k=0}^{i-1} d_k 10^k` (the integer represented by first `i` output digits)

Invariant after processing `i` digits:

`A_i + B_i = D_i + 10^i c_i`.

Base case (`i=0`):

- `A_0 = B_0 = D_0 = 0`, and initial carry `c_0 = 0`.
- So `0 + 0 = 0 + 10^0 * 0`.

Inductive step:

Assume invariant at `i`. At position `i`, write `a_i, b_i` as the `i`-th digits of `A, B`.
Then:

`A_{i+1} = A_i + a_i 10^i`, `B_{i+1} = B_i + b_i 10^i`.

By step correctness, with `s_i = a_i + b_i + c_i`:

`d_i = s_i mod 10`, `c_{i+1} = floor(s_i/10)`, so
`a_i + b_i + c_i = d_i + 10 c_{i+1}`.

Multiply by `10^i`:

`(a_i + b_i + c_i)10^i = d_i 10^i + 10^{i+1} c_{i+1}`.

Using inductive hypothesis `A_i + B_i = D_i + 10^i c_i`, add terms:

`A_{i+1} + B_{i+1}`
`= (A_i + B_i) + (a_i + b_i)10^i`
`= D_i + 10^i c_i + (a_i + b_i)10^i`
`= D_i + d_i 10^i + 10^{i+1} c_{i+1}`
`= D_{i+1} + 10^{i+1} c_{i+1}`.

So the invariant holds for `i+1`.

By induction, it holds for all processed digits. After all digits are processed, appending final carry `c_n` when nonzero yields exactly `A+B`.

Therefore the recurrent application of the cell computes exact addition for arbitrary-length nonnegative base-10 integers. ∎
