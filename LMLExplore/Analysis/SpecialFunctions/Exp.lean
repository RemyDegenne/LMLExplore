/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Mathlib.Analysis.Convex.Jensen
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic
public import Mathlib.Analysis.PSeries
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.Exponential
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import TauCeti.Analysis.SpecialFunctions.Exp.QuadraticBound

/-!
# Sums of exponentials and quadratic bounds on the exponential

The geometric sum `∑_{s ≥ 1} exp (-c s) = 1 / (exp c - 1)` is at most `1 / c` for `c > 0`. This is
the form in which the sums over the sample sizes of sub-Gaussian tail bounds `exp (-s ε² / (2 σ²))`
are bounded, for example in the proof of [LS, Theorem 8.1]. Weighting the terms by `1 / s` gives
the logarithmic series `∑_{s ≥ 1} exp (-c s) / s = -log (1 - exp (-c))`, at most
`log (1 + 1 / c)`; it bounds the sums over the sample sizes of terms of order
`exp (-s ε² / (2 σ²)) / (s ε² / σ²)` in the analysis of Thompson sampling [LS, Exercise 36.6].

Along a geometric grid of sample sizes `2 ^ j`, the sum `∑_j 2 ^ j exp (-2 ^ j c)` is at most
`3 / (2 c)` for `c > 0`. This bounds the sums produced by the peeling device, which splits the
sample sizes into the blocks `[2 ^ j, 2 ^ (j + 1))`, as in the proof of [LS, Lemma 9.3].

The sample sizes `s` at which a deviation bound gives nothing, because `(s + 1) D ≤ L` for a
divergence `D > 0` and a confidence level `L ≥ 0`, number at most `L / D`. Together with the
geometric sum above, this bounds the sums over the sample sizes in the proof of [LS, Lemma 10.8].

The tail `∑_{s ≥ m} exp (-s d)` of the geometric series is `exp (-m d) / (1 - exp (-d))`, and a
sequence `exp (-f n)` is summable as soon as `f n` grows faster than `log n`, for then
`exp (-f n) ≤ 1 / n²` eventually. With `f n = c m n` for a number `m n` of samples, this sums
tail bounds `exp (-c m n)` over a sequence of experiments whose sample sizes grow faster than
logarithmically.

Tau Ceti's second-order bound `exp x ≤ 1 + x + x ^ 2 / 2` for `x ≤ 0`
(`Real.exp_le_one_add_add_sq_div_two_of_nonpos`) controls the growth of the potential of
exponential weights fed with nonnegative losses. Conversely, discounting the argument of the
exponential turns `1 + x` into an upper bound near `0`: `exp (x / (1 + l)) ≤ 1 + x` for
`0 ≤ x ≤ 2 l` [LS, Lemma 12.5], which controls the exponential moments of the
implicit-exploration estimates of Exp3-IX.

Above its affine part, the exponential grows like its second-order term up to a factor that
increases with the argument: `x ↦ (exp x - 1 - x) / x ^ 2` is monotone on `[0, ∞)`, as the series
`∑_j x ^ j / (j + 2)!` with nonnegative coefficients. Hence, for `b > 0`, `l ≥ 0` and `x ≤ b`,
`exp (l x) ≤ 1 + l x + ψ x ^ 2` with `ψ = (exp (l b) - 1 - l b) / b ^ 2`
[BLM13, proof of Theorem 2.9], the one-step bound behind the inequalities of Bennett, Bernstein
and Freedman. At Chernoff's choice of `t`, the exponent `t ε - v ψ_b(t)` with
`ψ_b(t) = (exp (t b) - 1 - t b) / b ^ 2` equals Bennett's exponent `(v / b ^ 2) h (b ε / v)`, where
`h u = (1 + u) log (1 + u) - u`. Tau Ceti's `Real.exp_le_one_add_add_sq_div_of_le`, which gives
`exp x - 1 - x ≤ x ^ 2 / (2 (1 - x / 3))` for `0 ≤ x < 3`, turns these into Bernstein's form,
which inverts in closed form at Chernoff's choice of parameter. Each term `y ^ n / n!` of the
series also bounds the decay of the exponential: `exp (-y) ≤ n! / y ^ n` for `y > 0`. On the
whole line, the tail `exp x - 1 - x` grows when its argument is stretched by a factor `k ≥ 1`, and
the exponential lies above its Taylor polynomial `1 + x + x ^ 2 / 2 + x ^ 3 / 6` of degree `3`,
while on `[-1, 1]` it differs from its Taylor polynomial of degree `2` by at most `|x| ^ 3`; these
compare the moment generating functions of two-point laws with sub-ψ bounds. So the quotient
`(exp x - 1 - x) / x ^ 2`, extended by `1 / 2` at `0` (`Real.expSubOneSubDivSq`), is continuous;
it writes the normalized compensated exponentials of the sub-Gaussian and two-sided sub-ψ nulls in
a form continuous at the parameter `0`.

By the convexity of the exponential, a sum of exponentials is at least its number of terms times
the exponential of the mean of the exponents. This spreads a bound on a sum of divergences
`∑ i D i` across the terms of a sum of Bretagnolle–Huber bounds `∑ i exp (-D i)`.

Mathlib bounds a finite product `∏ i ∈ s, (1 + f i)` of factors with `f ≥ 0` by
`exp (∑ i ∈ s, f i)`; for summable `f` this gives the uniform bound `exp (∑' i, f i)`, which
bounds the running products `∏ k < n, (1 + a k)` of the Robbins–Siegmund theorem.
Conversely, a product `∏ i ∈ s, (1 - x i)` of factors with `x i ≤ 1` is at most
`exp (-∑ i ∈ s, x i)`, and it is nonnegative. With `x i = η i (1 - γ)`, these bound the
contraction factors of TD learning with learning rates `η i ∈ [0, 1]`.

Mathlib's bound `(1 + 1 / n) ^ n ≤ e` also bounds the smaller powers `(1 + 1 / n) ^ m`, `m ≤ n`.
These are the factors that a recursion over `n` steps with the factor `1 + 1 / n` accumulates.

In `ℝ≥0∞`, the exponential of a finite sum is the product of the exponentials of its terms. This is
the form in which products of exponential bets and of likelihood ratios are written.

## Main definitions

* `Real.expSubOneSubDivSq`: the quotient `(exp x - 1 - x) / x ^ 2`, extended by `1 / 2` at `0`.

## Main statements

* `Real.sum_range_exp_neg_mul_le`: `∑_{s < m} exp (-c (s + 1)) ≤ 1 / c` for `c > 0`.
* `Real.sum_range_exp_neg_mul_le_one_add`: `∑_{s < m} exp (-c s) ≤ 1 + 1 / c` for `c > 0`.
* `Real.sum_range_exp_neg_mul_div_le`: `∑_{s < m} exp (-c (s + 1)) / (s + 1) ≤ log (1 + 1 / c)`
  for `c > 0`.
* `Real.sum_range_two_pow_mul_exp_neg_le`: `∑_{j < m} 2 ^ j exp (-2 ^ j c) ≤ 3 / (2 c)` for
  `c > 0`.
* `Real.sum_range_ite_add_one_mul_le_le`: `#{s < k | (s + 1) D ≤ L} ≤ L / D` for `D > 0` and
  `L ≥ 0`.
* `Real.sum_range_ite_mul_le_exp_neg_mul_le`: `∑_{s < n} (1 if s D ≤ L, else exp (-c s))` is at
  most `1 + L / D + 1 / c` for `D, c > 0` and `L ≥ 0`.
* `Real.hasSum_exp_neg_add_mul`: `∑_{k ≥ 0} exp (-(k + m) d) = exp (-m d) / (1 - exp (-d))` for
  `d > 0`.
* `Real.exp_neg_mul_div_one_sub_exp_neg_nonneg`: the terms `exp (-x d) / (1 - exp (-d))` of these
  tail sums are nonnegative for `d ≥ 0`.
* `Real.summable_exp_neg_of_tendsto_div_log`: `∑ n, exp (-f n) < ∞` if `f n / log n → ∞`.
* `Real.exp_div_one_add_le_one_add`: `exp (x / (1 + l)) ≤ 1 + x` for `0 ≤ x ≤ 2 l`.
* `Real.hasSum_pow_add_two_div_factorial`: `∑_j x ^ (j + 2) / (j + 2)! = exp x - 1 - x`.
* `Real.exp_sub_one_sub_id_div_sq_nonneg`: `0 ≤ (exp x - 1 - x) / y ^ 2`.
* `Real.monotoneOn_exp_sub_one_sub_id_div_sq`: `x ↦ (exp x - 1 - x) / x ^ 2` is monotone on
  `[0, ∞)`.
* `Real.exp_sub_one_sub_le_exp_mul_sub_one_sub`: `exp x - 1 - x ≤ exp (k x) - 1 - k x` for
  `k ≥ 1`.
* `Real.abs_exp_sub_one_sub_id_sub_sq_div_two_le`: `|exp x - 1 - x - x ^ 2 / 2| ≤ |x| ^ 3` for
  `|x| ≤ 1`.
* `Real.exp_sub_one_le_mul_exp`: `exp x - 1 ≤ x exp x`.
* `Real.one_sub_exp_neg_ne_zero`: `1 - exp (-a) ≠ 0` for `a ≠ 0`.
* `Real.sq_mul_expSubOneSubDivSq`, `Real.one_sub_mul_expSubOneSubDivSq_neg_pos`,
  `Real.continuous_expSubOneSubDivSq`: the extended quotient `F = expSubOneSubDivSq` has
  `x ^ 2 F x = exp x - 1 - x` at every `x`, makes `1 - b F (-b)`, which is `(1 - exp (-b)) / b` for
  `b ≠ 0`, positive, and is continuous.
* `Real.cubic_le_exp`: `1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x`.
* `Real.exp_mul_le_one_sub_add_mul_exp`: `exp (t x) ≤ 1 - x + x exp t` for `x ∈ [0, 1]`.
* `Real.exp_mul_le_one_add_mul_add_mul_sq`: Bennett's bound
  `exp (l x) ≤ 1 + l x + (exp (l b) - 1 - l b) / b ^ 2 * x ^ 2` for `b > 0`, `l ≥ 0`, `x ≤ b`.
* `Real.exists_pos_le_mul_sqrt_add_sub_mul_exp_sub_one_sub`: the closed-form inversion of the
  sub-gamma bound, `L ≤ t (√(2 v L) + b L / 3) - v (exp (t b) - 1 - t b) / b ^ 2` for some `t > 0`.
* `Real.exists_nonneg_mul_sub_mul_exp_sub_one_sub_eq_mul_log`: Bennett's exponent,
  `t ε - v (exp (t b) - 1 - t b) / b ^ 2 = (v / b ^ 2) h (b ε / v)` for some `t ≥ 0`, with
  `h u = (1 + u) log (1 + u) - u`.
* `Real.exp_neg_le_one_sub_add_sq`: `exp (-x) ≤ 1 - x + x ^ 2` for `x ≥ -1`.
* `Real.exp_neg_le_factorial_div_pow`: `exp (-y) ≤ n! / y ^ n` for `y > 0`.
* `Real.prod_one_add_le_exp_tsum`: `∏ i ∈ s, (1 + f i) ≤ exp (∑' i, f i)` for summable `f ≥ 0`.
* `Real.one_add_inv_pow_le_exp_of_le`: `(1 + 1 / n) ^ m ≤ e` for `m ≤ n`.
* `Real.prod_one_sub_le_exp_neg_sum`: `∏ i ∈ s, (1 - x i) ≤ exp (-∑ i ∈ s, x i)` for `x ≤ 1`
  on `s`.
* `Real.prod_one_sub_mul_nonneg`: `0 ≤ ∏ i ∈ s, (1 - η i c)` for `η i, c ∈ [0, 1]`.
* `Real.card_mul_exp_sum_div_card_le_sum_exp`: `#s exp ((∑ i ∈ s, x i) / #s) ≤ ∑ i ∈ s, exp (x i)`.
* `Real.one_add_sq_div_two_le_cosh`: `1 + v ^ 2 / 2 ≤ cosh v`.
* `Real.cosh_sub_one_le_sq`: `cosh v - 1 ≤ v ^ 2` for `v ^ 2 ≤ 2`.
* `Real.sum_inv_two_pow_mul_exp_mul_sum_sign`: the moment generating function of a sum of `n`
  independent uniform signs is `cosh ^ n`.
* `Real.tendsto_mul_sub_sq_div_two_atTop`: the exponent `t x - t ^ 2 / 2` of a sub-Gaussian
  exponential tends to `-∞` as `t → ∞`.
* `ENNReal.ofReal_exp_sum`: `ofReal (exp (∑ i ∈ s, f i)) = ∏ i ∈ s, ofReal (exp (f i))`.

## References

* [LS] T. Lattimore and Cs. Szepesvári, *Bandit Algorithms*, Cambridge University Press, 2020.
* [BLM13] S. Boucheron, G. Lugosi and P. Massart, *Concentration Inequalities*, Oxford University
  Press, 2013.
* `Real.one_add_sq_div_two_le_cosh`, `Real.sum_inv_two_pow_mul_exp_mul_sum_sign` and
  `Real.tendsto_mul_sub_sq_div_two_atTop` are adapted from the Lean proof in
  `EValuesResearch/Results/SubGaussianCompleteClass.lean` and
  `EValuesResearch/Results/SubGaussianCompleteClassAux.lean` (commit `dd4072f`) of the paper
  project `RemyDegenne/evalues_research`.
-/

public section

open Finset Filter

namespace Real

/-- For `c > 0`, `∑_{s < m} exp (-c (s + 1)) ≤ 1 / c`, uniformly in `m`. -/
theorem sum_range_exp_neg_mul_le {c : ℝ} (hc : 0 < c) (m : ℕ) :
    ∑ s ∈ range m, exp (-(c * (s + 1))) ≤ c⁻¹ := by
  -- each term is at most `v s - v (s + 1)` for `v s = exp (-c s) / c`, since `1 + c ≤ exp c`
  set v : ℕ → ℝ := fun s ↦ exp (-(c * s)) / c with hv
  have h_le (s : ℕ) : exp (-(c * (s + 1))) ≤ v s - v (s + 1) := by
    have h := add_one_le_exp c
    simp only [hv, Nat.cast_add_one]
    rw [← sub_div, le_div_iff₀ hc, show -(c * (s + 1)) = -(c * s) + -c by ring, exp_add]
    have h1 : exp (-c) * (c + 1) ≤ 1 := by
      calc exp (-c) * (c + 1)
      _ ≤ exp (-c) * exp c := by gcongr
      _ = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
    nlinarith [mul_le_mul_of_nonneg_left h1 (exp_pos (-(c * s))).le]
  calc ∑ s ∈ range m, exp (-(c * (s + 1)))
  _ ≤ ∑ s ∈ range m, (v s - v (s + 1)) := sum_le_sum fun s _ ↦ h_le s
  _ = v 0 - v m := sum_range_sub' v m
  _ ≤ c⁻¹ := by
    have : 0 ≤ v m := by positivity
    simp only [hv, CharP.cast_eq_zero, mul_zero, neg_zero, exp_zero, one_div] at this ⊢
    linarith

/-- For `c > 0`, `∑_{s < m} exp (-c s) ≤ 1 + 1 / c`, uniformly in `m`. -/
theorem sum_range_exp_neg_mul_le_one_add {c : ℝ} (hc : 0 < c) (m : ℕ) :
    ∑ s ∈ range m, exp (-(c * s)) ≤ 1 + c⁻¹ := by
  -- the term of `s = 0` is `1`, and the others are bounded by `sum_range_exp_neg_mul_le`
  calc ∑ s ∈ range m, exp (-(c * s))
  _ ≤ ∑ s ∈ range (m + 1), exp (-(c * s)) :=
    sum_le_sum_of_subset_of_nonneg (range_subset_range.2 m.le_succ) fun _ _ _ ↦ (exp_pos _).le
  _ = ∑ s ∈ range m, exp (-(c * (s + 1))) + 1 := by
    rw [sum_range_succ']
    simp
  _ ≤ 1 + c⁻¹ := by linarith [sum_range_exp_neg_mul_le hc m]

/-- For `c > 0`, `∑_{s < m} exp (-c (s + 1)) / (s + 1) ≤ log (1 + 1 / c)`, uniformly in `m`: the
series is the logarithmic series `-log (1 - exp (-c))`, and `1 - exp (-c) ≥ c / (1 + c)`. -/
theorem sum_range_exp_neg_mul_div_le {c : ℝ} (hc : 0 < c) (m : ℕ) :
    ∑ s ∈ range m, exp (-(c * (s + 1))) / (s + 1) ≤ log (1 + 1 / c) := by
  have hr1 : exp (-c) < 1 := exp_lt_one_iff.2 (by linarith)
  have h := hasSum_pow_div_log_of_abs_lt_one (abs_lt.2 ⟨by linarith [exp_pos (-c)], hr1⟩)
  have hterm (s : ℕ) : exp (-(c * (s + 1))) = exp (-c) ^ (s + 1) := by
    rw [← exp_natCast_mul]
    push_cast
    ring_nf
  simp_rw [hterm]
  refine (sum_le_hasSum _ (fun _ _ ↦ by positivity) h).trans ?_
  rw [← log_inv]
  refine log_le_log (inv_pos.2 (by linarith)) ?_
  rw [inv_le_iff_one_le_mul₀ (by linarith)]
  -- `exp (-c) (1 + c) ≤ 1` since `1 + c ≤ exp c`
  have h1 : exp (-c) * (1 + c) ≤ 1 := by
    rw [exp_neg, inv_mul_le_iff₀ (exp_pos c), mul_one, add_comm]
    exact add_one_le_exp c
  field_simp
  nlinarith

/-- For `c > 0`, `∑_{j < m} 2 ^ j exp (-2 ^ j c) ≤ 3 / (2 c)`, uniformly in `m`. -/
theorem sum_range_two_pow_mul_exp_neg_le {c : ℝ} (hc : 0 < c) (m : ℕ) :
    ∑ j ∈ range m, 2 ^ j * exp (-(2 ^ j * c)) ≤ 3 / (2 * c) := by
  -- each term is at most `v j - v (j + 1)` for `v j = 3 exp (-2 ^ (j + 1) c / 3) / (2 c)`,
  -- since `y ≤ sinh y` for `y = 2 ^ j c / 3 ≥ 0`
  set v : ℕ → ℝ := fun j ↦ 3 / (2 * c) * exp (-(2 ^ (j + 1) * c / 3)) with hv
  have h_le (j : ℕ) : 2 ^ j * exp (-(2 ^ j * c)) ≤ v j - v (j + 1) := by
    set y : ℝ := 2 ^ j * c / 3 with hy
    have h_sinh : y ≤ sinh y := self_le_sinh_iff.2 (by positivity)
    have h1 : exp (-(2 ^ (j + 1) * c / 3)) = exp (-(2 ^ j * c)) * exp y := by
      rw [← exp_add, hy, pow_succ]
      ring_nf
    have h2 : exp (-(2 ^ (j + 1 + 1) * c / 3)) = exp (-(2 ^ j * c)) * exp (-y) := by
      rw [← exp_add, hy, pow_succ, pow_succ]
      ring_nf
    have h3 : (2 : ℝ) ^ j = 3 * y / c := by
      rw [hy]
      field_simp
    simp only [hv, h1, h2]
    set E := exp (-(2 ^ j * c))
    have hE : 0 < E := exp_pos _
    rw [sinh_eq] at h_sinh
    have h_eq : 3 / (2 * c) * (E * exp y) - 3 / (2 * c) * (E * exp (-y)) - 3 * y / c * E
        = 3 * E * (exp y - exp (-y) - 2 * y) / (2 * c) := by
      field_simp
    have h_nonneg : 0 ≤ 3 * E * (exp y - exp (-y) - 2 * y) / (2 * c) := by
      have : 0 ≤ exp y - exp (-y) - 2 * y := by linarith
      positivity
    rw [h3]
    linarith
  calc ∑ j ∈ range m, 2 ^ j * exp (-(2 ^ j * c))
  _ ≤ ∑ j ∈ range m, (v j - v (j + 1)) := sum_le_sum fun j _ ↦ h_le j
  _ = v 0 - v m := sum_range_sub' v m
  _ ≤ 3 / (2 * c) := by
    have h0 : 0 ≤ v m := by positivity
    have h1 : v 0 ≤ 3 / (2 * c) := by
      simp only [hv]
      refine mul_le_of_le_one_right (by positivity) (exp_le_one_iff.2 ?_)
      rw [neg_nonpos]
      positivity
    linarith

/-- The number of `s < k` with `(s + 1) D ≤ L` is at most `L / D`, for `D > 0` and `L ≥ 0`. -/
theorem sum_range_ite_add_one_mul_le_le {D L : ℝ} (hD : 0 < D) (hL : 0 ≤ L) (k : ℕ) :
    ∑ s ∈ range k, (if (s + 1) * D ≤ L then (1 : ℝ) else 0) ≤ L / D := by
  rw [sum_boole]
  refine le_trans ?_ (Nat.floor_le (div_nonneg hL hD.le))
  refine Nat.cast_le.2 ((card_le_card fun s hs ↦ ?_).trans (card_range _).le)
  rw [mem_filter] at hs
  rw [Finset.mem_range, Nat.lt_iff_add_one_le]
  refine Nat.le_floor ?_
  rw [le_div_iff₀ hD]
  exact_mod_cast hs.2

/-- For `D, c > 0` and `L ≥ 0`, `∑_{s < n} (1 if s D ≤ L, else exp (-c s)) ≤ 1 + L / D + 1 / c`,
uniformly in `n`. -/
theorem sum_range_ite_mul_le_exp_neg_mul_le {D L c : ℝ} (hD : 0 < D) (hL : 0 ≤ L) (hc : 0 < c)
    (n : ℕ) :
    ∑ s ∈ range n, (if s * D ≤ L then 1 else exp (-(c * s))) ≤ 1 + L / D + c⁻¹ := by
  rcases n with _ | k
  · simp only [range_zero, sum_empty]
    positivity
  -- the term of `s = 0` is `1`, at most `L / D` other terms are `1`, and the others are bounded by
  -- the geometric series `∑_{s ≥ 1} exp (-c s) ≤ 1 / c`
  rw [sum_range_succ']
  simp only [Nat.cast_zero, zero_mul, hL, ite_true, Nat.cast_add_one]
  calc ∑ s ∈ range k, (if (s + 1) * D ≤ L then 1 else exp (-(c * (s + 1)))) + 1
  _ ≤ ∑ s ∈ range k, ((if (s + 1) * D ≤ L then (1 : ℝ) else 0) + exp (-(c * (s + 1)))) + 1 := by
    gcongr with s
    split_ifs <;> simp [exp_nonneg]
  _ ≤ L / D + c⁻¹ + 1 := by
    rw [sum_add_distrib]
    gcongr
    · exact sum_range_ite_add_one_mul_le_le hD hL k
    · exact sum_range_exp_neg_mul_le hc k
  _ = 1 + L / D + c⁻¹ := by ring

/-- The tail `∑_{s ≥ m} exp (-s d)` of a geometric series: for `d > 0`,
`∑_{k ≥ 0} exp (-(k + m) d) = exp (-m d) / (1 - exp (-d))`. -/
theorem hasSum_exp_neg_add_mul {d : ℝ} (hd : 0 < d) (m : ℕ) :
    HasSum (fun k : ℕ ↦ exp (-((k + m) * d))) (exp (-(m * d)) / (1 - exp (-d))) := by
  have h_eq (k : ℕ) : exp (-((k + m) * d)) = exp (-(m * d)) * exp (-d) ^ k := by
    rw [← exp_natCast_mul, ← exp_add]
    ring_nf
  simp_rw [h_eq, div_eq_mul_inv]
  exact (hasSum_geometric_of_lt_one (exp_pos _).le (exp_lt_one_iff.2 (neg_lt_zero.2 hd))).mul_left _

/-- The terms `exp (-x d) / (1 - exp (-d))` of the tail bounds of `hasSum_exp_neg_add_mul` are
nonnegative, for `d ≥ 0`. -/
theorem exp_neg_mul_div_one_sub_exp_neg_nonneg {d : ℝ} (hd : 0 ≤ d) (x : ℝ) :
    0 ≤ exp (-(x * d)) / (1 - exp (-d)) :=
  div_nonneg (exp_pos _).le (sub_nonneg.2 (exp_le_one_iff.2 (neg_nonpos.2 hd)))

/-- If `f n` grows faster than `log n`, that is `f n / log n → ∞`, then `exp (-f n)` is
summable. -/
theorem summable_exp_neg_of_tendsto_div_log {f : ℕ → ℝ}
    (hf : Tendsto (fun n : ℕ ↦ f n / log n) atTop atTop) : Summable fun n ↦ exp (-f n) := by
  refine Summable.of_norm_bounded_eventually_nat (g := fun n : ℕ ↦ 1 / (n : ℝ) ^ 2)
    (summable_one_div_nat_pow.2 one_lt_two) ?_
  filter_upwards [hf.eventually_ge_atTop 2, eventually_ge_atTop 2] with n hn hn2
  have hn1 : (1 : ℝ) < n := by exact_mod_cast hn2
  rw [le_div_iff₀ (log_pos hn1)] at hn
  rw [norm_of_nonneg (exp_pos _).le, one_div, ← exp_log (zero_lt_one.trans hn1), ← exp_natCast_mul,
    ← exp_neg, Nat.cast_ofNat]
  exact exp_le_exp.2 (neg_le_neg hn)

/-- For `0 ≤ x ≤ 2 l`, `exp (x / (1 + l)) ≤ 1 + x` [LS, Lemma 12.5]. -/
theorem exp_div_one_add_le_one_add {x l : ℝ} (hx : 0 ≤ x) (hxl : x ≤ 2 * l) :
    exp (x / (1 + l)) ≤ 1 + x := by
  -- `x / (1 + l) ≤ 2 x / (x + 2) ≤ log (1 + x)`
  rw [← exp_log (by linarith : 0 < 1 + x), exp_le_exp]
  refine le_trans ?_ (le_log_one_add_of_nonneg hx)
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith [mul_nonneg hx (sub_nonneg.2 hxl)]

/-- The tail of the exponential series after its affine part: `exp x - 1 - x` is the sum of
`x ^ (j + 2) / (j + 2)!`. -/
theorem hasSum_pow_add_two_div_factorial (x : ℝ) :
    HasSum (fun j : ℕ ↦ x ^ (j + 2) / (j + 2).factorial) (exp x - 1 - x) := by
  have h := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) x
  rw [← exp_eq_exp_ℝ] at h
  rw [← hasSum_nat_add_iff' 2] at h
  simpa [sum_range_succ, sub_sub] using h

/-- The tail `exp x - 1 - x` of the exponential is nonnegative, so its quotient by a square is
nonnegative. -/
theorem exp_sub_one_sub_id_div_sq_nonneg (x y : ℝ) : 0 ≤ (exp x - 1 - x) / y ^ 2 :=
  div_nonneg (by linarith [add_one_le_exp x]) (sq_nonneg y)

/-- The function `x ↦ (exp x - 1 - x) / x ^ 2` is monotone on `[0, ∞)`. -/
theorem monotoneOn_exp_sub_one_sub_id_div_sq :
    MonotoneOn (fun x ↦ (exp x - 1 - x) / x ^ 2) (Set.Ici 0) := by
  intro u hu v hv huv
  simp only [Set.mem_Ici] at hu hv
  have hseries (x : ℝ) (hx : 0 < x) :
      HasSum (fun j : ℕ ↦ x ^ j / (j + 2).factorial) ((exp x - 1 - x) / x ^ 2) := by
    convert (hasSum_pow_add_two_div_factorial x).div_const (x ^ 2) using 1
    ext j
    field_simp
    ring
  rcases hu.eq_or_lt with rfl | hu'
  · simp only [zero_pow two_ne_zero, div_zero]
    exact exp_sub_one_sub_id_div_sq_nonneg v v
  · refine hasSum_le (fun j ↦ ?_) (hseries u hu') (hseries v (hu'.trans_le huv))
    gcongr

/-- Stretching the argument increases the tail of the exponential after its affine part: for
`k ≥ 1`, `exp x - 1 - x ≤ exp (k x) - 1 - k x`. -/
theorem exp_sub_one_sub_le_exp_mul_sub_one_sub {k : ℝ} (hk : 1 ≤ k) (x : ℝ) :
    exp x - 1 - x ≤ exp (k * x) - 1 - k * x := by
  -- `exp (k x) = exp x exp ((k - 1) x) ≥ exp x (1 + (k - 1) x)`, and `x (exp x - 1) ≥ 0`
  have h1 := add_one_le_exp ((k - 1) * x)
  have h2 : 0 ≤ x * (exp x - 1) := by
    rcases le_total 0 x with hx | hx
    · exact mul_nonneg hx (by linarith [add_one_le_exp x])
    · exact mul_nonneg_of_nonpos_of_nonpos hx (by linarith [exp_le_one_iff.2 hx])
  have h3 : exp (k * x) = exp x * exp ((k - 1) * x) := by
    rw [← exp_add]
    ring_nf
  rw [h3]
  nlinarith [mul_nonneg (exp_pos x).le (sub_nonneg.2 h1), mul_nonneg (sub_nonneg.2 hk) h2]

/-- On `[-1, 1]`, the exponential differs from its Taylor polynomial of degree `2` at `0` by at
most `|x| ^ 3`. -/
theorem abs_exp_sub_one_sub_id_sub_sq_div_two_le {x : ℝ} (hx : |x| ≤ 1) :
    |exp x - 1 - x - x ^ 2 / 2| ≤ |x| ^ 3 := by
  have h := exp_bound hx (n := 3) (by norm_num)
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  rw [show exp x - 1 - x - x ^ 2 / 2 = exp x - (1 + x + x ^ 2 / 2) by ring]
  exact h.trans (by nlinarith [pow_nonneg (abs_nonneg x) 3])

/-- `exp x - 1 ≤ x exp x` for every real `x`. -/
theorem exp_sub_one_le_mul_exp (x : ℝ) : exp x - 1 ≤ x * exp x := by
  nlinarith [add_one_le_exp (-x), exp_pos x, show exp (-x) * exp x = 1 by rw [← exp_add]; simp]

/-- `1 - exp (-a) ≠ 0` for `a ≠ 0`. -/
theorem one_sub_exp_neg_ne_zero {a : ℝ} (ha : a ≠ 0) : 1 - exp (-a) ≠ 0 :=
  sub_ne_zero.2 fun h ↦ ha (neg_eq_zero.1 ((exp_eq_one_iff _).1 h.symm))

/-- The quotient `(exp x - 1 - x) / x ^ 2`, extended by its limit `1 / 2` at `0`. It writes the
normalized compensated exponentials of the sub-ψ nulls in a form continuous at the parameter `0`. -/
noncomputable def expSubOneSubDivSq : ℝ → ℝ :=
  Function.update (fun x ↦ (exp x - 1 - x) / x ^ 2) 0 (1 / 2)

/-- The extended quotient is `1 / 2` at `0`. -/
@[simp]
theorem expSubOneSubDivSq_zero : expSubOneSubDivSq 0 = 1 / 2 :=
  Function.update_self _ _ _

/-- The extended quotient is `(exp x - 1 - x) / x ^ 2` away from `0`. -/
theorem expSubOneSubDivSq_of_ne_zero {x : ℝ} (hx : x ≠ 0) :
    expSubOneSubDivSq x = (exp x - 1 - x) / x ^ 2 :=
  Function.update_of_ne hx _ _

/-- `x ^ 2 * expSubOneSubDivSq x = exp x - 1 - x` at every `x`. -/
theorem sq_mul_expSubOneSubDivSq (x : ℝ) : x ^ 2 * expSubOneSubDivSq x = exp x - 1 - x := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  · rw [expSubOneSubDivSq_of_ne_zero hx]
    field_simp

/-- `1 - b * expSubOneSubDivSq (-b)`, which is `(1 - exp (-b)) / b` for `b ≠ 0`, is positive. -/
theorem one_sub_mul_expSubOneSubDivSq_neg_pos (b : ℝ) : 0 < 1 - b * expSubOneSubDivSq (-b) := by
  rcases eq_or_ne b 0 with rfl | hb
  · simp
  have h := sq_mul_expSubOneSubDivSq (-b)
  have h' : 1 - b * expSubOneSubDivSq (-b) = (1 - exp (-b)) / b := by
    rw [eq_div_iff hb, neg_sq] at *
    linear_combination -h
  rw [h']
  rcases hb.lt_or_gt with hb | hb
  · exact div_pos_of_neg_of_neg (by linarith [one_lt_exp_iff.2 (neg_pos.2 hb)]) hb
  · exact div_pos (by linarith [exp_lt_one_iff.2 (neg_neg_of_pos hb)]) hb

/-- The quotient `(exp x - 1 - x) / x ^ 2`, extended by its limit `1 / 2` at `0`, is continuous. -/
@[fun_prop]
theorem continuous_expSubOneSubDivSq : Continuous expSubOneSubDivSq := by
  refine continuous_iff_continuousAt.2 fun x ↦ ?_
  rcases eq_or_ne x 0 with rfl | hx
  · -- `|(exp y - 1 - y) / y ^ 2 - 1 / 2| ≤ |y|` for `0 < |y| ≤ 1`
    rw [expSubOneSubDivSq, continuousAt_update_same, Metric.tendsto_nhdsWithin_nhds]
    refine fun ε hε ↦ ⟨min ε 1, lt_min hε one_pos, fun y hy0 hy ↦ ?_⟩
    rw [Set.mem_compl_singleton_iff] at hy0
    rw [Real.dist_0_eq_abs, lt_min_iff] at hy
    have hy2 : 0 < y ^ 2 := by positivity
    have h := abs_exp_sub_one_sub_id_sub_sq_div_two_le hy.2.le
    rw [Real.dist_eq, show (exp y - 1 - y) / y ^ 2 - 1 / 2 = (exp y - 1 - y - y ^ 2 / 2) / y ^ 2 by
      field_simp, abs_div, abs_of_pos hy2]
    rw [div_lt_iff₀ hy2]
    calc |exp y - 1 - y - y ^ 2 / 2| ≤ |y| ^ 3 := h
      _ = |y| * y ^ 2 := by rw [pow_succ', ← sq_abs y]
      _ < ε * y ^ 2 := mul_lt_mul_of_pos_right hy.1 hy2
  · rw [expSubOneSubDivSq, continuousAt_update_of_ne hx]
    exact ((continuous_exp.sub continuous_const).sub continuous_id).continuousAt.div
      (continuous_pow 2).continuousAt (pow_ne_zero 2 hx)

/-- The exponential lies above its Taylor polynomial of degree `3` at `0`:
`1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x` for every real `x`. -/
theorem cubic_le_exp (x : ℝ) : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x := by
  rcases le_total 0 x with hx | hx
  · have h := sum_le_exp_of_nonneg hx 4
    norm_num [Finset.sum_range_succ, Nat.factorial] at h
    linarith
  -- on `(-∞, 0]`, the difference has the nonpositive derivative `exp y - (1 + y + y ^ 2 / 2)`
  have hanti : AntitoneOn (fun y ↦ exp y - (1 + y + y ^ 2 / 2 + y ^ 3 / 6)) (Set.Iic 0) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Iic 0) (by fun_prop)
      (f' := fun y ↦ exp y - (1 + y + y ^ 2 / 2)) (fun y _ ↦ ?_) fun y hy ↦ ?_
    · have h := ((hasDerivAt_exp y).sub ((((hasDerivAt_id y).const_add 1).add
        ((hasDerivAt_pow 2 y).div_const 2)).add ((hasDerivAt_pow 3 y).div_const 6)))
      convert h.hasDerivWithinAt using 1
      · ext z
        simp only [Pi.sub_apply, Pi.add_apply, id]
      · norm_num
        ring
    · rw [interior_Iic] at hy
      linarith [exp_le_one_add_add_sq_div_two_of_nonpos (Set.mem_Iio.1 hy).le]
  have h := hanti (Set.mem_Iic.2 hx) (Set.mem_Iic.2 le_rfl) hx
  norm_num at h
  linarith

/-- **Inversion of the sub-gamma bound**, Chernoff's choice of parameter in Bernstein's
inequality [BLM13, Theorem 2.10]: for `b, v, L > 0`, some `t > 0` has
`L ≤ t (√(2 v L) + b L / 3) - v ψ_b(t)`, with `ψ_b(t) = (exp (t b) - 1 - t b) / b ^ 2`. It is
`t = r / (v + b r / 3)` with `r = √(2 v L)`, at which the bound
`ψ_b(t) ≤ t ^ 2 / (2 (1 - t b / 3))` of Tau Ceti's `exp_le_one_add_add_sq_div_of_le` makes the
right-hand side at least `L`. -/
theorem exists_pos_le_mul_sqrt_add_sub_mul_exp_sub_one_sub {b v L : ℝ} (hb : 0 < b)
    (hv : 0 < v) (hL : 0 < L) :
    ∃ t, 0 < t ∧
      L ≤ t * (√(2 * v * L) + b * L / 3) - v * ((exp (t * b) - 1 - t * b) / b ^ 2) := by
  set r := √(2 * v * L)
  have hr : r ^ 2 = 2 * v * L := sq_sqrt (by positivity)
  have hr0 : 0 < r := sqrt_pos.2 (by positivity)
  obtain ⟨s, hs⟩ : ∃ s, s = v + b * r / 3 := ⟨_, rfl⟩
  have hs0 : 0 < s := by rw [hs]; positivity
  refine ⟨r / s, by positivity, ?_⟩
  have htb : r / s * b < 3 := by
    rw [div_mul_eq_mul_div, div_lt_iff₀ hs0]
    nlinarith
  have hψ : (exp (r / s * b) - 1 - r / s * b) / b ^ 2 ≤
      (r / s) ^ 2 / (2 * (1 - r / s * b / 3)) := by
    calc (exp (r / s * b) - 1 - r / s * b) / b ^ 2
        ≤ (r / s * b) ^ 2 / (2 * (1 - r / s * b / 3)) / b ^ 2 := by
          gcongr
          linarith [exp_le_one_add_add_sq_div_of_le le_rfl (by positivity) htb]
      _ = (r / s) ^ 2 / (2 * (1 - r / s * b / 3)) := by field_simp
  have h1 : 1 - r / s * b / 3 = v / s := by
    field_simp
    linear_combination 3 * hs
  have hval : r / s * (r + b * L / 3) - v * ((r / s) ^ 2 / (2 * (1 - r / s * b / 3))) = L := by
    have hv' : v ≠ 0 := hv.ne'
    rw [h1]
    field_simp
    linear_combination 3 * hr - 6 * L * hs
  linarith [mul_le_mul_of_nonneg_left hψ hv.le]

/-- **Bennett's exponent**, Chernoff's choice of parameter in Bennett's inequality
[BLM13, Theorem 2.9]: for `b > 0` and `v, ε ≥ 0`, some `t ≥ 0` has
`t ε - v ψ_b(t) = (v / b ^ 2) h (b ε / v)`, with `ψ_b(t) = (exp (t b) - 1 - t b) / b ^ 2` and
`h u = (1 + u) log (1 + u) - u`. For `v = 0` the right-hand side is `0`. -/
theorem exists_nonneg_mul_sub_mul_exp_sub_one_sub_eq_mul_log {b v ε : ℝ} (hb : 0 < b)
    (hv : 0 ≤ v) (hε : 0 ≤ ε) :
    ∃ t, 0 ≤ t ∧ t * ε - v * ((exp (t * b) - 1 - t * b) / b ^ 2) =
      v / b ^ 2 * ((1 + b * ε / v) * log (1 + b * ε / v) - b * ε / v) := by
  rcases hv.eq_or_lt with rfl | hv
  · exact ⟨0, le_rfl, by simp⟩
  -- `t = log (1 + u) / b` with `u = b ε / v`, at which `exp (t b) = 1 + u`
  have hu : 0 ≤ b * ε / v := by positivity
  refine ⟨log (1 + b * ε / v) / b, div_nonneg (log_nonneg (by linarith)) hb.le, ?_⟩
  rw [div_mul_cancel₀ _ hb.ne', exp_log (by linarith)]
  field_simp
  ring

/-- For `x ∈ [0, 1]` and every `t`, the exponential lies below its chord:
`exp (t x) ≤ 1 - x + x exp t`. -/
theorem exp_mul_le_one_sub_add_mul_exp {x : ℝ} (hx : x ∈ Set.Icc 0 1) (t : ℝ) :
    exp (t * x) ≤ 1 - x + x * exp t := by
  rw [mul_comm t x]
  simpa using convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ t) (sub_nonneg.2 hx.2) hx.1
    (sub_add_cancel 1 x)

/-- **Bennett's bound on the exponential.** For `b > 0`, `l ≥ 0` and `x ≤ b`,
`exp (l x) ≤ 1 + l x + ψ x ^ 2` with `ψ = (exp (l b) - 1 - l b) / b ^ 2`. -/
theorem exp_mul_le_one_add_mul_add_mul_sq {b l x : ℝ} (hb : 0 < b) (hl : 0 ≤ l) (hx : x ≤ b) :
    exp (l * x) ≤ 1 + l * x + (exp (l * b) - 1 - l * b) / b ^ 2 * x ^ 2 := by
  rcases hl.eq_or_lt with rfl | hl
  · simp
  -- in the variables `u = l x ≤ v = l b`, the last term is `φ v * u ^ 2`, with
  -- `φ y = (exp y - 1 - y) / y ^ 2`
  have hv : 0 < l * b := mul_pos hl hb
  have hcoef : (exp (l * b) - 1 - l * b) / b ^ 2 * x ^ 2 =
      (exp (l * b) - 1 - l * b) / (l * b) ^ 2 * (l * x) ^ 2 := by
    field_simp
  rw [hcoef]
  rcases le_or_gt (l * x) 0 with hu | hu
  · -- `exp u ≤ 1 + u + u ^ 2 / 2` for `u ≤ 0`, and `φ v ≥ 1 / 2`
    have h₁ := exp_le_one_add_add_sq_div_two_of_nonpos hu
    have h₂ : 1 / 2 ≤ (exp (l * b) - 1 - l * b) / (l * b) ^ 2 := by
      rw [le_div_iff₀ (by positivity)]
      linarith [quadratic_le_exp_of_nonneg hv.le]
    nlinarith [sq_nonneg (l * x)]
  · have h := monotoneOn_exp_sub_one_sub_id_div_sq (Set.mem_Ici.2 hu.le) (Set.mem_Ici.2 hv.le)
      (mul_le_mul_of_nonneg_left hx hl.le)
    simp only at h
    have h' : exp (l * x) - 1 - l * x = (exp (l * x) - 1 - l * x) / (l * x) ^ 2 * (l * x) ^ 2 :=
      (div_mul_cancel₀ _ (pow_ne_zero 2 hu.ne')).symm
    nlinarith [sq_nonneg (l * x)]

/-- For `x ≥ -1`, `exp (-x) ≤ 1 - x + x ^ 2`: Bennett's bound `exp u ≤ 1 + u + (e - 2) u ^ 2` for
`u ≤ 1`, with `e - 2 ≤ 1`. -/
theorem exp_neg_le_one_sub_add_sq {x : ℝ} (hx : -1 ≤ x) : exp (-x) ≤ 1 - x + x ^ 2 := by
  have h := exp_mul_le_one_add_mul_add_mul_sq one_pos zero_le_one (show -x ≤ 1 by linarith)
  simp only [one_mul, one_pow, div_one] at h
  have he : exp 1 - 1 - 1 ≤ 1 := by linarith [exp_one_lt_three]
  nlinarith [sq_nonneg x]

/-- For `y > 0`, `exp (-y) ≤ n! / y ^ n`. -/
theorem exp_neg_le_factorial_div_pow {y : ℝ} (hy : 0 < y) (n : ℕ) :
    exp (-y) ≤ n.factorial / y ^ n := by
  rw [exp_neg, ← inv_div]
  exact inv_anti₀ (by positivity) (pow_div_factorial_le_exp y hy.le n)

/-- **Jensen's inequality for the exponential** with uniform weights: a sum of exponentials is at
least its number of terms times the exponential of the mean of the exponents. -/
theorem card_mul_exp_sum_div_card_le_sum_exp {ι : Type*} (s : Finset ι) (x : ι → ℝ) :
    #s * exp ((∑ i ∈ s, x i) / #s) ≤ ∑ i ∈ s, exp (x i) := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  have hcard : (0 : ℝ) < #s := Nat.cast_pos.2 hs.card_pos
  have h := convexOn_exp.map_sum_le (t := s) (w := fun _ ↦ 1 / (#s : ℝ)) (p := x)
    (fun _ _ ↦ by positivity) (by rw [sum_const, nsmul_eq_mul]; field_simp)
    (fun _ _ ↦ Set.mem_univ _)
  simp only [smul_eq_mul] at h
  rw [← mul_sum, ← mul_sum, one_div_mul_eq_div, one_div_mul_eq_div] at h
  calc (#s : ℝ) * exp ((∑ i ∈ s, x i) / #s) ≤ #s * ((∑ i ∈ s, exp (x i)) / #s) := by gcongr
    _ = ∑ i ∈ s, exp (x i) := by field_simp

/-- A finite product `∏ i ∈ s, (1 + f i)` of factors with summable `f ≥ 0` is at most
`exp (∑' i, f i)`, uniformly in `s`. -/
theorem prod_one_add_le_exp_tsum {ι : Type*} (s : Finset ι) {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i)
    (hs : Summable f) : ∏ i ∈ s, (1 + f i) ≤ exp (∑' i, f i) :=
  (prod_one_add_le_exp_sum s hf).trans (exp_le_exp.2 (hs.sum_le_tsum s fun i _ ↦ hf i))

/-- The powers of `1 + 1 / n` up to the exponent `n` are at most `e`. -/
lemma one_add_inv_pow_le_exp_of_le {m n : ℕ} (hmn : m ≤ n) : (1 + (n : ℝ)⁻¹) ^ m ≤ exp 1 :=
  (pow_le_pow_right₀ (by simp) hmn).trans one_add_inv_pow_le_exp

/-- A product of factors `1 - x i` with `x i ≤ 1` is at most `exp (-∑ i ∈ s, x i)`. -/
theorem prod_one_sub_le_exp_neg_sum {ι : Type*} {s : Finset ι} {x : ι → ℝ}
    (hx : ∀ i ∈ s, x i ≤ 1) : ∏ i ∈ s, (1 - x i) ≤ exp (-∑ i ∈ s, x i) := by
  rw [← Finset.sum_neg_distrib, exp_sum]
  exact Finset.prod_le_prod₀ (fun i hi ↦ sub_nonneg.2 (hx i hi)) fun i _ ↦ one_sub_le_exp_neg _

/-- For `0 ≤ c ≤ 1` and `η i ∈ [0, 1]`, the product `∏ i ∈ s, (1 - η i c)` is nonnegative. -/
theorem prod_one_sub_mul_nonneg {ι : Type*} {s : Finset ι} {η : ι → ℝ} {c : ℝ} (hc₀ : 0 ≤ c)
    (hc : c ≤ 1) (hη : ∀ i ∈ s, η i ∈ Set.Icc (0 : ℝ) 1) : 0 ≤ ∏ i ∈ s, (1 - η i * c) :=
  Finset.prod_nonneg fun i hi ↦ sub_nonneg.2 ((mul_le_of_le_one_left hc₀ (hη i hi).2).trans hc)

/-- `cosh v` is at least `1 + v ^ 2 / 2`. -/
theorem one_add_sq_div_two_le_cosh (v : ℝ) : 1 + v ^ 2 / 2 ≤ cosh v := by
  have h1 : cosh v = 2 * sinh (v / 2) ^ 2 + 1 := by
    conv_lhs => rw [show v = 2 * (v / 2) by ring]
    rw [cosh_two_mul, cosh_sq]
    ring
  have h2 : (v / 2) ^ 2 ≤ sinh (v / 2) ^ 2 := by
    rcases le_total 0 (v / 2) with h | h
    · nlinarith [self_le_sinh_iff.2 h]
    · nlinarith [sinh_le_self_iff.2 h]
  rw [h1]
  nlinarith

/-- `cosh v - 1 ≤ v ^ 2` for `v ^ 2 ≤ 2`. -/
theorem cosh_sub_one_le_sq {v : ℝ} (hv : v ^ 2 ≤ 2) : cosh v - 1 ≤ v ^ 2 := by
  -- `cosh v ≤ exp (v ^ 2 / 2)` and `exp y - 1 ≤ 2 y` for `0 ≤ y ≤ 1`
  have h1 := cosh_le_exp_half_sq v
  have h2 := (abs_le.1 (abs_exp_sub_one_le (x := v ^ 2 / 2)
    (by rw [abs_of_nonneg (by positivity)]; linarith))).2
  rw [abs_of_nonneg (by positivity)] at h2
  linarith

/-- The moment generating function of a sum of `n` independent uniform signs is `cosh ^ n`: the
average of `exp (a * ∑ i, σ i)` over the `2 ^ n` sign vectors `σ` is `cosh a ^ n`. -/
theorem sum_inv_two_pow_mul_exp_mul_sum_sign (n : ℕ) (a : ℝ) :
    ∑ σ : Fin n → Bool, (2 ^ n : ℝ)⁻¹ * exp (a * ∑ i, if σ i then (1 : ℝ) else -1) =
      cosh a ^ n := by
  have h1 : ∀ σ : Fin n → Bool, exp (a * ∑ i, if σ i then (1 : ℝ) else -1) =
      ∏ i, exp (a * if σ i then 1 else -1) := by
    intro σ; rw [mul_sum, exp_sum]
  simp_rw [h1]
  rw [← mul_sum,
    ← Fintype.prod_sum (fun (_ : Fin n) (b : Bool) ↦ exp (a * if b then 1 else -1))]
  simp only [Fintype.sum_bool, ↓reduceIte, mul_one, Bool.false_eq_true, mul_neg,
    prod_const, card_univ, Fintype.card_fin, cosh_eq]
  rw [div_pow, inv_mul_eq_div]

/-- The exponent `t x - t ^ 2 / 2` of a sub-Gaussian exponential tends to `-∞` as `t → ∞`. -/
theorem tendsto_mul_sub_sq_div_two_atTop (x : ℝ) :
    Tendsto (fun t : ℝ ↦ t * x - t ^ 2 / 2) atTop atBot := by
  refine tendsto_atBot_mono' _ ?_ (tendsto_neg_atTop_atBot (G := ℝ))
  filter_upwards [eventually_ge_atTop (2 * (|x| + 1))] with t ht
  nlinarith [abs_nonneg x, le_abs_self x]

end Real

namespace ENNReal

/-- The exponential of a finite sum, as an extended nonnegative real, is the product of the
exponentials of the terms. -/
theorem ofReal_exp_sum {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    ENNReal.ofReal (Real.exp (∑ i ∈ s, f i)) = ∏ i ∈ s, ENNReal.ofReal (Real.exp (f i)) := by
  rw [Real.exp_sum, ENNReal.ofReal_prod_of_nonneg fun i _ ↦ (Real.exp_pos (f i)).le]

end ENNReal
