/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import LMLExplore.SequentialLearning.FiniteActions
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Algebra.Module.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Order.Filter.AtTopBot.Archimedean
public import Mathlib.Tactic.Module
public import Mathlib.Topology.Algebra.InfiniteSum.ENNReal

/-!
# Learning-rate weights

Stochastic approximation algorithms such as Q-learning update an estimate by the recursion
`x t = (1 - η t) • x (t - 1) + η t • y t`, which moves the estimate towards a new target `y t` with
the learning rate `η t`. Unrolled, the `t`-th iterate is an explicit combination of the initial
value and of the targets,

`x t = (∏_{j=1}^t (1 - η j)) • x 0 + ∑_{i=1}^t η^i_t • y i`,

with the weights `η^i_t = η i ∏_{j=i+1}^t (1 - η j)`.

The weights `η^i_t = learningRateWeight η t i` add up to `1 - ∏_{j=1}^t (1 - η j)`. Analyses of
Q-learning bound the error of the iterates through these weights, and the first part of this file
develops them for any learning rate, in a module over a commutative ring.

Optimistic Q-learning with horizon `H` [JABJ18] uses the learning rate
`α t = qLearningRate H t = (H + 1) / (H + t)`. Since `α 1 = 1`, the initial value gets weight
`α^0_t = 0` for `t ≥ 1` and the weights `α^i_t` add up to `1`. For `H ≥ 1` and `1 ≤ i ≤ t`, they
satisfy [JABJ18, Lemma 4.1]:
* `1 / √t ≤ ∑_{i=1}^t α^i_t / √i ≤ 2 / √t`;
* `α^i_t ≤ (H + 1) / (H + t) ≤ 2 H / t`, hence `∑_{i=1}^t (α^i_t) ^ 2 ≤ 2 H / t`;
* `∑_{t ≥ i} α^i_t = 1 + 1 / H`.
The first bound only needs `H ≥ 0`, and the partial sums `∑_{t=i}^T α^i_t` are at most
`1 + 1 / H` for all `H > 0`.

Tabular Q-learning keeps one estimate per key, a state-action pair, and updates only the estimate
of the key `A k` visited in the round `k`, with the learning rate `η t` at the `t`-th visit. Let
`N_k(a)` be the number of visits of the key `a` before the round `k`, LML's `pullCount A a k`. The
estimate of `a` before the round `k` is a combination of the targets `y i` of the rounds `i < k`
that visit `a`, with the weights `η^{N_i(a) + 1}_{N_k(a)}`. If every round `k < K` collects these
weighted targets of the key that it visits, then a target `y i ≥ 0` is collected with a total weight
at most `1 + 1 / H` for the learning rate `α` [JABJ18, proof of Theorem 1].

## Main definitions

* `LMLExplore.learningRateWeight η t i`: the weight `η i ∏_{j=i+1}^t (1 - η j)` of the `i`-th
  target in the `t`-th iterate.
* `LMLExplore.qLearningRate H t`: the learning rate `(H + 1) / (H + t)` of optimistic Q-learning.

## Main statements

* `LMLExplore.eq_prod_smul_add_sum_learningRateWeight_smul`: the unrolled recursion;
  `LMLExplore.le_prod_mul_add_sum_learningRateWeight_mul`,
  `LMLExplore.prod_mul_add_sum_learningRateWeight_mul_le`: its upper and lower bound forms in an
  ordered ring, for learning rates at most `1`;
  `LMLExplore.le_prod_mul_add_sum_learningRateWeight_mul_of_le`: the upper bound form unrolled from
  any iteration `n`, with the weights `η^i_t` of the iterations `n < i ≤ t`.
* `LMLExplore.sum_learningRateWeight`: `∑_{i=1}^t η^i_t = 1 - ∏_{j=1}^t (1 - η j)`;
  `LMLExplore.sum_Ioc_learningRateWeight_le_one`: `∑_{i=n+1}^t η^i_t ≤ 1` for learning rates in
  `[0, 1]`.
* `LMLExplore.sum_learningRateWeight_qLearningRate`: `∑_{i=1}^t α^i_t = 1` for `t ≥ 1`.
* `LMLExplore.one_div_sqrt_le_sum_learningRateWeight_qLearningRate_div_sqrt`,
  `LMLExplore.sum_learningRateWeight_qLearningRate_div_sqrt_le`:
  `1 / √t ≤ ∑_{i=1}^t α^i_t / √i ≤ 2 / √t`.
* `LMLExplore.learningRateWeight_qLearningRate_le_two_mul_div`: `α^i_t ≤ 2 H / t`.
* `LMLExplore.sum_learningRateWeight_qLearningRate_sq_le`: `∑_{i=1}^t (α^i_t) ^ 2 ≤ 2 H / t`.
* `LMLExplore.hasSum_learningRateWeight_qLearningRate`: `∑_{t ≥ i} α^i_t = 1 + 1 / H`.
* `LMLExplore.eq_prod_smul_add_sum_learningRateWeight_pullCount_smul`: the unrolled recursion of an
  estimate that is only updated at the visits of its key.
* `LMLExplore.sum_range_ite_learningRateWeight_pullCount_smul`: the sum over the visits of a key of
  the weights times a function of the number of the visit.
* `LMLExplore.sum_sum_learningRateWeight_qLearningRate_pullCount_mul_le`: the total weight of the
  targets collected by the visits of their keys.
* `LMLExplore.le_div_add_one_of_le_one_sub_two_div_mul_add`: the induction step of the `1 / T`
  rate of steps of order `1 / t` [BCN18].

## References

* [JABJ18] C. Jin, Z. Allen-Zhu, S. Bubeck and M. I. Jordan, *Is Q-learning provably efficient?*,
  NeurIPS 2018, arXiv:1807.03765.
* [BCN18] L. Bottou, F. E. Curtis and J. Nocedal, *Optimization methods for large-scale machine
  learning*, SIAM Review 60(2), 2018.
-/

public section

open Finset Filter Learning Topology

namespace LMLExplore

section Weight

variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

/-- The weight `η i * ∏_{j=i+1}^t (1 - η j)` of the `i`-th target `y i` in the `t`-th iterate of
the recursion `x t = (1 - η t) • x (t - 1) + η t • y t`, for `1 ≤ i ≤ t`. -/
def learningRateWeight (η : ℕ → R) (t i : ℕ) : R := η i * ∏ j ∈ Ioc i t, (1 - η j)

theorem learningRateWeight_def (η : ℕ → R) (t i : ℕ) :
    learningRateWeight η t i = η i * ∏ j ∈ Ioc i t, (1 - η j) := (rfl)

/-- The last target `y t` of the `t`-th iterate has weight `η t`. -/
@[simp]
theorem learningRateWeight_self (η : ℕ → R) (t : ℕ) : learningRateWeight η t t = η t := by
  simp [learningRateWeight_def]

/-- Each step of the recursion multiplies the weights of the previous targets by `1 - η (t + 1)`. -/
theorem learningRateWeight_succ (η : ℕ → R) {t i : ℕ} (hi : i ≤ t) :
    learningRateWeight η (t + 1) i = (1 - η (t + 1)) * learningRateWeight η t i := by
  rw [learningRateWeight_def, learningRateWeight_def, prod_Ioc_succ_top hi]
  ring

/-- The combinations `∑_{i=1}^t η^i_t • y i` of the targets satisfy the recursion
`x (t + 1) = (1 - η (t + 1)) • x t + η (t + 1) • y (t + 1)`. -/
theorem sum_learningRateWeight_smul_succ (η : ℕ → R) (y : ℕ → M) (t : ℕ) :
    ∑ i ∈ Icc 1 (t + 1), learningRateWeight η (t + 1) i • y i =
      (1 - η (t + 1)) • ∑ i ∈ Icc 1 t, learningRateWeight η t i • y i +
        η (t + 1) • y (t + 1) := by
  rw [sum_Icc_succ_top (by omega), learningRateWeight_self, smul_sum]
  congr 1
  refine sum_congr rfl fun i hi ↦ ?_
  rw [learningRateWeight_succ η (mem_Icc.1 hi).2, mul_smul]

/-- **The unrolled recursion.** If `x (t + 1) = (1 - η (t + 1)) • x t + η (t + 1) • y (t + 1)` for
every `t`, then `x t = (∏_{j=1}^t (1 - η j)) • x 0 + ∑_{i=1}^t η^i_t • y i`. -/
theorem eq_prod_smul_add_sum_learningRateWeight_smul {η : ℕ → R} {x y : ℕ → M}
    (hx : ∀ t, x (t + 1) = (1 - η (t + 1)) • x t + η (t + 1) • y (t + 1)) (t : ℕ) :
    x t = (∏ j ∈ Icc 1 t, (1 - η j)) • x 0 + ∑ i ∈ Icc 1 t, learningRateWeight η t i • y i := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [hx, ih, sum_learningRateWeight_smul_succ, prod_Icc_succ_top (by omega)]
    module

/-- The weights of the targets add up to `1 - ∏_{j=1}^t (1 - η j)`, the complement of the weight of
the initial value. This is `Finset.prod_one_sub_ordered'` on `Icc 1 t`, with
`{j ∈ Icc 1 t | i < j}` rewritten to `Ioc i t`. -/
theorem sum_learningRateWeight (η : ℕ → R) (t : ℕ) :
    ∑ i ∈ Icc 1 t, learningRateWeight η t i = 1 - ∏ j ∈ Icc 1 t, (1 - η j) := by
  rw [prod_one_sub_ordered', sub_sub_cancel]
  refine sum_congr rfl fun i hi ↦ ?_
  rw [learningRateWeight_def]
  congr 2
  ext j
  simp only [mem_filter, mem_Icc, mem_Ioc]
  have := (mem_Icc.1 hi).1
  omega

/-- The weights are nonnegative when the learning rates lie in `[0, 1]`. -/
theorem learningRateWeight_nonneg {R : Type*} [CommRing R] [PartialOrder R] [IsOrderedRing R]
    {η : ℕ → R} {t i : ℕ} (hi : 0 ≤ η i) (hη : ∀ j ∈ Ioc i t, η j ≤ 1) :
    0 ≤ learningRateWeight η t i :=
  mul_nonneg hi (prod_nonneg fun j hj ↦ sub_nonneg.2 (hη j hj))

/-- The weights are at most the learning rate when the learning rates lie in `[0, 1]`. -/
theorem learningRateWeight_le {R : Type*} [CommRing R] [PartialOrder R] [IsOrderedRing R]
    {η : ℕ → R} {t i : ℕ} (hi : 0 ≤ η i) (hη : ∀ j ∈ Ioc i t, η j ∈ Set.Icc (0 : R) 1) :
    learningRateWeight η t i ≤ η i :=
  mul_le_of_le_one_right hi (prod_le_one₀ (fun j hj ↦ sub_nonneg.2 (hη j hj).2)
    fun j hj ↦ sub_le_self _ (hη j hj).1)

end Weight

/-- Learning rates in `[0, 1]` from iteration `1` on are in `[0, 1]` at every iteration
`i ∈ Ioc k t`. -/
theorem learningRate_mem_Icc_of_mem_Ioc {R : Type*} [Preorder R] [Zero R] [One R] {η : ℕ → R}
    (hη : ∀ t, η (t + 1) ∈ Set.Icc (0 : R) 1) {k t i : ℕ} (hi : i ∈ Ioc k t) :
    η i ∈ Set.Icc (0 : R) 1 := by
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by have := (mem_Ioc.1 hi).1; omega⟩
  exact hη j

section Ordered

variable {R : Type*} [CommRing R] [PartialOrder R] [IsOrderedRing R] {η x y : ℕ → R}

/-- **The unrolled recursive upper bound from an iteration `n`.** If the learning rates are at most
`1` and `x (k + 1) ≤ (1 - η (k + 1)) * x k + η (k + 1) * y (k + 1)` for every `k ≥ n`, then for
`n ≤ t`, `x t ≤ (∏_{j=n+1}^t (1 - η j)) * x n + ∑_{i=n+1}^t η^i_t * y i`. -/
theorem le_prod_mul_add_sum_learningRateWeight_mul_of_le {n : ℕ}
    (hη : ∀ k, n ≤ k → η (k + 1) ≤ 1)
    (hx : ∀ k, n ≤ k → x (k + 1) ≤ (1 - η (k + 1)) * x k + η (k + 1) * y (k + 1)) {t : ℕ}
    (hnt : n ≤ t) :
    x t ≤ (∏ j ∈ Ioc n t, (1 - η j)) * x n + ∑ i ∈ Ioc n t, learningRateWeight η t i * y i := by
  induction t, hnt using Nat.le_induction with
  | base => simp
  | succ t hnt ih =>
    have h : ∑ i ∈ Ioc n (t + 1), learningRateWeight η (t + 1) i * y i =
        (1 - η (t + 1)) * ∑ i ∈ Ioc n t, learningRateWeight η t i * y i +
          η (t + 1) * y (t + 1) := by
      rw [sum_Ioc_succ_top hnt, learningRateWeight_self, mul_sum]
      congr 1
      refine sum_congr rfl fun i hi ↦ ?_
      rw [learningRateWeight_succ η (mem_Ioc.1 hi).2, mul_assoc]
    rw [h, prod_Ioc_succ_top hnt]
    calc x (t + 1) ≤ (1 - η (t + 1)) * x t + η (t + 1) * y (t + 1) := hx t hnt
      _ ≤ (1 - η (t + 1)) * ((∏ j ∈ Ioc n t, (1 - η j)) * x n +
          ∑ i ∈ Ioc n t, learningRateWeight η t i * y i) + η (t + 1) * y (t + 1) := by
        gcongr
        exact sub_nonneg.2 (hη t hnt)
      _ = _ := by ring

/-- **The unrolled recursive upper bound.** If the learning rates are at most `1` and
`x (t + 1) ≤ (1 - η (t + 1)) * x t + η (t + 1) * y (t + 1)` for every `t`, then
`x t ≤ (∏_{j=1}^t (1 - η j)) * x 0 + ∑_{i=1}^t η^i_t * y i`. -/
theorem le_prod_mul_add_sum_learningRateWeight_mul (hη : ∀ t, η (t + 1) ≤ 1)
    (hx : ∀ t, x (t + 1) ≤ (1 - η (t + 1)) * x t + η (t + 1) * y (t + 1)) (t : ℕ) :
    x t ≤ (∏ j ∈ Icc 1 t, (1 - η j)) * x 0 + ∑ i ∈ Icc 1 t, learningRateWeight η t i * y i := by
  simpa only [← Finset.Icc_add_one_left_eq_Ioc, zero_add] using
    le_prod_mul_add_sum_learningRateWeight_mul_of_le (fun k _ ↦ hη k) (fun k _ ↦ hx k)
      (Nat.zero_le t)

/-- **The unrolled recursive lower bound.** If the learning rates are at most `1` and
`(1 - η (t + 1)) * x t + η (t + 1) * y (t + 1) ≤ x (t + 1)` for every `t`, then
`(∏_{j=1}^t (1 - η j)) * x 0 + ∑_{i=1}^t η^i_t * y i ≤ x t`. -/
theorem prod_mul_add_sum_learningRateWeight_mul_le (hη : ∀ t, η (t + 1) ≤ 1)
    (hx : ∀ t, (1 - η (t + 1)) * x t + η (t + 1) * y (t + 1) ≤ x (t + 1)) (t : ℕ) :
    (∏ j ∈ Icc 1 t, (1 - η j)) * x 0 + ∑ i ∈ Icc 1 t, learningRateWeight η t i * y i ≤ x t := by
  have h := le_prod_mul_add_sum_learningRateWeight_mul (x := -x) (y := -y) hη
    (fun t ↦ by simpa only [Pi.neg_apply, mul_neg, ← neg_add, neg_le_neg_iff] using hx t) t
  simpa only [Pi.neg_apply, mul_neg, sum_neg_distrib, ← neg_add, neg_le_neg_iff] using h

/-- For learning rates in `[0, 1]`, the weights `η^i_t` of the iterations `n < i ≤ t` add up to at
most `1`: they are part of the weights of `sum_learningRateWeight`, which add up to
`1 - ∏_{j=1}^t (1 - η j) ≤ 1`. -/
theorem sum_Ioc_learningRateWeight_le_one (hη : ∀ t, η (t + 1) ∈ Set.Icc (0 : R) 1) (n t : ℕ) :
    ∑ i ∈ Ioc n t, learningRateWeight η t i ≤ 1 := by
  have hη' {k i : ℕ} (hi : i ∈ Ioc k t) := learningRate_mem_Icc_of_mem_Ioc hη hi
  have hIcc : Icc 1 t = Ioc 0 t := Icc_add_one_left_eq_Ioc 0 t
  calc ∑ i ∈ Ioc n t, learningRateWeight η t i
      ≤ ∑ i ∈ Ioc 0 t, learningRateWeight η t i :=
        sum_le_sum_of_subset_of_nonneg (Ioc_subset_Ioc_left (Nat.zero_le n)) fun i hi _ ↦
          learningRateWeight_nonneg (hη' hi).1 fun j hj ↦ (hη' hj).2
    _ ≤ 1 := by
      rw [← hIcc, sum_learningRateWeight, hIcc]
      exact sub_le_self _ (prod_nonneg fun j hj ↦ sub_nonneg.2 (hη' hj).2)

end Ordered

section QLearning

variable {H : ℝ}

/-- The learning rate `α t = (H + 1) / (H + t)` of optimistic Q-learning with horizon `H`
[JABJ18]. It is meaningful for `t ≥ 1`. -/
noncomputable def qLearningRate (H : ℝ) (t : ℕ) : ℝ := (H + 1) / (H + t)

theorem qLearningRate_def (H : ℝ) (t : ℕ) : qLearningRate H t = (H + 1) / (H + t) := (rfl)

/-- The first step has learning rate `1`. -/
@[simp]
theorem qLearningRate_one (hH : H + 1 ≠ 0) : qLearningRate H 1 = 1 := by
  simp [qLearningRate_def, hH]

/-- `1 - α t = (t - 1) / (H + t)`. -/
theorem one_sub_qLearningRate {t : ℕ} (hH : H + t ≠ 0) :
    1 - qLearningRate H t = (t - 1) / (H + t) := by
  rw [qLearningRate_def]
  field_simp
  ring

theorem qLearningRate_nonneg (hH : 0 ≤ H) (t : ℕ) : 0 ≤ qLearningRate H t := by
  rw [qLearningRate_def]
  positivity

/-- `α t ≤ 1` for `t ≥ 1`. -/
theorem qLearningRate_le_one (hH : 0 ≤ H) {t : ℕ} (ht : 1 ≤ t) : qLearningRate H t ≤ 1 := by
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  exact div_le_one_of_le₀ (by linarith) (by linarith)

/-- `(H + 1) / (H + t) ≤ 2 H / t` for `H ≥ 1` and `t ≥ 1`. -/
theorem qLearningRate_le_two_mul_div (hH : 1 ≤ H) {t : ℕ} (ht : 1 ≤ t) :
    qLearningRate H t ≤ 2 * H / t := by
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  rw [qLearningRate_def, div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- With the learning rate `(H + 1) / (H + t)`, the initial value has weight `0` in the iterates
`t ≥ 1`, since the first step replaces it by the first target. -/
theorem prod_one_sub_qLearningRate_eq_zero (hH : H + 1 ≠ 0) {t : ℕ} (ht : 1 ≤ t) :
    ∏ j ∈ Icc 1 t, (1 - qLearningRate H j) = 0 :=
  prod_eq_zero (mem_Icc.2 ⟨le_rfl, ht⟩) (by simp [qLearningRate_one hH])

/-- With the learning rate `(H + 1) / (H + t)`, the weights of the targets add up to `1`
[JABJ18, Lemma 4.1]. -/
theorem sum_learningRateWeight_qLearningRate (hH : H + 1 ≠ 0) {t : ℕ} (ht : 1 ≤ t) :
    ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i = 1 := by
  rw [sum_learningRateWeight, prod_one_sub_qLearningRate_eq_zero hH ht, sub_zero]

/-- The products `∏_{j=i+1}^t (1 - α j)` of the learning rate `(H + 1) / (H + t)` are
nonnegative, since `α j ≤ 1` for `j ≥ 1`. -/
theorem prod_Ioc_one_sub_qLearningRate_nonneg (hH : 0 ≤ H) (i t : ℕ) :
    0 ≤ ∏ j ∈ Ioc i t, (1 - qLearningRate H j) :=
  prod_nonneg fun j hj ↦ sub_nonneg.2 (qLearningRate_le_one hH (by have := (mem_Ioc.1 hj).1; omega))

/-- The weights of the learning rate `(H + 1) / (H + t)` are nonnegative. -/
theorem learningRateWeight_qLearningRate_nonneg (hH : 0 ≤ H) (t i : ℕ) :
    0 ≤ learningRateWeight (qLearningRate H) t i :=
  learningRateWeight_nonneg (qLearningRate_nonneg hH i) fun j hj ↦
    qLearningRate_le_one hH (by have := (mem_Ioc.1 hj).1; omega)

/-- The weight of every target of the `t`-th iterate is at most the learning rate
`(H + 1) / (H + t)` of the last one. -/
theorem learningRateWeight_qLearningRate_le (hH : 0 ≤ H) {t i : ℕ} (hit : i ≤ t) :
    learningRateWeight (qLearningRate H) t i ≤ qLearningRate H t := by
  induction t, hit using Nat.le_induction with
  | base => simp
  | succ t hit ih =>
    rw [learningRateWeight_succ _ hit]
    calc (1 - qLearningRate H (t + 1)) * learningRateWeight (qLearningRate H) t i
        ≤ (1 - qLearningRate H (t + 1)) * qLearningRate H t :=
          mul_le_mul_of_nonneg_left ih (sub_nonneg.2 (qLearningRate_le_one hH (by omega)))
      _ ≤ qLearningRate H (t + 1) := by
          rcases (add_nonneg hH (Nat.cast_nonneg t : (0 : ℝ) ≤ t)).eq_or_lt with h0 | h0
          · rw [qLearningRate_def H t, ← h0, div_zero, mul_zero]
            exact qLearningRate_nonneg hH _
          rw [one_sub_qLearningRate (by positivity), qLearningRate_def, qLearningRate_def]
          push_cast
          rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos (by positivity) h0) (by positivity)]
          have : 0 ≤ (H + 1) * (H + (t + 1)) * H := by positivity
          nlinarith

/-- The weight of every target of the `t`-th iterate is at most `2 H / t` [JABJ18, Lemma 4.1]. -/
theorem learningRateWeight_qLearningRate_le_two_mul_div (hH : 1 ≤ H) {t i : ℕ} (hit : i ≤ t)
    (ht : 1 ≤ t) : learningRateWeight (qLearningRate H) t i ≤ 2 * H / t :=
  (learningRateWeight_qLearningRate_le (by linarith) hit).trans (qLearningRate_le_two_mul_div hH ht)

/-- The squared weights of the targets of the `t`-th iterate add up to at most `2 H / t`
[JABJ18, Lemma 4.1]. -/
theorem sum_learningRateWeight_qLearningRate_sq_le (hH : 1 ≤ H) {t : ℕ} (ht : 1 ≤ t) :
    ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i ^ 2 ≤ 2 * H / t := by
  calc ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i ^ 2
      ≤ ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i * (2 * H / t) := by
        refine sum_le_sum fun i hi ↦ ?_
        rw [sq]
        exact mul_le_mul_of_nonneg_left
          (learningRateWeight_qLearningRate_le_two_mul_div hH (mem_Icc.1 hi).2 ht)
          (learningRateWeight_qLearningRate_nonneg (by linarith) t i)
    _ = 2 * H / t := by
        rw [← sum_mul, sum_learningRateWeight_qLearningRate (by linarith) ht, one_mul]

/-- `1 / √t ≤ ∑_{i=1}^t α^i_t / √i` [JABJ18, Lemma 4.1]. -/
theorem one_div_sqrt_le_sum_learningRateWeight_qLearningRate_div_sqrt (hH : 0 ≤ H) {t : ℕ}
    (ht : 1 ≤ t) :
    1 / √t ≤ ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i / √i := by
  calc 1 / √t = ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i / √t := by
        rw [← sum_div, sum_learningRateWeight_qLearningRate (by linarith) ht]
    _ ≤ ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i / √i := by
        refine sum_le_sum fun i hi ↦ ?_
        have hi1 : (1 : ℝ) ≤ i := by exact_mod_cast (mem_Icc.1 hi).1
        exact div_le_div_of_nonneg_left (learningRateWeight_qLearningRate_nonneg hH t i)
          (Real.sqrt_pos.2 (by linarith))
          (Real.sqrt_le_sqrt (by exact_mod_cast (mem_Icc.1 hi).2))

/-- The algebraic identity behind the induction step of
`sum_learningRateWeight_qLearningRate_div_sqrt_le`, with `a = √t` and `b = √(t + 1)`. -/
private lemma div_mul_two_div_add_div_mul_inv_eq {H t a b : ℝ} (hb : 0 < b)
    (hHt : 0 < H + (t + 1)) (ha2 : a ^ 2 = t) :
    t / (H + (t + 1)) * (2 * a⁻¹) + (H + 1) / (H + (t + 1)) * b⁻¹ =
      (2 * (a * b) + (H + 1)) / ((H + (t + 1)) * b) := by
  subst ha2
  field_simp

/-- `∑_{i=1}^t α^i_t / √i ≤ 2 / √t` [JABJ18, Lemma 4.1]. -/
theorem sum_learningRateWeight_qLearningRate_div_sqrt_le (hH : 0 ≤ H) {t : ℕ} (ht : 1 ≤ t) :
    ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i / √i ≤ 2 / √t := by
  induction t, ht using Nat.le_induction with
  | base =>
    have hH1 : H + 1 ≠ 0 := by linarith
    simp [hH1]
  | succ t ht ih =>
    have h := sum_learningRateWeight_smul_succ (qLearningRate H) (fun i ↦ (√(i : ℝ))⁻¹) t
    simp only [smul_eq_mul] at h
    simp only [div_eq_mul_inv] at ih ⊢
    rw [h, one_sub_qLearningRate (by positivity), qLearningRate_def]
    push_cast
    simp only [add_sub_cancel_right]
    have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
    have ha2 : √(t : ℝ) ^ 2 = t := Real.sq_sqrt (by linarith)
    have hb2 : √((t : ℝ) + 1) ^ 2 = t + 1 := Real.sq_sqrt (by linarith)
    have ha : 0 < √(t : ℝ) := Real.sqrt_pos.2 (by linarith)
    have hb : 0 < √((t : ℝ) + 1) := Real.sqrt_pos.2 (by linarith)
    -- `2 √t √(t + 1) ≤ 2 t + 1`, by the inequality of arithmetic and geometric means
    have key : 2 * (√(t : ℝ) * √((t : ℝ) + 1)) + (H + 1) ≤ 2 * (H + (t + 1)) := by
      nlinarith [sq_nonneg (√(t : ℝ) - √((t : ℝ) + 1))]
    calc (t : ℝ) / (H + (t + 1)) *
          ∑ i ∈ Icc 1 t, learningRateWeight (qLearningRate H) t i * (√(i : ℝ))⁻¹ +
            (H + 1) / (H + (t + 1)) * (√((t : ℝ) + 1))⁻¹
        ≤ t / (H + (t + 1)) * (2 * (√(t : ℝ))⁻¹) +
            (H + 1) / (H + (t + 1)) * (√((t : ℝ) + 1))⁻¹ := by
          gcongr
      _ = (2 * (√(t : ℝ) * √((t : ℝ) + 1)) + (H + 1)) / ((H + (t + 1)) * √((t : ℝ) + 1)) :=
          div_mul_two_div_add_div_mul_inv_eq hb (by positivity) ha2
      _ ≤ 2 * (H + (t + 1)) / ((H + (t + 1)) * √((t : ℝ) + 1)) := by gcongr
      _ = 2 * (√((t : ℝ) + 1))⁻¹ := by
        field_simp

/-- The partial sums of the weights of the `i`-th target over the iterates `t = i, …, i + N - 1`
in closed form: `(1 + 1 / H) * (1 - (H + i + N) / (H + i) * ∏_{j=i+1}^{i+N} (1 - α j))`. -/
theorem sum_range_learningRateWeight_qLearningRate (hH : 0 < H) (i N : ℕ) :
    ∑ n ∈ range N, learningRateWeight (qLearningRate H) (i + n) i =
      (1 + 1 / H) * (1 - (H + i + N) / (H + i) *
        ∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) := by
  induction N with
  | zero => simp [(by positivity : H + i ≠ 0)]
  | succ N ih =>
    rw [sum_range_succ, ih, learningRateWeight_def, ← add_assoc, prod_Ioc_succ_top (by omega),
      one_sub_qLearningRate (by positivity), qLearningRate_def]
    push_cast
    field_simp
    ring

/-- The remainder `(H + i + N) / (H + i) * ∏_{j=i+1}^{i+N} (1 - α j)` in the closed form of the
partial sums `sum_range_learningRateWeight_qLearningRate` is nonnegative. -/
private lemma div_mul_prod_Ioc_one_sub_qLearningRate_nonneg (hH : 0 ≤ H) (i N : ℕ) :
    0 ≤ (H + i + N) / (H + i) * ∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j) :=
  mul_nonneg (by positivity) (prod_Ioc_one_sub_qLearningRate_nonneg hH i (i + N))

/-- The partial sums of the weights of the `i`-th target over the iterates `t ≥ i` are at most
`1 + 1 / H`. -/
theorem sum_range_learningRateWeight_qLearningRate_le (hH : 0 < H) (i N : ℕ) :
    ∑ n ∈ range N, learningRateWeight (qLearningRate H) (i + n) i ≤ 1 + 1 / H := by
  rw [sum_range_learningRateWeight_qLearningRate hH]
  have := div_mul_prod_Ioc_one_sub_qLearningRate_nonneg hH.le i N
  have : 0 ≤ 1 + 1 / H := by positivity
  nlinarith

/-- For `H ≥ 1`, `(H + i + N) * ∏_{j=i+1}^{i+N} (1 - α j) * (i + N) ≤ (H + i) * i`: the remainder
of the partial sums vanishes. -/
private lemma mul_prod_one_sub_qLearningRate_le (hH : 1 ≤ H) (i N : ℕ) :
    (H + i + N) * (∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) * (i + N) ≤ (H + i) * i := by
  induction N with
  | zero => simp
  | succ N ih =>
    have hprod := prod_Ioc_one_sub_qLearningRate_nonneg (by linarith : 0 ≤ H) i (i + N)
    rw [← add_assoc, prod_Ioc_succ_top (by omega), one_sub_qLearningRate (by positivity)]
    push_cast
    calc (H + i + (N + 1)) * ((∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) *
          ((i + N + 1 - 1) / (H + (i + N + 1)))) * (i + (N + 1))
        = (∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) * (i + N) * (i + N + 1) := by
          field_simp
          ring
      _ ≤ (∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) * (i + N) * (H + i + N) := by
          exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ ≤ (H + i) * i := by linarith

/-- **The total weight of a target.** For `H ≥ 1`, the weights of the `i`-th target over all the
iterates `t ≥ i` add up to `1 + 1 / H` [JABJ18, Lemma 4.1]. -/
theorem hasSum_learningRateWeight_qLearningRate (hH : 1 ≤ H) (i : ℕ) :
    HasSum (fun n ↦ learningRateWeight (qLearningRate H) (i + n) i) (1 + 1 / H) := by
  have hH0 : 0 < H := by linarith
  rw [hasSum_iff_tendsto_nat_of_nonneg
    (fun n ↦ learningRateWeight_qLearningRate_nonneg hH0.le _ _)]
  simp_rw [sum_range_learningRateWeight_qLearningRate hH0]
  -- the remainder is squeezed between `0` and `i / (i + N)`
  have hr0 := div_mul_prod_Ioc_one_sub_qLearningRate_nonneg hH0.le i
  have hr : ∀ N : ℕ, 1 ≤ N →
      (H + i + N) / (H + i) * ∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j) ≤ i / (i + N) :=
    fun N hN ↦ by
      have hN' : (0 : ℝ) < i + N := by
        have : (1 : ℝ) ≤ N := by exact_mod_cast hN
        linarith [(Nat.cast_nonneg i : (0 : ℝ) ≤ i)]
      rw [le_div_iff₀ hN']
      calc (H + i + N) / (H + i) * (∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) * (i + N)
          = (H + i + N) * (∏ j ∈ Ioc i (i + N), (1 - qLearningRate H j)) * (i + N) / (H + i) := by
            ring
        _ ≤ (H + i) * i / (H + i) :=
            div_le_div_of_nonneg_right (mul_prod_one_sub_qLearningRate_le hH i N) (by positivity)
        _ = i := by field_simp
  have hlim : Tendsto (fun N : ℕ ↦ (i : ℝ) / (i + N)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop
      (tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop)
  have hr_lim := tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall hr0) (eventually_atTop.2 ⟨1, hr⟩)
  have h := ((tendsto_const_nhds (x := (1 : ℝ))).sub hr_lim).const_mul (1 + 1 / H)
  rwa [sub_zero, mul_one] at h

end QLearning

section Visits

/-! ### Estimates updated at the visits of their key -/

variable {α Ω : Type*} [DecidableEq α] {A : ℕ → Ω → α} {a : α} {ω : Ω}

section Module

variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

/-- **The unrolled recursion at the visits of a key.** Let `N_k(a)` be the number of visits of the
key `a` before the round `k` by the sequence `A`. If `x (k + 1) = (1 - η t) • x k + η t • y k` with
`t = N_k(a) + 1` for the rounds `k` that visit `a`, and `x (k + 1) = x k` for the others, then
`x k = (∏_{j=1}^{N_k(a)} (1 - η j)) • x 0 + ∑_{i < k, A i = a} η^{N_i(a) + 1}_{N_k(a)} • y i`. -/
theorem eq_prod_smul_add_sum_learningRateWeight_pullCount_smul {η : ℕ → R} {x y : ℕ → M}
    (hx : ∀ k, x (k + 1) = if A k ω = a then
      (1 - η (pullCount A a k ω + 1)) • x k + η (pullCount A a k ω + 1) • y k else x k) (k : ℕ) :
    x k = (∏ j ∈ Icc 1 (pullCount A a k ω), (1 - η j)) • x 0 +
      ∑ i ∈ range k, if A i ω = a then
        learningRateWeight η (pullCount A a k ω) (pullCount A a i ω + 1) • y i else 0 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [hx, sum_range_succ, pullCount_add_one]
    split_ifs with hk
    · -- the visit in the round `k` multiplies the weights of the previous visits by `1 - η t`
      have h_sum : ∑ i ∈ range k, (if A i ω = a then learningRateWeight η
          (pullCount A a k ω + 1) (pullCount A a i ω + 1) • y i else 0) =
          (1 - η (pullCount A a k ω + 1)) • ∑ i ∈ range k, if A i ω = a then
            learningRateWeight η (pullCount A a k ω) (pullCount A a i ω + 1) • y i else 0 := by
        rw [smul_sum]
        refine sum_congr rfl fun i hi ↦ ?_
        split_ifs with hia
        · subst hia
          have h_lt := pullCount_mono (A := A) (A i ω) (Nat.succ_le_of_lt (mem_range.1 hi)) ω
          rw [pullCount_action_eq_pullCount_add_one] at h_lt
          rw [learningRateWeight_succ η h_lt, mul_smul]
        · rw [smul_zero]
      rw [learningRateWeight_self, prod_Icc_succ_top (by omega), h_sum]
      nth_rw 1 [ih]
      module
    · simpa using ih

/-- The sum over the visits of the key `a` before the round `k` of their weights
`η^{N_i(a) + 1}_{N_k(a)}` times a function `f` of the number `N_i(a) + 1` of the visit is
`∑_{j=1}^{N_k(a)} η^j_{N_k(a)} • f j`. -/
theorem sum_range_ite_learningRateWeight_pullCount_smul (η : ℕ → R) (f : ℕ → M) (k : ℕ) :
    (∑ i ∈ range k, if A i ω = a then learningRateWeight η (pullCount A a k ω)
      (pullCount A a i ω + 1) • f (pullCount A a i ω + 1) else 0) =
      ∑ j ∈ Icc 1 (pullCount A a k ω), learningRateWeight η (pullCount A a k ω) j • f j := by
  rw [sum_range_ite_action_eq
    (fun j ↦ learningRateWeight η (pullCount A a k ω) (j + 1) • f (j + 1)), range_eq_Ico,
    sum_Ico_add' (fun j ↦ learningRateWeight η (pullCount A a k ω) j • f j) 0 _ 1, zero_add,
    Ico_add_one_right_eq_Icc]

end Module

/-- **The total weight of the targets at the visits of their keys** [JABJ18, proof of Theorem 1].
Let `N_k(a)` be the number of visits of the key `a` before the round `k` by the sequence `A`, and
let `α^i_t` be the weights of the learning rate `(H + 1) / (H + t)`. If the round `k` collects the
targets `φ i ≥ 0` of the previous visits `i < k` of its key `a = A k` with the weights
`α^{N_i(a) + 1}_{N_k(a)}`, then the rounds `k < K` collect at most `(1 + 1 / H) ∑_{i < K} φ i`. -/
theorem sum_sum_learningRateWeight_qLearningRate_pullCount_mul_le {H : ℝ} (hH : 0 < H)
    {φ : ℕ → ℝ} {K : ℕ} (hφ : ∀ i < K, 0 ≤ φ i) :
    ∑ k ∈ range K, ∑ i ∈ range k, (if A i ω = A k ω then learningRateWeight (qLearningRate H)
      (pullCount A (A k ω) k ω) (pullCount A (A k ω) i ω + 1) * φ i else 0) ≤
      (1 + 1 / H) * ∑ i ∈ range K, φ i := by
  rw [sum_comm' (s' := fun i ↦ Ico (i + 1) K) (t' := range K) fun k i ↦ by
    simp only [mem_range, mem_Ico]; omega, mul_sum]
  refine sum_le_sum fun i hi ↦ ?_
  -- the visits of `a = A i` after the round `i` see distinct numbers `t ≥ n` of previous visits
  obtain ⟨a, ha⟩ : ∃ a, A i ω = a := ⟨_, rfl⟩
  set n := pullCount A a i ω + 1 with hn
  let g : ℕ → ℝ := fun t ↦ if n ≤ t then learningRateWeight (qLearningRate H) t n else 0
  have hg (t : ℕ) : 0 ≤ g t :=
    ite_nonneg (learningRateWeight_qLearningRate_nonneg hH.le _ _) le_rfl
  have h_le : ∑ k ∈ Ico (i + 1) K, (if A k ω = a then g (pullCount A a k ω) else 0) ≤
      1 + 1 / H := by
    calc _ ≤ ∑ k ∈ range K, (if A k ω = a then g (pullCount A a k ω) else 0) :=
          sum_le_sum_of_subset_of_nonneg (fun k hk ↦ mem_range.2 (mem_Ico.1 hk).2)
            fun k _ _ ↦ ite_nonneg (hg _) le_rfl
      _ = ∑ t ∈ range (pullCount A a K ω), g t := sum_range_ite_action_eq g a K ω
      _ ≤ ∑ t ∈ range (n + pullCount A a K ω), g t :=
          sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (by omega)) fun t _ _ ↦ hg t
      _ = ∑ t ∈ range (pullCount A a K ω), learningRateWeight (qLearningRate H) (n + t) n := by
          have h0 : ∑ t ∈ range n, g t = 0 :=
            sum_eq_zero fun t ht ↦ ite_eq_right_iff.2 fun h ↦ absurd (mem_range.1 ht) (by omega)
          rw [sum_range_add, h0, zero_add]
          exact sum_congr rfl fun t _ ↦ ite_eq_left_iff.2 fun h ↦ absurd (Nat.le_add_right n t) h
      _ ≤ 1 + 1 / H := sum_range_learningRateWeight_qLearningRate_le hH n _
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_right h_le (hφ i (mem_range.1 hi)))
  rw [sum_mul]
  refine sum_congr rfl fun k hk ↦ ?_
  by_cases hka : A k ω = a
  · have h_lt : n ≤ pullCount A a k ω := by
      rw [hn, ← ha, ← pullCount_action_eq_pullCount_add_one]
      exact pullCount_mono _ (mem_Ico.1 hk).1 ω
    simp only [ha, hka, ite_true, g, ite_eq_left h_lt]
    rw [hn]
  · simp [ha, hka, Ne.symm hka]

end Visits

section DecayingStep

/-- **The induction step of the `1 / T` rate of decaying steps** [BCN18]: stochastic
approximation with steps of order `1 / t` contracts its error by a factor `1 - 2 / u` at the step
with index `u`, up to a noise term `K / u²`, and an error of at most `κ / u` then stays below
`κ / (u + 1)`. Precisely, if `x ≤ κ / u` and `y ≤ (1 - 2 / u) x + K / u²` with `u ≥ 2` and
`0 ≤ K ≤ κ`, then `y ≤ κ / (u + 1)`. -/
theorem le_div_add_one_of_le_one_sub_two_div_mul_add {u κ K x y : ℝ} (hu : 2 ≤ u)
    (hK : K ≤ κ) (hκ : 0 ≤ κ) (hx : x ≤ κ / u) (hy : y ≤ (1 - 2 / u) * x + K / u ^ 2) :
    y ≤ κ / (u + 1) := by
  have hu0 : 0 < u := by linarith
  have hq0 : 0 ≤ 1 - 2 / u := by rw [sub_nonneg, div_le_one hu0]; linarith
  calc y ≤ (1 - 2 / u) * (κ / u) + κ / u ^ 2 :=
        hy.trans (add_le_add (mul_le_mul_of_nonneg_left hx hq0) (by gcongr))
    _ = (u - 1) * κ / u ^ 2 := by field_simp; ring
    _ ≤ κ / (u + 1) := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [mul_nonneg hκ (sq_nonneg u)]

end DecayingStep

end LMLExplore
