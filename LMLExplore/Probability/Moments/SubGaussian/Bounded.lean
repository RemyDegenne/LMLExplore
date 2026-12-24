/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import Mathlib.Probability.HasLaw
public import Mathlib.Probability.Moments.SubGaussian

/-!
# Sub-Gaussianity of bounded variables

By Hoeffding's lemma `ProbabilityTheory.hasSubgaussianMGF_of_mem_Icc`, a random variable with
values in `[a, b]` is `((b - a) / 2) ^ 2`-sub-Gaussian around its mean. We record the case
`[0, 1]`, with the constant `1 / 4`, which is the form used by the bandit algorithms for rewards
in `[0, 1]`.

Hoeffding's inequality for sums of independent sub-Gaussian variables
(`ProbabilityTheory.HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun`), applied to the variables
and to their negatives, gives its two-sided form: for independent `c i`-sub-Gaussian variables
`X i`, `i ∈ s`, and `t ≥ 0`, `P(t ≤ |∑ i ∈ s, X i|) ≤ 2 exp (-t² / (2 ∑ i ∈ s, c i))`. With
Hoeffding's lemma, it gives the two-sided Hoeffding inequality for bounded variables: for
independent variables `X i ∈ [l i, u i]`, `i ∈ s`, and `t ≥ 0`,
`P(t ≤ |∑ i ∈ s, (X i - E[X i])|) ≤ 2 exp (-2 t² / ∑ i ∈ s, (u i - l i)²)`. At a confidence level
`c > 0`, the sum of the centered variables exceeds `√(log (2 / c) (∑ i ∈ s, (u i - l i)²) / 2)` in
absolute value with probability at most `c`; for variables in a common interval `[l, u]`, their mean
exceeds `(u - l) √(log (2 / c) / (2 #s))` in absolute value with probability at most `c`. For
variables `f (Y i)` with the `Y i` of a common law `ν`, this bounds the weighted sums
`∑ i ∈ s, w i (f (Y i) - ∫ f dν)`, and for `s` nonempty the deviation of the empirical mean
`(∑ i ∈ s, f (Y i)) / #s` from `∫ f dν`.

## Main statements

* `LMLExplore.hasSubgaussianMGF_of_mem_Icc_zero_one`: a random variable with values in `[0, 1]`
  is `1 / 4`-sub-Gaussian around its mean.
* `LMLExplore.lintegral_ofReal_exp_neg_mul_sub_le_one`: for `X` in `[-L, L]` with nonnegative
  mean and `s ≥ 0`, `exp (-s X - s ^ 2 L ^ 2 / 2)` has mean at most `1`.
* `LMLExplore.measureReal_le_abs_sum_le_of_iIndepFun`: the two-sided Hoeffding inequality for
  independent sub-Gaussian variables.
* `LMLExplore.measureReal_le_abs_sum_sub_integral_le`: the two-sided Hoeffding inequality for
  independent bounded variables.
* `ProbabilityTheory.iIndepFun.measureReal_sqrt_lt_abs_sum_sub_integral_le`: the two-sided
  Hoeffding inequality for independent bounded variables, at a confidence level;
  `ProbabilityTheory.iIndepFun.measureReal_lt_abs_sum_sub_integral_div_le` is the case of a common
  interval `[l, u]`.
* `ProbabilityTheory.iIndepFun.measureReal_lt_abs_sum_mul_sub_integral_le`: the same inequality
  for a weighted sum of a bounded function of independent, identically distributed samples, and
  `ProbabilityTheory.iIndepFun.measureReal_lt_abs_sum_div_sub_integral_le` for its empirical mean.
-/

public section

open MeasureTheory ProbabilityTheory Finset
open Real (exp)
open scoped NNReal

namespace LMLExplore

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {X : Ω → ℝ}

/-- **Hoeffding's lemma on `[0, 1]`**: a random variable with values in `[0, 1]` is
`1 / 4`-sub-Gaussian around its mean. -/
lemma hasSubgaussianMGF_of_mem_Icc_zero_one (hm : AEMeasurable X μ)
    (hb : ∀ᵐ ω ∂μ, X ω ∈ Set.Icc (0 : ℝ) 1) :
    HasSubgaussianMGF (fun ω ↦ X ω - μ[X]) (1 / 4) μ := by
  have hσ : (‖(1 : ℝ) - 0‖₊ / 2) ^ 2 = 1 / 4 := by
    ext
    norm_num
  exact hσ ▸ hasSubgaussianMGF_of_mem_Icc hm hb

/-- **An exponential e-variable for a bounded variable of nonnegative mean**: if `X` takes its
values in `[-L, L]` and has a nonnegative mean, then for `s ≥ 0`,
`exp (-s X - s ^ 2 L ^ 2 / 2)` has mean at most `1`, by Hoeffding's lemma. -/
lemma lintegral_ofReal_exp_neg_mul_sub_le_one {L s : ℝ} (hm : AEMeasurable X μ)
    (hb : ∀ᵐ ω ∂μ, X ω ∈ Set.Icc (-L) L) (hmean : 0 ≤ μ[X]) (hs : 0 ≤ s) :
    ∫⁻ ω, ENNReal.ofReal (exp (-s * X ω - s ^ 2 * L ^ 2 / 2)) ∂μ ≤ 1 := by
  have h := hasSubgaussianMGF_of_mem_Icc hm hb
  have hc : (((‖L - -L‖₊ / 2) ^ 2 : ℝ≥0) : ℝ) = L ^ 2 := by
    push_cast
    rw [Real.norm_eq_abs, div_pow, sq_abs]
    ring
  have hmgf := h.mgf_le (-s)
  rw [hc] at hmgf
  have heq : (fun ω ↦ exp (-s * X ω - s ^ 2 * L ^ 2 / 2)) =
      fun ω ↦ exp (-s * μ[X] - s ^ 2 * L ^ 2 / 2) * exp (-s * (X ω - μ[X])) := by
    ext ω
    rw [← Real.exp_add]
    ring_nf
  rw [← ofReal_integral_eq_lintegral_ofReal
      (by rw [heq]; exact (h.integrable_exp_mul _).const_mul _)
      (.of_forall fun _ ↦ (Real.exp_pos _).le), ENNReal.ofReal_le_one, heq, integral_const_mul]
  calc exp (-s * μ[X] - s ^ 2 * L ^ 2 / 2) * ∫ ω, exp (-s * (X ω - μ[X])) ∂μ
      ≤ exp (-s * μ[X] - s ^ 2 * L ^ 2 / 2) * exp (L ^ 2 * (-s) ^ 2 / 2) := by
        gcongr
        exact hmgf
    _ = exp (-s * μ[X]) := by
        rw [← Real.exp_add]
        ring_nf
    _ ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)

/-- **Hoeffding's inequality** for sub-Gaussian variables, two-sided: if the `X i`, `i ∈ s`, are
independent and `c i`-sub-Gaussian, then for `t ≥ 0`,
`P(t ≤ |∑ i ∈ s, X i|) ≤ 2 exp (-t² / (2 ∑ i ∈ s, c i))`. -/
theorem measureReal_le_abs_sum_le_of_iIndepFun {ι : Type*} {X : ι → Ω → ℝ}
    (h_indep : iIndepFun X μ) {c : ι → ℝ≥0} {s : Finset ι}
    (h_subG : ∀ i ∈ s, HasSubgaussianMGF (X i) (c i) μ) {t : ℝ} (ht : 0 ≤ t) :
    μ.real {ω | t ≤ |∑ i ∈ s, X i ω|} ≤ 2 * exp (-t ^ 2 / (2 * ∑ i ∈ s, c i)) := by
  -- the upper tail of the `X i` and the upper tail of their negatives
  have h_upper := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun h_indep h_subG ht
  have h_lower := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun
    (h_indep.comp (g := fun _ (y : ℝ) ↦ -y) fun _ ↦ measurable_neg)
    (fun i hi ↦ (h_subG i hi).neg) ht
  -- a union bound over the two tails
  refine le_trans (measureReal_mono ?_) ((measureReal_union_le _ _).trans
    ((add_le_add h_upper h_lower).trans_eq (two_mul _).symm))
  intro ω (hω : t ≤ _)
  rcases le_abs.1 hω with h | h
  · exact Or.inl h
  · exact Or.inr (by simpa [Function.comp_def, sum_neg_distrib] using h)

/-- **Hoeffding's inequality**, two-sided: if the `X i`, `i ∈ s`, are independent with values in
`[l i, u i]`, then for `t ≥ 0` their centered sum satisfies
`P(t ≤ |∑ i ∈ s, (X i - E[X i])|) ≤ 2 exp (-2 t² / ∑ i ∈ s, (u i - l i)²)`. -/
theorem measureReal_le_abs_sum_sub_integral_le {ι : Type*} {X : ι → Ω → ℝ}
    (h_indep : iIndepFun X μ) {s : Finset ι} (hXm : ∀ i ∈ s, AEMeasurable (X i) μ)
    {l u : ι → ℝ} (hX : ∀ i ∈ s, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (l i) (u i)) {t : ℝ} (ht : 0 ≤ t) :
    μ.real {ω | t ≤ |∑ i ∈ s, (X i ω - μ[X i])|} ≤
      2 * exp (-(2 * t ^ 2 / ∑ i ∈ s, (u i - l i) ^ 2)) := by
  -- the centered variables are independent and `((u i - l i) / 2) ^ 2`-sub-Gaussian, by
  -- Hoeffding's lemma
  have h := measureReal_le_abs_sum_le_of_iIndepFun
    (h_indep.comp (g := fun i (y : ℝ) ↦ y - ∫ ω, X i ω ∂μ) fun _ ↦ measurable_sub_const _)
    (fun i hi ↦ hasSubgaussianMGF_of_mem_Icc (hXm i hi) (hX i hi)) ht
  refine h.trans_eq ?_
  congr 2
  push_cast
  simp only [Real.norm_eq_abs, div_pow, sq_abs, ← sum_div]
  ring

end LMLExplore

namespace ProbabilityTheory.iIndepFun

open Real (log sqrt)

variable {Ω ι : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} {X : ι → Ω → ℝ} {s : Finset ι}
  {l u c : ℝ}

/-- **Hoeffding's inequality at a confidence level**: if the `X i` are independent and the `X i`,
`i ∈ s`, have values in `[l i, u i]`, then for `c > 0` the sum `∑ i ∈ s, (X i - E[X i])` of their
centered values exceeds `√(log (2 / c) (∑ i ∈ s, (u i - l i)²) / 2)` in absolute value with
probability at most `c`. -/
theorem measureReal_sqrt_lt_abs_sum_sub_integral_le (h_indep : iIndepFun X μ)
    (hXm : ∀ i ∈ s, AEMeasurable (X i) μ) {l u : ι → ℝ}
    (hX : ∀ i ∈ s, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (l i) (u i)) (hc : 0 < c) :
    μ.real {ω | √(log (2 / c) * (∑ i ∈ s, (u i - l i) ^ 2) / 2) <
      |∑ i ∈ s, (X i ω - μ[X i])|} ≤ c := by
  have : IsProbabilityMeasure μ := h_indep.isProbabilityMeasure
  rcases le_or_gt 1 c with hc1 | hc1
  · exact measureReal_le_one.trans hc1
  have hlog : 0 ≤ log (2 / c) := Real.log_nonneg (by rw [le_div_iff₀ hc]; linarith)
  have hD : 0 ≤ ∑ i ∈ s, (u i - l i) ^ 2 := sum_nonneg fun i _ ↦ sq_nonneg _
  rcases hD.lt_or_eq with hD | hD
  · -- the radius is chosen such that the exponent of Hoeffding's inequality is `log (2 / c)`
    refine (measureReal_mono fun ω hω ↦ (Set.mem_ofPred.1 hω).le).trans
      ((LMLExplore.measureReal_le_abs_sum_sub_integral_le h_indep hXm hX
        (Real.sqrt_nonneg _)).trans_eq ?_)
    rw [Real.sq_sqrt (by positivity), mul_div_cancel₀ _ two_ne_zero, mul_div_cancel_right₀ _ hD.ne',
      Real.exp_neg, Real.exp_log (by positivity)]
    field_simp
  · -- if all the intervals are points, each `X i` is almost surely equal to its mean
    have hlu (i : ι) (hi : i ∈ s) : u i = l i := by
      simpa [sub_eq_zero] using (sum_eq_zero_iff_of_nonneg fun i _ ↦ sq_nonneg _).1 hD.symm i hi
    have h_ae (i : ι) (hi : i ∈ s) : X i =ᵐ[μ] fun _ ↦ l i := by
      filter_upwards [hX i hi] with ω hω
      exact le_antisymm (hω.2.trans_eq (hlu i hi)) hω.1
    have h_null : μ {ω | √(log (2 / c) * (∑ i ∈ s, (u i - l i) ^ 2) / 2) <
        |∑ i ∈ s, (X i ω - μ[X i])|} = 0 := by
      refine measure_eq_zero_iff_ae_notMem.2 ?_
      filter_upwards [(Filter.eventually_all_finset s).2 h_ae] with ω hω
      have h_sum : ∑ i ∈ s, (X i ω - μ[X i]) = 0 :=
        sum_eq_zero fun i hi ↦ by rw [hω i hi, integral_congr_ae (h_ae i hi)]; simp
      rw [h_sum, abs_zero, not_lt]
      exact Real.sqrt_nonneg _
    rw [measureReal_def, h_null, ENNReal.toReal_zero]
    exact hc.le

/-- **Hoeffding's inequality at a confidence level, for a common interval**: if the `X i` are
independent, the `X i`, `i ∈ s`, have values in `[l, u]`, then for `c > 0` the mean
`(∑ i ∈ s, (X i - E[X i])) / #s` of their centered values exceeds
`(u - l) √(log (2 / c) / (2 #s))` in absolute value with probability at most `c`. -/
theorem measureReal_lt_abs_sum_sub_integral_div_le (h_indep : iIndepFun X μ)
    (hXm : ∀ i ∈ s, AEMeasurable (X i) μ) (hX : ∀ i ∈ s, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc l u)
    (hc : 0 < c) :
    μ.real {ω | (u - l) * √(log (2 / c) / (2 * #s)) <
      |(∑ i ∈ s, (X i ω - μ[X i])) / #s|} ≤ c := by
  have : IsProbabilityMeasure μ := h_indep.isProbabilityMeasure
  -- for `s = ∅`, the event is `0 < 0`
  rcases s.eq_empty_or_nonempty with rfl | ⟨j, hj⟩
  · simp [hc.le]
  have hn : (0 : ℝ) < #s := by exact_mod_cast card_pos.2 ⟨j, hj⟩
  have hlu : l ≤ u := by
    obtain ⟨ω, hω⟩ := (hX j hj).exists
    exact hω.1.trans hω.2
  refine (measureReal_mono fun ω hω ↦ ?_).trans
    (h_indep.measureReal_sqrt_lt_abs_sum_sub_integral_le hXm hX hc)
  rw [Set.mem_ofPred_eq, abs_div, abs_of_pos hn, lt_div_iff₀ hn] at hω
  refine lt_of_eq_of_lt ?_ hω
  rw [sum_const, nsmul_eq_mul, show log (2 / c) * (#s * (u - l) ^ 2) / 2 =
    ((u - l) * #s) ^ 2 * (log (2 / c) / (2 * #s)) by field_simp,
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg (sub_nonneg.2 hlu) hn.le)]
  ring

/-- **Hoeffding's inequality at a confidence level, for weighted samples**: if the `Y i` are
independent, the `Y i`, `i ∈ s`, have law `ν`, and `f` is a measurable function with values in
`[l, u]` `ν`-almost everywhere, then for weights `w i` and `c > 0` the weighted sum
`∑ i ∈ s, w i (f (Y i) - ∫ f dν)` exceeds `(u - l) √(log (2 / c) (∑ i ∈ s, (w i)²) / 2)` in absolute
value with probability at most `c`. -/
theorem measureReal_lt_abs_sum_mul_sub_integral_le {β : Type*} {mβ : MeasurableSpace β}
    {ν : Measure β} {Y : ι → Ω → β} (h_indep : iIndepFun Y μ) (hY : ∀ i ∈ s, HasLaw (Y i) ν μ)
    {f : β → ℝ} (hf : Measurable f) (hfb : ∀ᵐ y ∂ν, f y ∈ Set.Icc l u) (w : ι → ℝ) (hc : 0 < c) :
    μ.real {ω | (u - l) * √(log (2 / c) * (∑ i ∈ s, w i ^ 2) / 2) <
      |∑ i ∈ s, w i * (f (Y i ω) - ∫ y, f y ∂ν)|} ≤ c := by
  have : IsProbabilityMeasure μ := h_indep.isProbabilityMeasure
  -- for `s = ∅`, the event is `0 < 0`
  rcases s.eq_empty_or_nonempty with rfl | ⟨j, hj⟩
  · simp [hc.le]
  have hfY (i : ι) (hi : i ∈ s) : ∀ᵐ ω ∂μ, f (Y i ω) ∈ Set.Icc l u :=
    ae_of_ae_map (hY i hi).aemeasurable (by rwa [(hY i hi).map_eq])
  have hlu : l ≤ u := by
    obtain ⟨ω, hω⟩ := (hfY j hj).exists
    exact hω.1.trans hω.2
  -- `w i f (Y i)` lies in the interval of center `w i (l + u) / 2` and of width `|w i| (u - l)`
  have h := (h_indep.comp (fun i y ↦ w i * f y)
      fun i ↦ hf.const_mul (w i)).measureReal_sqrt_lt_abs_sum_sub_integral_le (s := s)
    (l := fun i ↦ w i * ((l + u) / 2) - |w i| * ((u - l) / 2))
    (u := fun i ↦ w i * ((l + u) / 2) + |w i| * ((u - l) / 2))
    (fun i hi ↦ (hf.const_mul (w i)).comp_aemeasurable (hY i hi).aemeasurable) (fun i hi ↦ by
      filter_upwards [hfY i hi] with ω hω
      have h_mid : |f (Y i ω) - (l + u) / 2| ≤ (u - l) / 2 :=
        abs_le.2 ⟨by linarith [hω.1], by linarith [hω.2]⟩
      have h := abs_le.1 ((abs_mul (w i) _).trans_le
        (mul_le_mul_of_nonneg_left h_mid (abs_nonneg (w i))))
      rw [mul_sub] at h
      rw [Function.comp_apply]
      exact ⟨by linarith [h.1], by linarith [h.2]⟩) hc
  convert h using 5 with ω
  · rw [← Real.sqrt_sq (sub_nonneg.2 hlu), ← Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq (sub_nonneg.2 hlu)]
    simp only [show ∀ x y : ℝ, x + y - (x - y) = 2 * y by intros; ring, mul_pow, sq_abs, div_pow,
      ← mul_sum, ← sum_mul]
    ring_nf
  · refine congrArg abs (sum_congr rfl fun i hi ↦ ?_)
    simp only [Function.comp_apply]
    rw [integral_const_mul, ← (hY i hi).integral_comp hf.aestronglyMeasurable, mul_sub]
    simp only [Function.comp_apply]

/-- **Hoeffding's inequality at a confidence level, for identically distributed samples**: if the
`Y i` are independent, the `Y i`, `i ∈ s`, have law `ν`, `s` is nonempty and `f` is a measurable
function with values in `[l, u]` `ν`-almost everywhere, then for `c > 0` the empirical mean
`(∑ i ∈ s, f (Y i)) / #s` deviates from `∫ f dν` by more than `(u - l) √(log (2 / c) / (2 #s))`
with probability at most `c`. -/
theorem measureReal_lt_abs_sum_div_sub_integral_le {β : Type*} {mβ : MeasurableSpace β}
    {ν : Measure β} {Y : ι → Ω → β} (h_indep : iIndepFun Y μ) (hY : ∀ i ∈ s, HasLaw (Y i) ν μ)
    {f : β → ℝ} (hf : Measurable f) (hfb : ∀ᵐ y ∂ν, f y ∈ Set.Icc l u) (hs : s.Nonempty)
    (hc : 0 < c) :
    μ.real {ω | (u - l) * √(log (2 / c) / (2 * #s)) <
      |(∑ i ∈ s, f (Y i ω)) / #s - ∫ y, f y ∂ν|} ≤ c := by
  have hn : (#s : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  -- the weights `1 / #s`
  convert h_indep.measureReal_lt_abs_sum_mul_sub_integral_le hY hf hfb (fun _ ↦ (#s : ℝ)⁻¹) hc
    using 6 with ω
  · rw [sum_const, nsmul_eq_mul]
    field_simp
  · rw [← mul_sum, sum_sub_distrib, sum_const, nsmul_eq_mul]
    field_simp

end ProbabilityTheory.iIndepFun
