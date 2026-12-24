/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import LeanMachineLearning.SequentialLearning.Deterministic
public import LMLExplore.MarkovDecisionProcess.Episodic.Optimism
public import LMLExplore.ReinforcementLearning.EmpiricalTransitions
public import LMLExplore.ReinforcementLearning.Episodic.Regret

import LMLExplore.Analysis.Convex.Integral
import LMLExplore.Analysis.SpecialFunctions.Exp
import LMLExplore.MeasureTheory.Measure.TotalVariation.Basic
import LMLExplore.Probability.Moments.Variance
import LMLExplore.ReinforcementLearning.Episodic.Visit.Count
import LMLExplore.ReinforcementLearning.Episodic.Visit.Stream
import LMLExplore.SequentialLearning.Algorithm
import LMLExplore.SequentialLearning.FiniteActions

/-!
# The UCBVI algorithm

A learner plays `K` episodes of an episodic MDP `M` with `S` states, `A` actions, horizon `H` and
rewards in `[0, 1]`, whose mean rewards are known and whose transitions are not. Before the episode
`k`, let `N^k_h (s, a)` be the number of previous episodes whose step `h` visits `(s, a)`, and let
`P̂^k_h (s, a)` be the empirical law of the states that follow these visits. **UCBVI** (upper
confidence bound value iteration) plays in the episode `k` the greedy policy of the optimistic value
iteration in the empirical MDP `P̂^k`, with the bonus

`b^k_h (s, a) = 2 H √(L / max(1, N^k_h (s, a)))`

and action values clipped at `H`.

Its expected regret is of order `H² S √(A K L)`, and also, by a refined analysis, of order
`H² √(S A K L) + H³ S² A L log K`: the leading term of the second bound is smaller by a factor `√S`.
Both analyses have three steps.

* **Confidence event.** With probability at least `1 - 2 S A H K exp (-L)`, before every episode
  `k < K`, for all visited `(h, s, a)`, the empirical kernel `P̂^k_h (s, a)` is close to
  `P_h (s, a)` on the optimal value `V*_{h+1}`, by Hoeffding's inequality, and in a second sense: in
  total variation for the first bound, and in the probability of every next state, by Bernstein's
  inequality, for the second.
* **Regret of an episode.** On this event the bonus dominates the error of the empirical MDP on the
  optimal values, so that the values `V̂` of the algorithm are optimistic. The regret of the episode
  `k` is then controlled by the errors of `P̂^k_h` on `V̂_{h+1}`, integrated against the occupancy
  measures `d^{π_k}_h` of the policy played.
  - The distance in total variation bounds these errors by a multiple of the range `H` of `V̂`, and
    the regret by `∑_h ∫ 3 H √(S L) max(1, N^k_h)^{-1/2} dd^{π_k}_h`.
  - In the refined analysis, the error on `V*_{h+1}` is at most a multiple of the bonus, without the
    factor `√S`, and the error on `V̂_{h+1} - V*_{h+1}` is at most
    `H⁻¹ ∫ (V̂_{h+1} - V*_{h+1}) dP_h`, up to a term of order `H² S L / max(1, N^k_h)`. The integral
    multiplies the regret of the later steps by `1 + 1 / H` at each step, hence by at most `e` over
    an episode.
* **Sum over the episodes.** The pigeonhole principle bounds the expected sum of these integrals.

## Main definitions

* `LMLExplore.ReinforcementLearning.ucbviBonus L π τ k ω`: the bonus before the episode `k`.
* `LMLExplore.ReinforcementLearning.ucbviPolicy r L π τ k ω`: the policy of the episode `k`.
* `LMLExplore.ReinforcementLearning.ucbvi r H L`: the algorithm UCBVI, for the mean rewards `r`,
  the horizon `H` and the bonus parameter `L`.

## Main statements

* `LMLExplore.ReinforcementLearning.expectedRegret_ucbvi_le_add_exp`: for `1 ≤ L`, the expected
  regret of UCBVI is at most `9 H² S √(A K L) + 2 S A H² K² exp (-L)`.
* `LMLExplore.ReinforcementLearning.expectedRegret_ucbvi_le`: for `L = log (S A H² K²)`, the
  expected regret of UCBVI is at most `9 H² S √(A K L) + 2`.
* `LMLExplore.ReinforcementLearning.expectedRegret_ucbvi_le_sqrt_add_log_add_exp`: for `2 ≤ L`, the
  expected regret of UCBVI is at most
  `e (8 H² √(S A K L) + H³ S² A (2 + log K) (L + log (2 S))) + 2 S A H² K² exp (-L)`.
* `LMLExplore.ReinforcementLearning.expectedRegret_ucbvi_le_sqrt_add_log`: for
  `L = log (S A H² K²)`, the expected regret of UCBVI is at most
  `8 e H² √(S A K L) + 2 e H³ S² A (2 + log K) L + 2`.

## Implementation notes

[AJKS, Theorem 7.1] is the bound `expectedRegret_ucbvi_le` with the constant `10` instead of `9`.
The end of the source's proof of Lemma 7.5 drops a factor `2`, so that the argument given there
proves the constant `20`. The constant `9` comes from the bound
`|∫ f dμ - ∫ f dν| ≤ (H / 2) ‖μ - ν‖₁` for `f` with values in `[0, H]`, where the source has the
factor `H`.

[AJKS, Theorem 7.6] is the bound `expectedRegret_ucbvi_le_sqrt_add_log` without the term `2`, which
comes from the failure of the confidence event, and with `log K` instead of `2 + log K` for the sum
of the inverse counts.

The transitions of the empirical MDP at unvisited pairs are uniform. The confidence event does not
constrain them: for `N^k_h (s, a) = 0`, the bonus `2 H √L` exceeds the range `H` of the values.

## References

* [AJKS] A. Agarwal, N. Jiang, S. M. Kakade and W. Sun, *Reinforcement Learning: Theory and
  Algorithms*, version of 31 January 2022, Chapter 7.
-/

public section

open MeasureTheory ProbabilityTheory Learning Learning.MDP.Episodic Finset

namespace LMLExplore.ReinforcementLearning

variable {𝓢 𝓐 Ω : Type*} {H : ℕ}

/-! ### The algorithm -/

section Bonus

variable [DecidableEq 𝓢] [DecidableEq 𝓐] {L : ℝ} {π : ℕ → Ω → Policy 𝓢 𝓐 H}
  {τ : ℕ → Ω → Fin (H + 1) → 𝓢} {k : ℕ} {ω : Ω}

/-- The bonus `2 H √(L / max(1, N^k_h (s, a)))` of UCBVI before the episode `k`, for the policies
`π i` and the state sequences `τ i` of the episodes `i`, where `N^k_h (s, a)` is the number of
episodes `i < k` whose step `h` visits `(s, a)`. It is zero for `h ≥ H`. -/
noncomputable def ucbviBonus (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H) (τ : ℕ → Ω → Fin (H + 1) → 𝓢)
    (k : ℕ) (ω : Ω) (h : ℕ) (s : 𝓢) (a : 𝓐) : ℝ :=
  if hh : h < H then
    2 * H * √(L / max 1 (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) ⟨h, hh⟩) (s, a) k ω : ℝ))
  else 0

/-- The bonus at a step before the horizon. -/
lemma ucbviBonus_fin (h : Fin H) (s : 𝓢) (a : 𝓐) :
    ucbviBonus L π τ k ω h s a =
      2 * H * √(L / max 1 (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω : ℝ)) := by
  simp [ucbviBonus]

/-- From the horizon on, the bonus is zero. -/
lemma ucbviBonus_of_le {h : ℕ} (hh : H ≤ h) (s : 𝓢) (a : 𝓐) : ucbviBonus L π τ k ω h s a = 0 := by
  simp [ucbviBonus, not_lt.2 hh]

/-- The bonus lies in `[0, 2 H √L]`. -/
lemma ucbviBonus_mem_Icc (h : ℕ) (s : 𝓢) (a : 𝓐) :
    ucbviBonus L π τ k ω h s a ∈ Set.Icc 0 (2 * H * √L) := by
  rcases lt_or_ge h H with hh | hh
  · rw [ucbviBonus_fin ⟨h, hh⟩]
    refine ⟨by positivity, ?_⟩
    rw [Real.sqrt_div' _ (by positivity)]
    gcongr
    exact div_le_self (Real.sqrt_nonneg _) (Real.one_le_sqrt.2 (le_max_left _ _))
  · rw [ucbviBonus_of_le hh]
    exact ⟨le_rfl, by positivity⟩

/-- The bonus before the episode `k` only depends on the episodes before `k`, possibly of another
process. -/
lemma ucbviBonus_congr {Ω' : Type*} {π' : ℕ → Ω' → Policy 𝓢 𝓐 H} {τ' : ℕ → Ω' → Fin (H + 1) → 𝓢}
    {ω' : Ω'} (hπ : ∀ i < k, π i ω = π' i ω') (hτ : ∀ i < k, τ i ω = τ' i ω') :
    ucbviBonus L π τ k ω = ucbviBonus L π' τ' k ω' := by
  funext h s a
  rcases lt_or_ge h H with hh | hh
  · rw [ucbviBonus_fin ⟨h, hh⟩, ucbviBonus_fin ⟨h, hh⟩,
      pullCount_congr_of_forall_lt (A' := fun i ω ↦ stepPair (π' i ω) (τ' i ω) ⟨h, hh⟩)
        fun i hi ↦ by rw [hπ i hi, hτ i hi]]
  · rw [ucbviBonus_of_le hh, ucbviBonus_of_le hh]

end Bonus

section Algorithm

variable [Finite 𝓢] [Fintype 𝓐] [Nonempty 𝓢] [Nonempty 𝓐] [DecidableEq 𝓢] [DecidableEq 𝓐]
  {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐} [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐]

/-- The policy of UCBVI in the episode `k`, for the mean rewards `r`, the bonus parameter `L`, and
the policies `π i` and state sequences `τ i` of the episodes `i`: the optimistic policy of the
empirical MDP before the episode `k`, with the bonus `ucbviBonus L π τ k ω`. -/
noncomputable def ucbviPolicy (r : ℕ → 𝓢 → 𝓐 → ℝ) (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H)
    (τ : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) : Policy 𝓢 𝓐 H :=
  (empiricalMDP r π τ k ω).optimisticPolicy H (ucbviBonus L π τ k ω)

lemma ucbviPolicy_def (r : ℕ → 𝓢 → 𝓐 → ℝ) (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H)
    (τ : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) :
    ucbviPolicy r L π τ k ω =
      (empiricalMDP r π τ k ω).optimisticPolicy H (ucbviBonus L π τ k ω) :=
  (rfl)

/-- The policy of UCBVI in the episode `k` only depends on the episodes before `k`, possibly of
another process. -/
lemma ucbviPolicy_congr {r : ℕ → 𝓢 → 𝓐 → ℝ} {L : ℝ} {π : ℕ → Ω → Policy 𝓢 𝓐 H}
    {τ : ℕ → Ω → Fin (H + 1) → 𝓢} {k : ℕ} {ω : Ω} {Ω' : Type*} {π' : ℕ → Ω' → Policy 𝓢 𝓐 H}
    {τ' : ℕ → Ω' → Fin (H + 1) → 𝓢} {ω' : Ω'} (hπ : ∀ i < k, π i ω = π' i ω')
    (hτ : ∀ i < k, τ i ω = τ' i ω') : ucbviPolicy r L π τ k ω = ucbviPolicy r L π' τ' k ω' := by
  rw [ucbviPolicy_def, ucbviPolicy_def, empiricalMDP_congr r hπ hτ, ucbviBonus_congr hπ hτ]

/-- The algorithm **UCBVI** for the mean rewards `r`, the horizon `H` and the bonus parameter `L`:
in every episode, it plays the policy `ucbviPolicy r L` of the policies and of the state sequences
of the previous episodes. -/
noncomputable def ucbvi (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) :
    Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) :=
  Algorithm.deterministic
    (fun k x ↦
      ucbviPolicy r L (fun i x ↦ Hist.actionSeq x i) (fun i x ↦ Hist.feedbackSeq x i) k x.1)
    fun _ ↦ measurable_of_countable _

/-- UCBVI is the deterministic algorithm that plays `ucbviPolicy r L`. -/
lemma ucbvi_eq_deterministic (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) :
    ucbvi r H L = Algorithm.deterministic
      (fun k x ↦
        ucbviPolicy r L (fun i x ↦ Hist.actionSeq x i) (fun i x ↦ Hist.feedbackSeq x i) k x.1)
      fun _ ↦ measurable_of_countable _ :=
  (rfl)

instance (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) : (ucbvi r H L).IsDeterministic :=
  inferInstanceAs (Algorithm.deterministic _ _).IsDeterministic

/-- In a run of UCBVI against any environment, almost surely, the policy of every episode is
`ucbviPolicy r L` of the policies and of the state sequences of the previous episodes. -/
lemma ae_forall_eq_ucbviPolicy {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsFiniteMeasure P]
    {O : ℕ → Ω → Unit} {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢}
    {r : ℕ → 𝓢 → 𝓐 → ℝ} {L : ℝ}
    {env : Environment Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y (ucbvi r H L) env P) :
    ∀ᵐ ω ∂P, ∀ k, X k ω = ucbviPolicy r L X Y k ω := by
  rw [ucbvi_eq_deterministic] at hr
  filter_upwards [hr.action_ae_all_eq_deterministic] with ω hω k
  exact (hω k).trans (ucbviPolicy_congr (fun i hi ↦ actionSeq_history_of_lt O X Y hi ω)
    fun i hi ↦ feedbackSeq_history_of_lt O X Y hi ω)

end Algorithm

/-! ### The confidence event -/

section Regret

variable [Fintype 𝓢] [Fintype 𝓐] [Nonempty 𝓢] [Nonempty 𝓐] [DecidableEq 𝓢] [DecidableEq 𝓐]
  {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐} [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐] {mΩ : MeasurableSpace Ω} {P : Measure Ω} {O : ℕ → Ω → Unit}
  {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢} {L : ℝ} {M : EpisodicMDP 𝓢 𝓐}

/-- The confidence event of UCBVI before the episode `k`: at every pair `p` that the step `h` of
`N ≠ 0` previous episodes visits, the empirical kernel is close to `M.trans h p` on the optimal
values, and it satisfies the additional deviation bound `D h p N`. -/
private def IsConfident (M : EpisodicMDP 𝓢 𝓐) (L : ℝ)
    (D : Fin H → 𝓢 × 𝓐 → ℕ → Measure 𝓢 → Prop) (X : ℕ → Ω → Policy 𝓢 𝓐 H)
    (Y : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) : Prop :=
  ∀ (h : Fin H) (p : 𝓢 × 𝓐), pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 →
    |∫ s, M.optValue H (h + 1) s ∂(M.trans h p) -
        ∫ s, M.optValue H (h + 1) s ∂(stepEmpTrans X Y h k ω p)| ≤
      H * √((Real.log 2 + L) / (2 * pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)) ∧
    D h p (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) (stepEmpTrans X Y h k ω p)

/-- The deviation bound in total variation for the empirical law `ν` of `N` next states of `p` at
the step `h`. -/
private def IsTVClose (M : EpisodicMDP 𝓢 𝓐) (L : ℝ) (h : Fin H) (p : 𝓢 × 𝓐) (N : ℕ)
    (ν : Measure 𝓢) : Prop :=
  tvDist (M.trans h p) ν ≤ √(2 * (L + Fintype.card 𝓢 * Real.log 2) / N)

/-- The Bernstein deviation bounds for the masses of all the states under the empirical law `ν` of
`N` next states of `p` at the step `h`. -/
private def IsEntrywiseClose (M : EpisodicMDP 𝓢 𝓐) (x : ℝ) (h : Fin H) (p : 𝓢 × 𝓐) (N : ℕ)
    (ν : Measure 𝓢) : Prop :=
  ∀ s, |(M.trans h p).real {s} - ν.real {s}| ≤
    √(2 * (M.trans h p).real {s} * x / N) + x / (3 * N)

variable {D : Fin H → 𝓢 × 𝓐 → ℕ → Measure 𝓢 → Prop}

/-- In a run of any algorithm, if the deviation bound `D h p` fails before some episode `k < K` with
probability at most `K exp (-L)` for every step `h` and every pair `p`, then the confidence event of
UCBVI fails before some episode `k < K` with probability at most `2 S A H K exp (-L)`. -/
private lemma measureReal_not_isConfident_le [IsProbabilityMeasure P] {μ : Measure 𝓢}
    [IsProbabilityMeasure μ] (hM : M.RewardsIn (Set.Icc 0 1))
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) {K : ℕ}
    (hD : ∀ (h : Fin H) (p : 𝓢 × 𝓐),
      P.real {ω | ∃ k < K, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
        ¬ D h p (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
          (stepEmpTrans X Y h k ω p)} ≤ K * Real.exp (-L)) :
    P.real {ω | ∃ k < K, ¬ IsConfident M L D X Y k ω} ≤
      2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H * K * Real.exp (-L) := by
  have hδ := Real.exp_pos (-L)
  have hlog2 : Real.log (2 / Real.exp (-L)) = Real.log 2 + L := by
    rw [Real.log_div two_ne_zero hδ.ne', Real.log_exp, sub_neg_eq_add]
  -- the confidence event fails at a step and a pair, for one of its two inequalities
  have h1 (q : Fin H × (𝓢 × 𝓐)) :=
    EpisodicMDP.measureReal_exists_lt_sqrt_lt_abs_integral_sub_stepEmpTrans_statesEnv_le
      hr q.1 q.2 K (EpisodicMDP.optValue_mem_Icc_zero_horizon (H := H) hM (q.1 + 1)) hδ
  simp only [hlog2, sub_zero] at h1
  refine (measureReal_mono (fun ω hω ↦ ?_) (measure_ne_top _ _)).trans <|
    (measureReal_iUnion_fintype_le _).trans <| (sum_le_sum fun q _ ↦
      (measureReal_union_le _ _).trans (add_le_add (h1 q) (hD q.1 q.2))).trans_eq ?_
  · obtain ⟨k, hk, hω⟩ := hω
    simp only [IsConfident, not_forall, not_and_or, not_le] at hω
    obtain ⟨h, p, hN, hω⟩ := hω
    exact Set.mem_iUnion.2 ⟨(h, p), hω.imp (fun h' ↦ ⟨k, hk, hN, h'⟩) fun h' ↦ ⟨k, hk, hN, h'⟩⟩
  · simp only [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring

/-- The confidence event in total variation fails with probability at most
`2 S A H K exp (-L)`. -/
private lemma measureReal_not_isConfident_isTVClose_le [IsProbabilityMeasure P] {μ : Measure 𝓢}
    [IsProbabilityMeasure μ] (hM : M.RewardsIn (Set.Icc 0 1))
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (K : ℕ) :
    P.real {ω | ∃ k < K, ¬ IsConfident M L (IsTVClose M L) X Y k ω} ≤
      2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H * K * Real.exp (-L) := by
  refine measureReal_not_isConfident_le hM hr fun h p ↦ ?_
  have hlog1 : Real.log (1 / Real.exp (-L)) = L := by simp
  have h2 := EpisodicMDP.measureReal_exists_lt_sqrt_le_tvDist_stepEmpTrans_statesEnv_le hr h p K
    (Real.exp_pos (-L))
  simp only [hlog1, Nat.card_eq_fintype_card] at h2
  refine (measureReal_mono (fun ω ↦ ?_) (measure_ne_top _ _)).trans h2
  rintro ⟨k, hk, hN, hD⟩
  exact ⟨k, hk, hN, (not_le.1 hD).le⟩

open EpisodicMDP in
/-- The entrywise confidence event, at the level `L + log (2 S)` that makes room for a union bound
over the next states, fails with probability at most `2 S A H K exp (-L)`. -/
private lemma measureReal_not_isConfident_isEntrywiseClose_le [IsProbabilityMeasure P]
    {μ : Measure 𝓢} [IsProbabilityMeasure μ] (hM : M.RewardsIn (Set.Icc 0 1))
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (K : ℕ) :
    P.real {ω | ∃ k < K, ¬ IsConfident M L
        (IsEntrywiseClose M (L + Real.log (2 * Fintype.card 𝓢))) X Y k ω} ≤
      2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H * K * Real.exp (-L) := by
  refine measureReal_not_isConfident_le hM hr fun h p ↦ ?_
  have hS : (0 : ℝ) < 2 * Fintype.card 𝓢 := by have := Fintype.card_pos (α := 𝓢); positivity
  have h2 :=
    measureReal_exists_lt_sqrt_add_le_abs_measureReal_singleton_sub_stepEmpTrans_statesEnv_le
      hr h p K (L + Real.log (2 * Fintype.card 𝓢))
  have h_exp : 2 * Fintype.card 𝓢 * Real.exp (-(L + Real.log (2 * Fintype.card 𝓢))) =
      Real.exp (-L) := by
    rw [neg_add, Real.exp_add, Real.exp_neg (Real.log _), Real.exp_log hS]
    field_simp
  rw [Nat.card_eq_fintype_card, h_exp] at h2
  refine (measureReal_mono (fun ω ↦ ?_) (measure_ne_top _ _)).trans h2
  rintro ⟨k, hk, hN, hD⟩
  simp only [IsEntrywiseClose, not_forall, not_le] at hD
  exact ⟨k, hk, hN, hD.imp fun _ h' ↦ h'.le⟩

/-! ### The empirical kernels on the confidence event -/

omit [Fintype 𝓢] [Fintype 𝓐] [Nonempty 𝓐] in
/-- The error of the empirical kernel on a function with values in `[0, H]` is at most `H`. -/
private lemma abs_integral_sub_integral_stepEmpTrans_le [Finite 𝓢] [Countable 𝓐] (k : ℕ) (ω : Ω)
    (h : Fin H) (p : 𝓢 × 𝓐) {f : 𝓢 → ℝ} (hf : ∀ s, f s ∈ Set.Icc 0 (H : ℝ)) :
    |∫ s, f s ∂(M.trans h p) - ∫ s, f s ∂(stepEmpTrans X Y h k ω p)| ≤ H := by
  have hf_int (ν : Measure 𝓢) [IsProbabilityMeasure ν] := integral_mem_Icc_of_ae_mem_Icc (μ := ν)
    (measurable_of_countable f).aemeasurable (.of_forall hf)
  exact abs_sub_le_of_nonneg_of_le (hf_int _).1 (hf_int _).2 (hf_int _).1 (hf_int _).2

/-- On the confidence event, the error of the empirical kernel on the optimal values is at most
`θ H √(L / max(1, N^k_h))`, if `θ² L ≥ 1` and `2 θ² L ≥ log 2 + L`. -/
private lemma IsConfident.abs_integral_optValue_sub_le (hM : M.RewardsIn (Set.Icc 0 1)) {θ : ℝ}
    (hθ : 0 ≤ θ) (h1 : 1 ≤ θ ^ 2 * L) (h2 : Real.log 2 + L ≤ 2 * (θ ^ 2 * L)) {k : ℕ} {ω : Ω}
    (hω : IsConfident M L D X Y k ω) (h : Fin H) (p : 𝓢 × 𝓐) :
    |∫ s, M.optValue H (h + 1) s ∂(M.trans h p) -
        ∫ s, M.optValue H (h + 1) s ∂(stepEmpTrans X Y h k ω p)| ≤
      θ * (H * √(L / max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ))) := by
  set N := pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω with hN_def
  have h_sqrt (m : ℝ) : θ * (H * √(L / m)) = H * √(θ ^ 2 * L / m) := by
    rw [mul_div_assoc, Real.sqrt_mul (sq_nonneg θ), Real.sqrt_sq hθ]
    ring
  rw [h_sqrt]
  rcases eq_or_ne N 0 with hN | hN
  · -- at an unvisited pair, the error is at most the range of the values
    refine (abs_integral_sub_integral_stepEmpTrans_le k ω h p
      (EpisodicMDP.optValue_mem_Icc_zero_horizon (H := H) hM (h + 1))).trans ?_
    simpa [hN] using le_mul_of_one_le_right H.cast_nonneg (Real.one_le_sqrt.2 h1)
  · have hN' : (1 : ℝ) ≤ N := by exact_mod_cast Nat.one_le_iff_ne_zero.2 hN
    refine (hω h p hN).1.trans ?_
    rw [← hN_def, max_eq_right hN', ← div_div]
    gcongr
    linarith

/-- On the confidence event, the bonus dominates the error of the empirical MDP on the optimal
values. -/
private lemma IsConfident.integral_sub_integral_le_ucbviBonus (hM : M.RewardsIn (Set.Icc 0 1))
    (hL : 1 ≤ L) {k : ℕ} {ω : Ω} (hω : IsConfident M L D X Y k ω) (h : ℕ) (hh : h < H) (s : 𝓢)
    (a : 𝓐) :
    ∫ s', M.optValue H (h + 1) s' ∂(M.trans h (s, a)) -
      ∫ s', M.optValue H (h + 1) s' ∂((empiricalMDP M.meanReward X Y k ω).trans h (s, a)) ≤
        ucbviBonus L X Y k ω h s a := by
  have h_err := hω.abs_integral_optValue_sub_le hM zero_le_two (by linarith)
    (by linarith [Real.log_two_lt_d9]) ⟨h, hh⟩ (s, a)
  rw [ucbviBonus_fin ⟨h, hh⟩, empiricalMDP_trans (h := ⟨h, hh⟩), mul_assoc]
  exact (le_abs_self _).trans h_err

omit [Fintype 𝓢] [Fintype 𝓐] [Nonempty 𝓐] in
/-- The optimistic values of the empirical MDP lie in `[0, H]`. -/
private lemma optimisticValue_empiricalMDP_mem_Icc [Finite 𝓢] [Countable 𝓐]
    (hM : M.RewardsIn (Set.Icc 0 1)) (k : ℕ) (ω : Ω) (h : ℕ) (s : 𝓢) :
    (empiricalMDP M.meanReward X Y k ω).optimisticValue H (ucbviBonus L X Y k ω) h s ∈
      Set.Icc 0 (H : ℝ) :=
  EpisodicMDP.optimisticValue_mem_Icc
    (fun h s a ↦ by
      rw [meanReward_empiricalMDP]
      exact (EpisodicMDP.meanReward_mem_Icc hM h s a).1)
    (fun h s a ↦ (ucbviBonus_mem_Icc h s a).1) h s

/-! ### The regret of an episode, by the total variation distance -/

omit [Nonempty 𝓐] in
/-- On the confidence event, the total variation distance between the empirical kernel and the
transition kernel is at most `2 √(S L) max(1, N^k_h)^{-1/2}`. -/
private lemma IsConfident.tvDist_le (hL : 1 ≤ L) {k : ℕ} {ω : Ω}
    (hω : IsConfident M L (IsTVClose M L) X Y k ω) (h : Fin H) (p : 𝓢 × 𝓐) :
    tvDist (M.trans h p) (stepEmpTrans X Y h k ω p) ≤ 2 * √(Fintype.card 𝓢 * L) *
      (√(max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ)))⁻¹ := by
  have hS : (1 : ℝ) ≤ Fintype.card 𝓢 := by exact_mod_cast Fintype.card_pos (α := 𝓢)
  set N := pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω with hN_def
  rcases eq_or_ne N 0 with hN | hN
  · have h1 : 1 ≤ √(Fintype.card 𝓢 * L) := Real.one_le_sqrt.2 (one_le_mul_of_one_le_of_one_le hS hL)
    simp only [hN, Nat.cast_zero, zero_le_one, sup_of_le_left, Real.sqrt_one, inv_one, mul_one]
    linarith [tvDist_le_two (μ := M.trans h p) (ν := stepEmpTrans X Y h k ω p)]
  · have hN' : (1 : ℝ) ≤ N := by exact_mod_cast Nat.one_le_iff_ne_zero.2 hN
    refine (hω h p hN).2.trans ?_
    rw [← hN_def, max_eq_right hN', ← div_eq_mul_inv, Real.sqrt_div' _ (by positivity)]
    gcongr
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    nlinarith [Real.log_two_lt_d9]

/-- **Regret of an episode of UCBVI**: on the confidence event, the suboptimality of the policy of
the episode `k` is at most `∑_h ∫ 3 H √(S L) max(1, N^k_h)^{-1/2} dd_h`, with `d_h` its occupancy
measures. -/
private lemma IsConfident.integral_optValue_sub_integral_value_le {μ : Measure 𝓢}
    [IsProbabilityMeasure μ] (hM : M.RewardsIn (Set.Icc 0 1)) (hL : 1 ≤ L) {k : ℕ} {ω : Ω}
    (hω : IsConfident M L (IsTVClose M L) X Y k ω)
    (hX : X k ω = ucbviPolicy M.meanReward L X Y k ω) :
    ∫ s, M.optValue H 0 s ∂μ -
        ∫ s, M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) 0 s ∂μ ≤
      3 * H * √(Fintype.card 𝓢 * L) * ∑ h : Fin H, ∫ p, (√(max 1
          (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ)))⁻¹
        ∂(M.occupancy ((X k ω).toKernel fun _ ↦ measurable_of_countable _) μ h) := by
  have hb (h : ℕ) : Measurable fun p : 𝓢 × 𝓐 ↦ ucbviBonus L X Y k ω h p.1 p.2 :=
    measurable_of_countable _
  have hr := meanReward_empiricalMDP M.meanReward (π := X) (τ := Y) (k := k) (ω := ω)
  have hmain := EpisodicMDP.integral_optValue_sub_integral_value_optimisticPolicy_le (μ := μ) hM hr
    hb ucbviBonus_mem_Icc (hω.integral_sub_integral_le_ucbviBonus hM hL)
  rw [hX, ucbviPolicy_def]
  refine hmain.trans ?_
  rw [mul_sum, Finset.sum_range]
  refine sum_le_sum fun h _ ↦ ?_
  rw [← integral_const_mul]
  refine integral_mono .of_finite .of_finite fun p ↦ ?_
  -- the values of the algorithm lie in `[0, H]`
  have hV := optimisticValue_empiricalMDP_mem_Icc (L := L) (X := X) (Y := Y) hM k ω (h + 1)
  have h_tv := abs_integral_sub_integral_le_mul_tvDist_of_mem_Icc
    (μ := M.trans h p) (ν := stepEmpTrans X Y h k ω p) (by simp)
    (measurable_of_countable _).aestronglyMeasurable
    (measurable_of_countable _).aestronglyMeasurable (.of_forall hV) (.of_forall hV)
  have h_tv' := hω.tvDist_le hL h p
  have hS : (1 : ℝ) ≤ Fintype.card 𝓢 := by exact_mod_cast Fintype.card_pos (α := 𝓢)
  have hL' : √L ≤ √(Fintype.card 𝓢 * L) :=
    Real.sqrt_le_sqrt (le_mul_of_one_le_left (by linarith) hS)
  set w := (√(max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ)))⁻¹
  have hw : 0 ≤ w := by positivity
  have h_bonus : ucbviBonus L X Y k ω h p.1 p.2 = 2 * H * (√L * w) := by
    rw [ucbviBonus_fin, Real.sqrt_div' _ (by positivity), div_eq_mul_inv]
  simp only [empiricalMDP_trans, h_bonus]
  rw [sub_zero] at h_tv
  calc _ ≤ 2 * H * (√L * w) + H / 2 * (2 * √(Fintype.card 𝓢 * L) * w) := by
        have := (abs_le.1 (h_tv.trans (mul_le_mul_of_nonneg_left h_tv' (by positivity)))).1
        linarith
    _ ≤ 2 * H * (√(Fintype.card 𝓢 * L) * w) + H / 2 * (2 * √(Fintype.card 𝓢 * L) * w) := by
        gcongr
    _ = 3 * H * √(Fintype.card 𝓢 * L) * w := by ring

/-! ### The regret of an episode, by Bernstein's inequality -/

omit [Nonempty 𝓐] in
/-- On the entrywise confidence event at the level `x ≥ 1`, the error of the empirical kernel on a
function `f` with values in `[0, H]` is at most `H⁻¹ ∫ f dP_h + H² S x / max(1, N^k_h)`. -/
private lemma IsConfident.abs_integral_sub_integral_le_inv_mul_add {x : ℝ} (hx : 1 ≤ x) {k : ℕ}
    {ω : Ω} (hω : IsConfident M L (IsEntrywiseClose M x) X Y k ω) (h : Fin H) (p : 𝓢 × 𝓐)
    {f : 𝓢 → ℝ} (hf : ∀ s, f s ∈ Set.Icc 0 (H : ℝ)) :
    |∫ s, f s ∂(M.trans h p) - ∫ s, f s ∂(stepEmpTrans X Y h k ω p)| ≤
      (H : ℝ)⁻¹ * ∫ s, f s ∂(M.trans h p) + H ^ 2 * Fintype.card 𝓢 * x *
        (max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ))⁻¹ := by
  have hS : (1 : ℝ) ≤ Fintype.card 𝓢 := by exact_mod_cast Fintype.card_pos (α := 𝓢)
  have hH : (1 : ℝ) ≤ H := by exact_mod_cast h.pos
  set N := pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω with hN_def
  rcases eq_or_ne N 0 with hN | hN
  · -- at an unvisited pair, the error is at most the range of `f`
    have h_range := abs_integral_sub_integral_stepEmpTrans_le (M := M) (X := X) (Y := Y) k ω h p hf
    have h_nonneg : 0 ≤ (H : ℝ)⁻¹ * ∫ s, f s ∂(M.trans h p) :=
      mul_nonneg (by positivity) (integral_nonneg fun s ↦ (hf s).1)
    have h_le : (H : ℝ) ≤ H ^ 2 * Fintype.card 𝓢 * x := by
      calc (H : ℝ) = H * 1 * 1 * 1 := by ring
        _ ≤ H * H * Fintype.card 𝓢 * x := by gcongr
        _ = _ := by ring
    simp only [hN, Nat.cast_zero, zero_le_one, sup_of_le_left, inv_one, mul_one]
    linarith
  · have hN' : (1 : ℝ) ≤ N := by exact_mod_cast Nat.one_le_iff_ne_zero.2 hN
    refine (abs_integral_sub_integral_le_of_abs_measureReal_singleton_sub_le (x := x / N) hf
      (inv_pos.2 (zero_lt_one.trans_le hH)) fun s ↦ ?_).trans ?_
    · refine ((hω h p hN).2 s).trans_eq ?_
      rw [← hN_def, mul_div_assoc, div_div, mul_comm (3 : ℝ)]
    · have h_coef : (2 * (H : ℝ)⁻¹)⁻¹ + 1 / 3 ≤ H := by
        rw [mul_inv, inv_inv]
        linarith
      rw [max_eq_right hN', pow_two, mul_assoc _ x, ← div_eq_mul_inv x]
      gcongr

/-- The confidence width `u max(1, N^k_h)^{-1/2} + v max(1, N^k_h)^{-1}` of the refined analysis at
a step `h < H`, for constants `u` and `v`. It is zero for `h ≥ H`. -/
private noncomputable def refinedWidth (u v : ℝ) (X : ℕ → Ω → Policy 𝓢 𝓐 H)
    (Y : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) (h : ℕ) (s : 𝓢) (a : 𝓐) : ℝ :=
  if hh : h < H then
    u * (√(max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) ⟨h, hh⟩) (s, a) k ω : ℝ)))⁻¹ +
      v * (max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) ⟨h, hh⟩) (s, a) k ω : ℝ))⁻¹
  else 0

omit [Fintype 𝓢] [Fintype 𝓐] [Nonempty 𝓢] [Nonempty 𝓐] [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐] mΩ in
private lemma refinedWidth_fin (u v : ℝ) (k : ℕ) (ω : Ω) (h : Fin H) (s : 𝓢) (a : 𝓐) :
    refinedWidth u v X Y k ω h s a =
      u * (√(max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω : ℝ)))⁻¹ +
        v * (max 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω : ℝ))⁻¹ := by
  simp [refinedWidth]

/-- On the entrywise confidence event at the level `x ≥ 1`, the bonus and the error of the empirical
kernel on the optimistic values are together at most a confidence width, plus `H⁻¹` times the mean
of the gap between the optimistic values and the optimal values. -/
private lemma IsConfident.ucbviBonus_add_integral_sub_le (hM : M.RewardsIn (Set.Icc 0 1))
    (hL : 2 ≤ L) {x : ℝ} (hx : 1 ≤ x) {k : ℕ} {ω : Ω}
    (hω : IsConfident M L (IsEntrywiseClose M x) X Y k ω) (h : ℕ) (hh : h < H) (s : 𝓢) (a : 𝓐) :
    ucbviBonus L X Y k ω h s a +
        ∫ s', (empiricalMDP M.meanReward X Y k ω).optimisticValue H (ucbviBonus L X Y k ω)
          (h + 1) s' ∂((empiricalMDP M.meanReward X Y k ω).trans h (s, a)) -
        ∫ s', (empiricalMDP M.meanReward X Y k ω).optimisticValue H (ucbviBonus L X Y k ω)
          (h + 1) s' ∂(M.trans h (s, a)) ≤
      refinedWidth (113 / 40 * H * √L) (H ^ 2 * Fintype.card 𝓢 * x) X Y k ω h s a +
        (H : ℝ)⁻¹ * ∫ s', ((empiricalMDP M.meanReward X Y k ω).optimisticValue H
          (ucbviBonus L X Y k ω) (h + 1) s' - M.optValue H (h + 1) s') ∂(M.trans h (s, a)) := by
  set V := (empiricalMDP M.meanReward X Y k ω).optimisticValue H (ucbviBonus L X Y k ω) (h + 1)
  -- the gap between the optimistic and the optimal values lies in `[0, H]`
  have h_gap (s' : 𝓢) : V s' - M.optValue H (h + 1) s' ∈ Set.Icc 0 (H : ℝ) :=
    ⟨sub_nonneg.2 <| EpisodicMDP.optValue_le_optimisticValue hM (meanReward_empiricalMDP _)
        (fun _ ↦ measurable_of_countable _) (fun h s a ↦ (ucbviBonus_mem_Icc h s a).1)
        (hω.integral_sub_integral_le_ucbviBonus hM (by linarith)) (h + 1) s',
      by linarith [(optimisticValue_empiricalMDP_mem_Icc (L := L) (X := X) (Y := Y) hM k ω (h + 1)
        s').2, (EpisodicMDP.optValue_mem_Icc_zero_horizon (H := H) hM (h + 1) s').1]⟩
  have h_opt := (abs_le.1 (hω.abs_integral_optValue_sub_le hM (θ := 33 / 40) (by norm_num)
    (by linarith) (by linarith [Real.log_two_lt_d9]) ⟨h, hh⟩ (s, a))).1
  have h_err := (abs_le.1 (hω.abs_integral_sub_integral_le_inv_mul_add hx ⟨h, hh⟩ (s, a) h_gap)).1
  rw [refinedWidth_fin _ _ k ω ⟨h, hh⟩, ucbviBonus_fin ⟨h, hh⟩, empiricalMDP_trans (h := ⟨h, hh⟩)]
  simp only [Real.sqrt_div' L (zero_le_one.trans (le_max_left _ _)), div_eq_mul_inv √L] at h_opt ⊢
  have h_split (ν : Measure 𝓢) [IsProbabilityMeasure ν] :
      ∫ s', (V s' - M.optValue H (h + 1) s') ∂ν =
        ∫ s', V s' ∂ν - ∫ s', M.optValue H (h + 1) s' ∂ν :=
    integral_sub .of_finite .of_finite
  rw [h_split (stepEmpTrans X Y ⟨h, hh⟩ k ω (s, a))] at h_err
  have h_split' := h_split (M.trans h (s, a))
  linarith

/-- **Regret of an episode of UCBVI, refined**: on the entrywise confidence event at the level
`x ≥ 1`, the suboptimality of the policy of the episode `k` is at most
`e ∑_h (113 / 40 H √L ∫ max(1, N^k_h)^{-1/2} dd_h + H² S x ∫ max(1, N^k_h)^{-1} dd_h)`, with `d_h`
its occupancy measures. -/
private lemma IsConfident.integral_optValue_sub_integral_value_le_exp_one_mul {μ : Measure 𝓢}
    [IsProbabilityMeasure μ] (hM : M.RewardsIn (Set.Icc 0 1)) (hL : 2 ≤ L) {x : ℝ} (hx : 1 ≤ x)
    {k : ℕ} {ω : Ω} (hω : IsConfident M L (IsEntrywiseClose M x) X Y k ω)
    (hX : X k ω = ucbviPolicy M.meanReward L X Y k ω) :
    ∫ s, M.optValue H 0 s ∂μ -
        ∫ s, M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) 0 s ∂μ ≤
      Real.exp 1 * ∑ h : Fin H, (113 / 40 * H * √L * ∫ p, (√(max 1
          (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ)))⁻¹
        ∂(M.occupancy ((X k ω).toKernel fun _ ↦ measurable_of_countable _) μ h) +
          H ^ 2 * Fintype.card 𝓢 * x * ∫ p, (max 1
            (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω : ℝ))⁻¹
        ∂(M.occupancy ((X k ω).toKernel fun _ ↦ measurable_of_countable _) μ h)) := by
  have hmain := EpisodicMDP.integral_optValue_sub_integral_value_optimisticPolicy_le_sum_pow_mul
    (μ := μ) hM (meanReward_empiricalMDP M.meanReward (π := X) (τ := Y) (k := k) (ω := ω))
    (fun _ ↦ measurable_of_countable _) (fun h s a ↦ (ucbviBonus_mem_Icc h s a).1)
    (hω.integral_sub_integral_le_ucbviBonus hM (by linarith)) (inv_nonneg.2 H.cast_nonneg)
    (fun _ _ ↦ .of_finite) (hω.ucbviBonus_add_integral_sub_le hM hL hx)
  rw [hX, ucbviPolicy_def]
  refine hmain.trans ?_
  rw [mul_sum, Finset.sum_range]
  refine sum_le_sum fun h _ ↦ ?_
  simp only [refinedWidth_fin]
  rw [integral_add .of_finite .of_finite, integral_const_mul, integral_const_mul]
  gcongr
  exact Real.one_add_inv_pow_le_exp_of_le h.isLt.le

/-! ### The regret bound -/

/-- The bound `3 H √(S L) ∑_{h < H} 2 √(2 S A K) ≤ 9 H² S √(A K L)`. -/
private lemma mul_sqrt_mul_sum_sqrt_le (H S A K : ℕ) (hL : 0 ≤ L) :
    3 * H * √(S * L) * ∑ _h : Fin H, 2 * √(2 * (S * A) * K) ≤ 9 * H ^ 2 * S * √(A * K * L) := by
  have h_sqrt : √(S * L) * √(2 * (S * A) * K) = √2 * (S * √(A * K * L)) := by
    rw [← Real.sqrt_mul (by positivity),
      show S * L * (2 * (S * A) * K) = 2 * ((S : ℝ) ^ 2 * (A * K * L)) by ring,
      Real.sqrt_mul zero_le_two, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq S.cast_nonneg]
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc _ = 6 * √2 * (H ^ 2 * (S * √(A * K * L))) := by
        linear_combination (6 * H ^ 2 : ℝ) * h_sqrt
    _ ≤ 9 * (H ^ 2 * (S * √(A * K * L))) := by
        gcongr
        linarith [Real.sqrt_two_lt_three_halves]
    _ = _ := by ring

/-- The bound `(113 / 40) H √L ∑_{h < H} 2 √(2 S A K) ≤ 8 H² √(S A K L)`. -/
private lemma mul_sqrt_mul_sum_sqrt_le_eight_mul (H S A K : ℕ) (hL : 0 ≤ L) :
    113 / 40 * H * √L * ∑ _h : Fin H, 2 * √(2 * (S * A) * K) ≤ 8 * H ^ 2 * √(S * A * K * L) := by
  have h_sqrt : √L * √(2 * (S * A) * K) = √2 * √(S * A * K * L) := by
    rw [← Real.sqrt_mul hL, ← Real.sqrt_mul zero_le_two]
    congr 1
    ring
  have h_two : √2 ≤ 160 / 113 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc _ = 113 / 20 * √2 * (H ^ 2 * √(S * A * K * L)) := by
        linear_combination (113 / 20 * H ^ 2 : ℝ) * h_sqrt
    _ ≤ 8 * (H ^ 2 * √(S * A * K * L)) := by
        gcongr
        linarith
    _ = _ := by ring

/-- For `K H ≥ 3`, the bonus parameter `L = log (S A H² K²)` is at least `2`, the level
`log (2 S)` of the union bound over the next states is at most `L`, and the failure of the
confidence event contributes `2 S A H² K² exp (-L) = 2` to the expected regret. -/
private lemma two_le_log_and_log_le_and_mul_exp_neg_log_eq {S A H K : ℕ} (hS : 0 < S) (hA : 0 < A)
    (hKH : 3 ≤ K * H) :
    2 ≤ Real.log (S * A * H ^ 2 * K ^ 2) ∧
      Real.log (2 * S) ≤ Real.log (S * A * H ^ 2 * K ^ 2) ∧
      2 * S * A * H ^ 2 * K ^ 2 * Real.exp (-Real.log (S * A * H ^ 2 * K ^ 2)) = 2 := by
  have hS' : (1 : ℝ) ≤ S := by exact_mod_cast hS
  have hA' : (1 : ℝ) ≤ A := by exact_mod_cast hA
  have hKH' : (9 : ℝ) ≤ (K * H) ^ 2 := by
    have : (3 : ℝ) ≤ K * H := by exact_mod_cast hKH
    nlinarith
  set B : ℝ := S * A * H ^ 2 * K ^ 2 with hB_def
  have hB : 9 * S ≤ B := by
    calc (9 : ℝ) * S = S * 1 * 9 := by ring
      _ ≤ S * A * (K * H) ^ 2 := by gcongr
      _ = B := by ring
  refine ⟨?_, Real.log_le_log (by linarith) (by linarith), ?_⟩
  · have h_exp : Real.exp 2 = Real.exp 1 ^ 2 := by simp [← Real.exp_natCast_mul]
    rw [Real.le_log_iff_exp_le (by linarith), h_exp]
    nlinarith [Real.exp_one_lt_d9, Real.exp_pos 1]
  · rw [Real.exp_neg, Real.exp_log (by linarith)]
    calc _ = 2 * (B * B⁻¹) := by rw [hB_def]; ring
      _ = 2 := by rw [mul_inv_cancel₀ (by linarith), mul_one]

variable {μ : Measure 𝓢} [IsProbabilityMeasure μ] [IsProbabilityMeasure P]

/-- **Regret of UCBVI** for a general bonus parameter: in an episodic MDP `M` with rewards in
`[0, 1]`, `S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, for `1 ≤ L`, the expected
regret of UCBVI with the mean rewards of `M` after `K` episodes is at most
`9 H² S √(A K L) + 2 S A H² K² exp (-L)`. -/
theorem expectedRegret_ucbvi_le_add_exp (hM : M.RewardsIn (Set.Icc 0 1)) (hL : 1 ≤ L)
    (hr : IsAlgEnvSeq O X Y (ucbvi M.meanReward H L) (M.statesEnv H μ) P) (K : ℕ) :
    M.expectedRegret H μ P X K ≤
      9 * H ^ 2 * Fintype.card 𝓢 * √(Fintype.card 𝓐 * K * L) +
        2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H ^ 2 * K ^ 2 * Real.exp (-L) := by
  have hW (k h) := EpisodicMDP.integrable_integral_occupancy_pullCount (M := M) (μ := μ) hr
    (fun n ↦ (√(max 1 (n : ℝ)))⁻¹) k h
  -- Step 1: the regret is at most the sum of the widths on the confidence event, and `K H` else
  refine (EpisodicMDP.expectedRegret_le_sum_integral_add hM hr.measurable_action
    (fun k _ ↦ (integrable_finsetSum _ fun h _ ↦ hW k h).const_mul (3 * H * √(Fintype.card 𝓢 * L)))
    (.of_forall fun ω k _ ↦ mul_nonneg (by positivity)
      (sum_nonneg fun h _ ↦ integral_nonneg fun p ↦ by positivity))
    ((ae_forall_eq_ucbviPolicy hr).mono fun ω hX k _ hω ↦
      hω.integral_optValue_sub_integral_value_le hM hL (hX k))
    (measureReal_not_isConfident_isTVClose_le hM hr K)).trans ?_
  refine add_le_add ?_ (le_of_eq (by ring))
  -- Step 2: the expected sum of the widths is bounded by the pigeonhole principle
  simp only [integral_const_mul, integral_finsetSum _ fun h _ ↦ hW _ h]
  rw [← mul_sum, sum_comm]
  refine le_trans ?_ (mul_sqrt_mul_sum_sqrt_le H _ _ K (zero_le_one.trans hL))
  gcongr with h
  exact EpisodicMDP.sum_integral_occupancy_inv_sqrt_max_one_pullCount_le hr h K

/-- **Regret of UCBVI** [AJKS, Theorem 7.1], with a corrected constant: in an episodic MDP `M` with
rewards in `[0, 1]`, `S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, let
`L = log (S A H² K²)`. The expected regret after `K` episodes of UCBVI with the mean rewards of `M`
and the bonus `2 H √(L / max(1, N^k_h (s, a)))` is at most `9 H² S √(A K L) + 2`. -/
theorem expectedRegret_ucbvi_le (hM : M.RewardsIn (Set.Icc 0 1)) (K : ℕ)
    (hL : L = Real.log (Fintype.card 𝓢 * Fintype.card 𝓐 * H ^ 2 * K ^ 2))
    (hr : IsAlgEnvSeq O X Y (ucbvi M.meanReward H L) (M.statesEnv H μ) P) :
    M.expectedRegret H μ P X K ≤
      9 * H ^ 2 * Fintype.card 𝓢 * √(Fintype.card 𝓐 * K * L) + 2 := by
  rcases le_or_gt (K * H) 2 with hKH | hKH
  · -- the regret is at most `K H`
    have : (K * H : ℝ) ≤ 2 := by exact_mod_cast hKH
    exact ((EpisodicMDP.expectedRegret_le hM).trans this).trans
      (le_add_of_nonneg_left (by positivity))
  · obtain ⟨hL2, -, h_exp⟩ := two_le_log_and_log_le_and_mul_exp_neg_log_eq
      (Fintype.card_pos (α := 𝓢)) (Fintype.card_pos (α := 𝓐)) hKH
    rw [← hL] at hL2 h_exp
    exact (expectedRegret_ucbvi_le_add_exp hM (by linarith) hr K).trans_eq (by rw [h_exp])

/-- **Refined regret of UCBVI** for a general bonus parameter: in an episodic MDP `M` with rewards
in `[0, 1]`, `S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, for `2 ≤ L`, the expected
regret of UCBVI with the mean rewards of `M` after `K` episodes is at most
`e (8 H² √(S A K L) + H³ S² A (2 + log K) (L + log (2 S))) + 2 S A H² K² exp (-L)`. -/
theorem expectedRegret_ucbvi_le_sqrt_add_log_add_exp (hM : M.RewardsIn (Set.Icc 0 1)) (hL : 2 ≤ L)
    (hr : IsAlgEnvSeq O X Y (ucbvi M.meanReward H L) (M.statesEnv H μ) P) (K : ℕ) :
    M.expectedRegret H μ P X K ≤
      Real.exp 1 * (8 * H ^ 2 * √(Fintype.card 𝓢 * Fintype.card 𝓐 * K * L) +
          H ^ 3 * Fintype.card 𝓢 ^ 2 * Fintype.card 𝓐 * (2 + Real.log K) *
            (L + Real.log (2 * Fintype.card 𝓢))) +
        2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H ^ 2 * K ^ 2 * Real.exp (-L) := by
  have hS : (1 : ℝ) ≤ Fintype.card 𝓢 := by exact_mod_cast Fintype.card_pos (α := 𝓢)
  set x := L + Real.log (2 * Fintype.card 𝓢) with hx_def
  have hx : 1 ≤ x := by linarith [Real.log_nonneg (show 1 ≤ 2 * (Fintype.card 𝓢 : ℝ) by linarith)]
  set u := 113 / 40 * H * √L
  set v := H ^ 2 * Fintype.card 𝓢 * x
  have hW₁ (k h) := (EpisodicMDP.integrable_integral_occupancy_pullCount (M := M) (μ := μ) hr
    (fun n ↦ (√(max 1 (n : ℝ)))⁻¹) k h).const_mul u
  have hW₂ (k h) := (EpisodicMDP.integrable_integral_occupancy_pullCount (M := M) (μ := μ) hr
    (fun n ↦ (max 1 (n : ℝ))⁻¹) k h).const_mul v
  have hW (k h) := (hW₁ k h).fun_add (hW₂ k h)
  -- Step 1: the regret is at most the sum of the widths on the confidence event, and `K H` else
  refine (EpisodicMDP.expectedRegret_le_sum_integral_add hM hr.measurable_action
    (fun k _ ↦ (integrable_finsetSum _ fun h _ ↦ hW k h).const_mul (Real.exp 1))
    (.of_forall fun ω k _ ↦ mul_nonneg (Real.exp_pos 1).le (sum_nonneg fun h _ ↦ add_nonneg
      (mul_nonneg (by positivity) (integral_nonneg fun p ↦ by positivity))
      (mul_nonneg (by positivity) (integral_nonneg fun p ↦ by positivity))))
    ((ae_forall_eq_ucbviPolicy hr).mono fun ω hX k _ hω ↦
      hω.integral_optValue_sub_integral_value_le_exp_one_mul hM hL hx (hX k))
    (measureReal_not_isConfident_isEntrywiseClose_le hM hr K)).trans ?_
  refine add_le_add ?_ (le_of_eq (by ring))
  -- Step 2: the expected sums of the two widths are bounded by the pigeonhole principle
  simp only [integral_const_mul, integral_finsetSum _ fun h _ ↦ hW _ h,
    integral_add (hW₁ _ _) (hW₂ _ _)]
  rw [← mul_sum, sum_comm]
  simp only [sum_add_distrib, ← mul_sum]
  refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (Real.exp_pos 1).le
  · refine le_trans ?_ (mul_sqrt_mul_sum_sqrt_le_eight_mul H _ _ K (by linarith))
    gcongr with h
    exact EpisodicMDP.sum_integral_occupancy_inv_sqrt_max_one_pullCount_le hr h K
  · calc _ ≤ v * ∑ _h : Fin H, (Fintype.card 𝓢 : ℝ) * Fintype.card 𝓐 * (2 + Real.log K) := by
          gcongr with h
          exact EpisodicMDP.sum_integral_occupancy_inv_max_one_pullCount_le hr h K
      _ = _ := by
          rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring

/-- **Refined regret of UCBVI** [AJKS, Theorem 7.6], with a corrected additive term: in an episodic
MDP `M` with rewards in `[0, 1]`, `S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, let
`L = log (S A H² K²)`. The expected regret after `K` episodes of UCBVI with the mean rewards of `M`
and the bonus `2 H √(L / max(1, N^k_h (s, a)))` is at most
`8 e H² √(S A K L) + 2 e H³ S² A (2 + log K) L + 2`. -/
theorem expectedRegret_ucbvi_le_sqrt_add_log (hM : M.RewardsIn (Set.Icc 0 1)) (K : ℕ)
    (hL : L = Real.log (Fintype.card 𝓢 * Fintype.card 𝓐 * H ^ 2 * K ^ 2))
    (hr : IsAlgEnvSeq O X Y (ucbvi M.meanReward H L) (M.statesEnv H μ) P) :
    M.expectedRegret H μ P X K ≤
      8 * Real.exp 1 * H ^ 2 * √(Fintype.card 𝓢 * Fintype.card 𝓐 * K * L) +
        2 * Real.exp 1 * H ^ 3 * Fintype.card 𝓢 ^ 2 * Fintype.card 𝓐 * (2 + Real.log K) * L +
          2 := by
  have hK : 0 ≤ Real.log K := Real.log_natCast_nonneg K
  rcases le_or_gt (K * H) 2 with hKH | hKH
  · -- the regret is at most `K H`
    have h2 : (K * H : ℝ) ≤ 2 := by exact_mod_cast hKH
    have hL0 : 0 ≤ L := by
      rw [hL]
      exact_mod_cast Real.log_natCast_nonneg (Fintype.card 𝓢 * Fintype.card 𝓐 * H ^ 2 * K ^ 2)
    exact ((EpisodicMDP.expectedRegret_le hM).trans h2).trans
      (le_add_of_nonneg_left (by positivity))
  · obtain ⟨hL2, hLS, h_exp⟩ := two_le_log_and_log_le_and_mul_exp_neg_log_eq
      (Fintype.card_pos (α := 𝓢)) (Fintype.card_pos (α := 𝓐)) hKH
    rw [← hL] at hL2 hLS h_exp
    refine (expectedRegret_ucbvi_le_sqrt_add_log_add_exp hM hL2 hr K).trans ?_
    rw [h_exp]
    gcongr
    calc _ ≤ Real.exp 1 * (8 * H ^ 2 * √(Fintype.card 𝓢 * Fintype.card 𝓐 * K * L) +
          H ^ 3 * Fintype.card 𝓢 ^ 2 * Fintype.card 𝓐 * (2 + Real.log K) * (L + L)) := by gcongr
      _ = _ := by ring

end Regret

end LMLExplore.ReinforcementLearning
