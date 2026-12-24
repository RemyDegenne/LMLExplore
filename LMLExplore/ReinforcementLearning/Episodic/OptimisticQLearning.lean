/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import LeanMachineLearning.SequentialLearning.Deterministic
public import LMLExplore.ReinforcementLearning.EmpiricalTransitions
public import LMLExplore.ReinforcementLearning.Episodic.Regret
public import LMLExplore.ReinforcementLearning.LearningRate

import LMLExplore.Algebra.Order.BigOperators.Ring.Finset
import LMLExplore.Analysis.Convex.Integral
import LMLExplore.Analysis.SpecialFunctions.Exp
import LMLExplore.ReinforcementLearning.Episodic.Visit.Stream
import LMLExplore.SequentialLearning.Algorithm
import LMLExplore.SequentialLearning.BanditFeedback
import LMLExplore.SequentialLearning.Pigeonhole

/-!
# Optimistic Q-learning

Optimistic Q-learning with Hoeffding bonuses (UCB-H, [JABJ18, Algorithm 1]) is a model-free
algorithm for online learning in an episodic MDP `M` with horizon `H`, `S` states and `A` actions.
It keeps a table `Q` of action values that starts at `H`, and in every episode it plays a policy
that maximizes the table at every step and state. When the step `h` of the episode visits the pair
`(s, a)`, for the `t`-th time, and is followed by the state `s'`, the table is updated by
`Q_h (s, a) ← (1 - α_t) Q_h (s, a) + α_t (r_h (s, a) + V_{h+1} s' + b_t)`, with the learning rate
`α_t = (H + 1) / (H + t)`, the clipped value `V_h s = min H (max_a Q_h (s, a))` of the table and the
bonus `b_t = √(H³ L / t)`. As in the model-based algorithm UCBVI (`Episodic/UCBVI.lean`),
the learner knows the mean rewards and observes the state sequence of every
episode, that is, it is an algorithm for the environment `M.statesEnv H μ`.

The main result is the regret bound of [JABJ18, Theorem 1]. For rewards in `[0, 1]`, let `p > 0`,
`ι = log (S A K H / p)` and `L = 4 ι`, so that the bonus is `2 √(H³ ι / t)`. With probability at
least `1 - p`, the regret after `K` episodes, measured at the realized initial states, is at most
`60 √(H⁵ S A K ι)`.

## Main definitions

* `LMLExplore.ReinforcementLearning.ucbhBonus H L t`: the bonus `√(H³ L / t)`.
* `LMLExplore.ReinforcementLearning.ucbhValue Q h s`: the value of a table `Q` of action values,
  clipped at `H`.
* `LMLExplore.ReinforcementLearning.ucbhQValue r L π τ k ω`: the table of UCB-H before the episode
  `k`, for the mean rewards `r`, the policies `π` and the state sequences `τ` of the episodes.
* `LMLExplore.ReinforcementLearning.ucbhPolicy r L π τ k ω`: the policy of UCB-H in the episode `k`.
* `LMLExplore.ReinforcementLearning.ucbh r H L`: the algorithm UCB-H.

## Main statements

* `LMLExplore.ReinforcementLearning.ae_forall_eq_ucbhPolicy`: in a run of UCB-H, the policies are
  almost surely `ucbhPolicy`.
* `LMLExplore.ReinforcementLearning.le_measureReal_regret_ucbh_le_of_one_le`: for a bonus parameter
  `L ≥ 1`, the regret is at most `30 √(H⁵ S A K L)` with probability at least
  `1 - (2 S A H K + 2) exp (-L)`.
* `LMLExplore.ReinforcementLearning.one_sub_le_measureReal_regret_ucbh_le`: with probability at
  least `1 - p`, the regret of UCB-H with the bonus `2 √(H³ ι / t)` is at most `60 √(H⁵ S A K ι)`
  [JABJ18, Theorem 1].

## Implementation notes

The paper has rewards that are deterministic functions of the step, the state and the action. Here
the rewards may be random with values in `[0, 1]`, and the algorithm uses their means.

The proof follows [JABJ18, Section 4], with explicit constants. Unrolling the updates writes the
error `Q - Q*` of the table at a pair as a weighted sum, over the previous visits of the pair, of
the errors `V - V*` at the next states, of the deviations of `V*` from its mean and of the bonuses.
The confidence event states that the weighted deviations are at most the last bonus. The paper
controls them by a martingale inequality; here, the next states of a pair are read as an i.i.d.
stream, and Hoeffding's inequality holds for every number of visits. On this event the table is
optimistic, and summing the errors over the episodes gives a recursion over the steps with the
factor `1 + 1 / H`, whose powers are at most `e`. The remaining term is a weighted sum of the
deviations of the gaps `V* - V^π` at the next states, which the Azuma–Hoeffding inequality over the
episodes controls.

## References

* [JABJ18] C. Jin, Z. Allen-Zhu, S. Bubeck and M. I. Jordan, *Is Q-learning provably efficient?*,
  NeurIPS 2018, arXiv:1807.03765.
-/

public section

open MeasureTheory ProbabilityTheory Learning Learning.MDP.Episodic Finset

namespace LMLExplore.ReinforcementLearning

variable {𝓢 𝓐 Ω : Type*} {H : ℕ}

/-! ### The algorithm -/

/-- The bonus `√(H³ L / t)` of UCB-H at the `t`-th visit of a state-action pair by a step. -/
noncomputable def ucbhBonus (H : ℕ) (L : ℝ) (t : ℕ) : ℝ := √(H ^ 3 * L / t)

lemma ucbhBonus_def (H : ℕ) (L : ℝ) (t : ℕ) : ucbhBonus H L t = √(H ^ 3 * L / t) := (rfl)

@[simp]
lemma ucbhBonus_zero (H : ℕ) (L : ℝ) : ucbhBonus H L 0 = 0 := by simp [ucbhBonus_def]

lemma ucbhBonus_nonneg (H : ℕ) (L : ℝ) (t : ℕ) : 0 ≤ ucbhBonus H L t := Real.sqrt_nonneg _

/-- The bonus is `√(H³ L) / √t`. -/
lemma ucbhBonus_eq_sqrt_div_sqrt (H : ℕ) (L : ℝ) (t : ℕ) :
    ucbhBonus H L t = √(H ^ 3 * L) / √t :=
  Real.sqrt_div' _ t.cast_nonneg

/-- The value at the step `h` and the state `s` of a table `Q` of action values: the largest action
value `⨆ a, Q h s a`, clipped at `H`. It is zero for `h ≥ H`. -/
noncomputable def ucbhValue (Q : Fin H → 𝓢 → 𝓐 → ℝ) (h : ℕ) (s : 𝓢) : ℝ :=
  if hh : h < H then min (H : ℝ) (⨆ a, Q ⟨h, hh⟩ s a) else 0

/-- The value of a table at a step before the horizon. -/
@[simp]
lemma ucbhValue_fin (Q : Fin H → 𝓢 → 𝓐 → ℝ) (h : Fin H) (s : 𝓢) :
    ucbhValue Q h s = min (H : ℝ) (⨆ a, Q h s a) := by
  simp [ucbhValue]

/-- From the horizon on, the value of a table is zero. -/
@[simp]
lemma ucbhValue_of_le (Q : Fin H → 𝓢 → 𝓐 → ℝ) {h : ℕ} (hh : H ≤ h) (s : 𝓢) :
    ucbhValue Q h s = 0 := by
  simp [ucbhValue, not_lt.2 hh]

section Table

variable [DecidableEq 𝓢] [DecidableEq 𝓐] {r : ℕ → 𝓢 → 𝓐 → ℝ} {L : ℝ}
  {π : ℕ → Ω → Policy 𝓢 𝓐 H} {τ : ℕ → Ω → Fin (H + 1) → 𝓢} {k : ℕ} {ω : Ω}

/-- The action values of UCB-H before the episode `k`, for the mean rewards `r`, the bonus parameter
`L`, and the policies `π i` and the state sequences `τ i` of the episodes `i`. They are `H` before
the first episode. If the step `h` of the episode `k` visits `(s, a)`, for the `t`-th time, and is
followed by the state `s'`, the action value `Q_h (s, a)` moves towards
`r_h (s, a) + V_{h+1} s' + √(H³ L / t)` with the learning rate `(H + 1) / (H + t)`, where `V` is the
value `ucbhValue` of the table before the episode `k`. The other action values do not change. -/
noncomputable def ucbhQValue (r : ℕ → 𝓢 → 𝓐 → ℝ) (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H)
    (τ : ℕ → Ω → Fin (H + 1) → 𝓢) : ℕ → Ω → Fin H → 𝓢 → 𝓐 → ℝ
  | 0, _ => fun _ _ _ ↦ H
  | k + 1, ω => fun h s a ↦
    if stepPair (π k ω) (τ k ω) h = (s, a) then
      (1 - qLearningRate H (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1)) *
          ucbhQValue r L π τ k ω h s a +
        qLearningRate H (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1) *
          (r h s a + ucbhValue (ucbhQValue r L π τ k ω) (h + 1) (τ k ω h.succ) +
            ucbhBonus H L (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1))
    else ucbhQValue r L π τ k ω h s a

@[simp]
lemma ucbhQValue_zero (h : Fin H) (s : 𝓢) (a : 𝓐) : ucbhQValue r L π τ 0 ω h s a = H := by
  rw [ucbhQValue]

/-- The update of the action values of UCB-H after the episode `k`. -/
lemma ucbhQValue_add_one (h : Fin H) (s : 𝓢) (a : 𝓐) :
    ucbhQValue r L π τ (k + 1) ω h s a =
      if stepPair (π k ω) (τ k ω) h = (s, a) then
        (1 - qLearningRate H (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1)) *
            ucbhQValue r L π τ k ω h s a +
          qLearningRate H (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1) *
            (r h s a + ucbhValue (ucbhQValue r L π τ k ω) (h + 1) (τ k ω h.succ) +
              ucbhBonus H L (pullCount (fun i ω ↦ stepPair (π i ω) (τ i ω) h) (s, a) k ω + 1))
      else ucbhQValue r L π τ k ω h s a := by
  rw [ucbhQValue]

/-- The action values of UCB-H before the episode `k` only depend on the episodes before `k`,
possibly of another process. -/
lemma ucbhQValue_congr {Ω' : Type*} {π' : ℕ → Ω' → Policy 𝓢 𝓐 H} {τ' : ℕ → Ω' → Fin (H + 1) → 𝓢}
    {ω' : Ω'} (hπ : ∀ i < k, π i ω = π' i ω') (hτ : ∀ i < k, τ i ω = τ' i ω') :
    ucbhQValue r L π τ k ω = ucbhQValue r L π' τ' k ω' := by
  induction k with
  | zero => funext h s a; simp
  | succ k ih =>
    funext h s a
    rw [ucbhQValue_add_one, ucbhQValue_add_one, hπ k k.lt_succ_self, hτ k k.lt_succ_self,
      ih (fun i hi ↦ hπ i (hi.trans k.lt_succ_self)) (fun i hi ↦ hτ i (hi.trans k.lt_succ_self)),
      pullCount_congr_of_forall_lt (A' := fun i ω ↦ stepPair (π' i ω) (τ' i ω) h) fun i hi ↦ by
        rw [hπ i (hi.trans k.lt_succ_self), hτ i (hi.trans k.lt_succ_self)]]

variable [Fintype 𝓐] [Nonempty 𝓐]

/-- The policy of UCB-H in the episode `k`: at the step `h` and the state `s`, an action maximizing
the action value `ucbhQValue r L π τ k ω h s`, ties being broken by LML's `argmax`. -/
noncomputable def ucbhPolicy (r : ℕ → 𝓢 → 𝓐 → ℝ) (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H)
    (τ : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) : Policy 𝓢 𝓐 H :=
  fun h s ↦ argmax (ucbhQValue r L π τ k ω h s)

lemma ucbhPolicy_def (r : ℕ → 𝓢 → 𝓐 → ℝ) (L : ℝ) (π : ℕ → Ω → Policy 𝓢 𝓐 H)
    (τ : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) (h : Fin H) (s : 𝓢) :
    ucbhPolicy r L π τ k ω h s = argmax (ucbhQValue r L π τ k ω h s) :=
  (rfl)

/-- The policy of UCB-H in the episode `k` only depends on the episodes before `k`, possibly of
another process. -/
lemma ucbhPolicy_congr {Ω' : Type*} {π' : ℕ → Ω' → Policy 𝓢 𝓐 H} {τ' : ℕ → Ω' → Fin (H + 1) → 𝓢}
    {ω' : Ω'} (hπ : ∀ i < k, π i ω = π' i ω') (hτ : ∀ i < k, τ i ω = τ' i ω') :
    ucbhPolicy r L π τ k ω = ucbhPolicy r L π' τ' k ω' := by
  funext h s
  rw [ucbhPolicy_def, ucbhPolicy_def, ucbhQValue_congr hπ hτ]

/-- The value of the table of UCB-H is at most the action value of the action that UCB-H plays. -/
lemma ucbhValue_le_ucbhQValue_ucbhPolicy (h : Fin H) (s : 𝓢) :
    ucbhValue (ucbhQValue r L π τ k ω) h s ≤
      ucbhQValue r L π τ k ω h s (ucbhPolicy r L π τ k ω h s) := by
  rw [ucbhValue_fin, ucbhPolicy_def]
  exact (min_le_right _ _).trans (ciSup_le fun a ↦ isMaxOn_argmax _ (Set.mem_univ a))

end Table

section Algorithm

variable [Finite 𝓢] [Nonempty 𝓢] [Fintype 𝓐] [Nonempty 𝓐] [DecidableEq 𝓢] [DecidableEq 𝓐]
  {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐} [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐]

/-- **Optimistic Q-learning with Hoeffding bonuses** (UCB-H) for the mean rewards `r`, the horizon
`H` and the bonus parameter `L`: in every episode, it plays the policy `ucbhPolicy r L` of the
policies and of the state sequences of the previous episodes. -/
noncomputable def ucbh (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) :
    Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) :=
  Algorithm.deterministic
    (fun k x ↦
      ucbhPolicy r L (fun i x ↦ Hist.actionSeq x i) (fun i x ↦ Hist.feedbackSeq x i) k x.1)
    fun _ ↦ measurable_of_countable _

/-- UCB-H is the deterministic algorithm that plays `ucbhPolicy r L`. -/
lemma ucbh_eq_deterministic (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) :
    ucbh r H L = Algorithm.deterministic
      (fun k x ↦
        ucbhPolicy r L (fun i x ↦ Hist.actionSeq x i) (fun i x ↦ Hist.feedbackSeq x i) k x.1)
      fun _ ↦ measurable_of_countable _ :=
  (rfl)

instance (r : ℕ → 𝓢 → 𝓐 → ℝ) (H : ℕ) (L : ℝ) : (ucbh r H L).IsDeterministic :=
  inferInstanceAs (Algorithm.deterministic _ _).IsDeterministic

/-- In a run of UCB-H against any environment, almost surely, the policy of every episode is
`ucbhPolicy r L` of the policies and of the state sequences of the previous episodes. -/
lemma ae_forall_eq_ucbhPolicy {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsFiniteMeasure P]
    {O : ℕ → Ω → Unit} {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢}
    {r : ℕ → 𝓢 → 𝓐 → ℝ} {L : ℝ}
    {env : Environment Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y (ucbh r H L) env P) :
    ∀ᵐ ω ∂P, ∀ k, X k ω = ucbhPolicy r L X Y k ω := by
  rw [ucbh_eq_deterministic] at hr
  filter_upwards [hr.action_ae_all_eq_deterministic] with ω hω k
  exact (hω k).trans (ucbhPolicy_congr (fun i hi ↦ actionSeq_history_of_lt O X Y hi ω)
    fun i hi ↦ feedbackSeq_history_of_lt O X Y hi ω)

end Algorithm

/-! ### The error of the action values -/

section Error

variable [DecidableEq 𝓢] [DecidableEq 𝓐] {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐}
  {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢} {L : ℝ} {M : EpisodicMDP 𝓢 𝓐}

/-- The sum `∑_{i < k} α^{N_i + 1}_{N_k} φ i` over the episodes `i < k` whose step `h` visits `p`,
with the weights of the learning rate `(H + 1) / (H + t)`, where `N_i` is the number of episodes
before `i` whose step `h` visits `p`. -/
private noncomputable def visitSum (X : ℕ → Ω → Policy 𝓢 𝓐 H) (Y : ℕ → Ω → Fin (H + 1) → 𝓢)
    (h : Fin H) (p : 𝓢 × 𝓐) (k : ℕ) (ω : Ω) (φ : ℕ → ℝ) : ℝ :=
  ∑ i ∈ range k, if stepPair (X i ω) (Y i ω) h = p then
    learningRateWeight (qLearningRate H) (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
      (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p i ω + 1) * φ i else 0

/-- **The error of the action values of UCB-H** [JABJ18, Lemma 4.2]: it combines the error `H - Q*`
of the initial value, the errors `V_{h+1} - V*_{h+1}` of the values at the states that followed the
previous visits, the deviations of `V*_{h+1}` at these states from its mean, and the bonuses. -/
private lemma ucbhQValue_sub_optQValue_eq (k : ℕ) (ω : Ω) (h : Fin H) (s : 𝓢) (a : 𝓐) :
    ucbhQValue M.meanReward L X Y k ω h s a - M.optQValue H h s a =
      (∏ j ∈ Icc 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω),
          (1 - qLearningRate H j)) * (H - M.optQValue H h s a) +
        visitSum X Y h (s, a) k ω (fun i ↦
          ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
            M.optValue H (h + 1) (Y i ω h.succ)) +
        visitSum X Y h (s, a) k ω (fun i ↦ M.optValue H (h + 1) (Y i ω h.succ) -
          ∫ s', M.optValue H (h + 1) s' ∂(M.trans h (s, a))) +
        ∑ j ∈ Icc 1 (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω),
          learningRateWeight (qLearningRate H)
            (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω) j * ucbhBonus H L j := by
  have h_unroll := eq_prod_smul_add_sum_learningRateWeight_pullCount_smul
    (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) (a := (s, a)) (ω := ω) (η := qLearningRate H)
    (x := fun k ↦ ucbhQValue M.meanReward L X Y k ω h s a - M.optQValue H h s a)
    (y := fun i ↦ (ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
        M.optValue H (h + 1) (Y i ω h.succ)) + (M.optValue H (h + 1) (Y i ω h.succ) -
          ∫ s', M.optValue H (h + 1) s' ∂(M.trans h (s, a))) +
        ucbhBonus H L (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) i ω + 1))
    (fun k ↦ by
      rw [ucbhQValue_add_one]
      split_ifs
      · rw [M.optQValue_def, smul_eq_mul, smul_eq_mul]
        ring
      · rfl) k
  have h_bonus := sum_range_ite_learningRateWeight_pullCount_smul
    (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) (a := (s, a)) (ω := ω) (qLearningRate H)
    (ucbhBonus H L) k
  simp only [smul_eq_mul] at h_unroll h_bonus
  rw [h_unroll, ← h_bonus, ucbhQValue_zero, visitSum, visitSum]
  simp only [mul_add, ite_add_zero, sum_add_distrib]
  ring

/-- The weighted bonuses add up to at least the last bonus and at most twice the last bonus. -/
private lemma sum_learningRateWeight_mul_ucbhBonus_mem_Icc (L : ℝ) (N : ℕ) :
    ∑ j ∈ Icc 1 N, learningRateWeight (qLearningRate H) N j * ucbhBonus H L j ∈
      Set.Icc (ucbhBonus H L N) (2 * ucbhBonus H L N) := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp
  have h1 := one_div_sqrt_le_sum_learningRateWeight_qLearningRate_div_sqrt H.cast_nonneg hN
  have h2 := sum_learningRateWeight_qLearningRate_div_sqrt_le (H := H) H.cast_nonneg hN
  have h_eq : ∑ j ∈ Icc 1 N, learningRateWeight (qLearningRate H) N j * ucbhBonus H L j =
      √(H ^ 3 * L) * ∑ j ∈ Icc 1 N, learningRateWeight (qLearningRate H) N j / √j := by
    rw [mul_sum]
    exact sum_congr rfl fun j _ ↦ by rw [ucbhBonus_eq_sqrt_div_sqrt]; ring
  rw [h_eq, ucbhBonus_eq_sqrt_div_sqrt]
  constructor
  · calc _ = √(H ^ 3 * L) * (1 / √N) := by ring
      _ ≤ _ := by gcongr
  · calc _ ≤ √(H ^ 3 * L) * (2 / √N) := by gcongr
      _ = _ := by ring

/-- The confidence event of UCB-H before the episode `k`: for every step `h` and every pair `p`, the
weighted sum over the previous visits of `p` of the deviations of `V*_{h+1}` at the next state from
its mean under `M.trans h p` is at most the bonus. -/
private def IsConfident (M : EpisodicMDP 𝓢 𝓐) (L : ℝ) (X : ℕ → Ω → Policy 𝓢 𝓐 H)
    (Y : ℕ → Ω → Fin (H + 1) → 𝓢) (k : ℕ) (ω : Ω) : Prop :=
  ∀ (h : Fin H) (p : 𝓢 × 𝓐), |visitSum X Y h p k ω fun i ↦ M.optValue H (h + 1) (Y i ω h.succ) -
      ∫ s, M.optValue H (h + 1) s ∂(M.trans h p)| ≤
    ucbhBonus H L (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)

/-- For rewards in `[0, 1]`, on the confidence event, the error of the action values lies between
the weighted sum of the errors of the values at the next states, and this sum plus `H` before the
first visit and three times the bonus [JABJ18, proof of Lemma 4.3]. -/
private lemma IsConfident.ucbhQValue_sub_optQValue_mem_Icc [Finite 𝓐] [Nonempty 𝓐]
    (hM : M.RewardsIn (Set.Icc 0 1)) {k : ℕ} {ω : Ω}
    (hω : IsConfident M L X Y k ω) (h : Fin H) (s : 𝓢) (a : 𝓐) :
    ucbhQValue M.meanReward L X Y k ω h s a - M.optQValue H h s a ∈ Set.Icc
      (visitSum X Y h (s, a) k ω fun i ↦
        ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
          M.optValue H (h + 1) (Y i ω h.succ))
      ((visitSum X Y h (s, a) k ω fun i ↦
        ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
          M.optValue H (h + 1) (Y i ω h.succ)) +
        (if pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω = 0 then (H : ℝ)
          else 0) +
        3 * ucbhBonus H L (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω)) := by
  have hH : (0 : ℝ) ≤ H := H.cast_nonneg
  have h_noise := abs_le.1 (hω h (s, a))
  set N := pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (s, a) k ω with hN
  have h_bonus := sum_learningRateWeight_mul_ucbhBonus_mem_Icc (H := H) L N
  have hQ := EpisodicMDP.optQValue_mem_Icc_zero_horizon hM h.isLt s a
  -- the initial value only matters before the first visit
  have h_init : (∏ j ∈ Icc 1 N, (1 - qLearningRate H j)) * (H - M.optQValue H h s a) ∈
      Set.Icc 0 (if N = 0 then (H : ℝ) else 0) := by
    split_ifs with hN0
    · simp [hN0, hQ.1, hQ.2]
    · rw [prod_one_sub_qLearningRate_eq_zero (by positivity) (Nat.one_le_iff_ne_zero.2 hN0)]
      simp
  rw [ucbhQValue_sub_optQValue_eq, ← hN]
  constructor <;> linarith [h_init.1, h_init.2, h_bonus.1, h_bonus.2, h_noise.1, h_noise.2]

/-- **Optimism** [JABJ18, proof of Lemma 4.3]: for rewards in `[0, 1]`, if the confidence event
holds before every episode `k < K`, the values of UCB-H are at least the optimal values before these
episodes. -/
private lemma optValue_le_ucbhValue [Finite 𝓐] [Nonempty 𝓐]
    (hM : M.RewardsIn (Set.Icc 0 1)) {K : ℕ} {ω : Ω}
    (hω : ∀ k < K, IsConfident M L X Y k ω) {k : ℕ} (hk : k < K) (h : ℕ) (s : 𝓢) :
    M.optValue H h s ≤ ucbhValue (ucbhQValue M.meanReward L X Y k ω) h s := by
  by_cases hh : h < H
  · rw [ucbhValue_fin _ ⟨h, hh⟩]
    refine le_min (EpisodicMDP.optValue_mem_Icc_zero_horizon hM h s).2 ?_
    rw [EpisodicMDP.optValue_of_lt hh]
    refine ciSup_mono (Set.finite_range _).bddAbove fun a ↦ ?_
    refine sub_nonneg.1 (le_trans ?_
      ((hω k hk).ucbhQValue_sub_optQValue_mem_Icc hM ⟨h, hh⟩ s a).1)
    refine sum_nonneg fun i hi ↦ ite_nonneg (mul_nonneg
      (learningRateWeight_qLearningRate_nonneg H.cast_nonneg _ _) (sub_nonneg.2 ?_)) le_rfl
    exact optValue_le_ucbhValue hM hω ((mem_range.1 hi).trans hk) (h + 1) _
  · rw [EpisodicMDP.optValue_of_le (not_lt.1 hh), ucbhValue_of_le _ (not_lt.1 hh)]
termination_by H - h

end Error

/-! ### The deviations of the suboptimality gaps -/

section Noise

variable [Finite 𝓢] [Finite 𝓐] [Nonempty 𝓢] [Nonempty 𝓐] {m𝓢 : MeasurableSpace 𝓢}
  {m𝓐 : MeasurableSpace 𝓐} [MeasurableSingletonClass 𝓢] [MeasurableSingletonClass 𝓐]
  {M : EpisodicMDP 𝓢 𝓐}

/-- The deviation at the step `h` of the suboptimality gap `V* - V^π` at the next state, in an
episode in which the policy `q.1 = π` visits the states `q.2`: its mean under the transition kernel
minus its value. -/
private noncomputable def gapNoise (M : EpisodicMDP 𝓢 𝓐) (h : Fin H)
    (q : Policy 𝓢 𝓐 H × (Fin (H + 1) → 𝓢)) : ℝ :=
  ∫ s, (M.optValue H (h + 1) s -
      M.value H (q.1.toKernel fun _ ↦ measurable_of_countable _) (h + 1) s)
    ∂(M.trans h (stepPair q.1 q.2 h)) -
  (M.optValue H (h + 1) (q.2 h.succ) -
    M.value H (q.1.toKernel fun _ ↦ measurable_of_countable _) (h + 1) (q.2 h.succ))

omit [Nonempty 𝓢] [MeasurableSingletonClass 𝓐] in
/-- For rewards in `[0, 1]`, this deviation is at most `H` in absolute value. -/
private lemma abs_gapNoise_le (hM : M.RewardsIn (Set.Icc 0 1)) (h : Fin H)
    (q : Policy 𝓢 𝓐 H × (Fin (H + 1) → 𝓢)) : |gapNoise M h q| ≤ H := by
  have hD := EpisodicMDP.optValue_sub_value_mem_Icc_zero_horizon (H := H)
    (π := q.1.toKernel fun _ ↦ measurable_of_countable _) hM (h + 1)
  have h1 := integral_mem_Icc_of_ae_mem_Icc (μ := M.trans h (stepPair q.1 q.2 h))
    (measurable_of_countable _).aemeasurable (.of_forall hD)
  have h2 := hD (q.2 h.succ)
  rw [gapNoise, abs_le]
  constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- The deviation of the suboptimality gap at the next state has mean zero in an episode. -/
private lemma integral_gapNoise {μ : Measure 𝓢} [IsProbabilityMeasure μ] (h : Fin H)
    (π : Policy 𝓢 𝓐 H) : ∫ τ, gapNoise M h (π, τ) ∂(M.statesKernel H μ π) = 0 := by
  simp only [gapNoise, stepPair_def]
  rw [integral_sub .of_finite .of_finite, M.integral_succ_statesKernel H μ π h fun s ↦
    M.optValue H (h + 1) s - M.value H (π.toKernel fun _ ↦ measurable_of_countable _) (h + 1) s,
    sub_self]

/-- For rewards in `[0, 1]`, in a run of any algorithm, the weighted deviations of the suboptimality
gaps add up to at most `√2 e H² √(K L)` with probability at least `1 - 2 exp (-L)`. -/
private lemma le_measureReal_sum_gapNoise_le {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    [IsProbabilityMeasure P] {μ : Measure 𝓢} [IsProbabilityMeasure μ] {O : ℕ → Ω → Unit}
    {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢} (hM : M.RewardsIn (Set.Icc 0 1))
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (L : ℝ) (K : ℕ) :
    1 - 2 * Real.exp (-L) ≤ P.real {ω | ∑ k ∈ range K, ∑ h : Fin H,
      (1 + (H : ℝ)⁻¹) ^ (h : ℕ) * gapNoise M h (X k ω, Y k ω) ≤
        √2 * Real.exp 1 * H ^ 2 * √(K * L)} := by
  have hlog : Real.log (2 / (2 * Real.exp (-L))) = L := by simp [div_mul_cancel_left₀]
  set g : Policy 𝓢 𝓐 H × (Fin (H + 1) → 𝓢) → ℝ := fun q ↦
    ∑ h : Fin H, (1 + (H : ℝ)⁻¹) ^ (h : ℕ) * gapNoise M h q with hg_def
  have hg (q) : g q ∈ Set.Icc (-(Real.exp 1 * H ^ 2)) (Real.exp 1 * H ^ 2) := by
    rw [Set.mem_Icc, ← abs_le]
    calc |g q| ≤ ∑ h : Fin H, |(1 + (H : ℝ)⁻¹) ^ (h : ℕ) * gapNoise M h q| :=
          abs_sum_le_sum_abs _ _
      _ ≤ ∑ _h : Fin H, Real.exp 1 * H := by
          refine sum_le_sum fun h _ ↦ ?_
          rw [abs_mul, abs_of_nonneg (by positivity)]
          exact mul_le_mul (Real.one_add_inv_pow_le_exp_of_le h.isLt.le) (abs_gapNoise_le hM h q)
            (abs_nonneg _) (Real.exp_pos 1).le
      _ = _ := by
          rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have h_mean (π : Policy 𝓢 𝓐 H) : ∫ τ, g (π, τ) ∂(M.statesKernel H μ π) = 0 := by
    rw [hg_def, integral_finsetSum _ fun _ _ ↦ .of_finite]
    exact sum_eq_zero fun h _ ↦ by rw [integral_const_mul, integral_gapNoise, mul_zero]
  rw [EpisodicMDP.statesEnv_def] at hr
  have h_azuma := hr.le_measureReal_abs_sum_integral_sub_le_bandit (g := fun _ ↦ g)
    (fun _ ↦ measurable_of_countable _) (fun _ ↦ hg) K (mul_pos two_pos (Real.exp_pos (-L)))
  refine h_azuma.trans (measureReal_mono (fun ω hω ↦ ?_) (measure_ne_top _ _))
  simp only [h_mean, zero_sub, sum_neg_distrib, abs_neg, hlog, sum_const, card_range,
    nsmul_eq_mul, Set.mem_ofPred_eq] at hω ⊢
  refine (le_abs_self _).trans (hω.trans_eq ?_)
  rw [show (K : ℝ) * (Real.exp 1 * H ^ 2 - -(Real.exp 1 * H ^ 2)) ^ 2 * L / 2 =
      (Real.exp 1 * H ^ 2) ^ 2 * (2 * (K * L)) by ring, Real.sqrt_mul (sq_nonneg _),
    Real.sqrt_sq (by positivity), Real.sqrt_mul zero_le_two]
  ring

end Noise

/-! ### The regret on the confidence event -/

section Regret

variable [Fintype 𝓢] [Fintype 𝓐] [Nonempty 𝓢] [Nonempty 𝓐] [DecidableEq 𝓢] [DecidableEq 𝓐]
  {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐} [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐] {mΩ : MeasurableSpace Ω} {P : Measure Ω} {O : ℕ → Ω → Unit}
  {X : ℕ → Ω → Policy 𝓢 𝓐 H} {Y : ℕ → Ω → Fin (H + 1) → 𝓢} {L : ℝ} {M : EpisodicMDP 𝓢 𝓐}

omit [Fintype 𝓢] [Nonempty 𝓢] [MeasurableSingletonClass 𝓐] in
/-- **One step of the regret of an episode of UCB-H**: on the confidence event, the gap between the
value of the table and the value of the policy at the state of the step `h` is at most the error of
the action value of the visited pair plus the gap `V* - V^π` at the next state and its deviation. -/
private lemma IsConfident.ucbhValue_sub_value_le [Finite 𝓢] (hM : M.RewardsIn (Set.Icc 0 1))
    {k : ℕ} {ω : Ω} (hω : IsConfident M L X Y k ω)
    (hX : X k ω = ucbhPolicy M.meanReward L X Y k ω) (h : Fin H) :
    ucbhValue (ucbhQValue M.meanReward L X Y k ω) h (Y k ω h.castSucc) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) h (Y k ω h.castSucc) ≤
      (visitSum X Y h (stepPair (X k ω) (Y k ω) h) k ω fun i ↦
        ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
          M.optValue H (h + 1) (Y i ω h.succ)) +
        (if pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (stepPair (X k ω) (Y k ω) h) k ω = 0
          then (H : ℝ) else 0) +
        3 * ucbhBonus H L (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h)
          (stepPair (X k ω) (Y k ω) h) k ω) +
        gapNoise M h (X k ω, Y k ω) + (M.optValue H (h + 1) (Y k ω h.succ) -
          M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1)
            (Y k ω h.succ)) := by
  have h_table := ucbhValue_le_ucbhQValue_ucbhPolicy (r := M.meanReward) (L := L) (π := X) (τ := Y)
    (k := k) (ω := ω) h (Y k ω h.castSucc)
  rw [← hX] at h_table
  have h_err := (hω.ucbhQValue_sub_optQValue_mem_Icc hM h (Y k ω h.castSucc)
    (X k ω h (Y k ω h.castSucc))).2
  have h_split := integral_sub (μ := M.trans h (stepPair (X k ω) (Y k ω) h))
    (f := M.optValue H (h + 1))
    (g := M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1))
    .of_finite .of_finite
  rw [EpisodicMDP.value_toKernel_fin, EpisodicMDP.qValue_def, gapNoise]
  rw [EpisodicMDP.optQValue_def] at h_err
  have h_pair : stepPair (X k ω) (Y k ω) h = (Y k ω h.castSucc, X k ω h (Y k ω h.castSucc)) :=
    stepPair_def _ _ _
  rw [h_pair] at h_split ⊢
  linarith

omit [Nonempty 𝓢] [Nonempty 𝓐] in
/-- The first visits and the bonuses contribute at most `S A H + 6 √2 √(H³ L S A K)` to the regret
at a step. -/
private lemma sum_ite_add_ucbhBonus_le (L : ℝ) (h : Fin H) (K : ℕ) (ω : Ω) :
    ∑ k ∈ range K, ((if pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h)
        (stepPair (X k ω) (Y k ω) h) k ω = 0 then (H : ℝ) else 0) +
      3 * ucbhBonus H L (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h)
        (stepPair (X k ω) (Y k ω) h) k ω)) ≤
      Fintype.card (𝓢 × 𝓐) * H +
        3 * (√(H ^ 3 * L) * (2 * √(2 * Fintype.card (𝓢 × 𝓐) * K))) := by
  rw [sum_add_distrib, ← mul_sum]
  gcongr
  · -- every pair is visited for the first time at most once
    rw [sum_comp_pullCount (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h)
      (fun n ↦ if n = 0 then (H : ℝ) else 0) K ω, ← nsmul_eq_mul, ← card_univ]
    refine sum_le_card_nsmul _ _ _ fun p _ ↦ ?_
    rw [sum_ite_eq']
    split_ifs <;> simp
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left (sum_inv_sqrt_max_one_pullCount_le_sqrt
      (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) ω K) (Real.sqrt_nonneg _))
    rw [mul_sum]
    refine sum_le_sum fun k _ ↦ ?_
    rw [ucbhBonus_eq_sqrt_div_sqrt, div_eq_mul_inv]
    rcases Nat.eq_zero_or_pos (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h)
      (stepPair (X k ω) (Y k ω) h) k ω) with hN | hN
    · rw [hN, Nat.cast_zero, Real.sqrt_zero, inv_zero, mul_zero]
      positivity
    · rw [max_eq_right (by exact_mod_cast hN)]

omit [Nonempty 𝓢] [MeasurableSingletonClass 𝓐] in
/-- **The recursion of the regret of UCB-H over the steps** [JABJ18, proof of Theorem 1]: on the
confidence event, the gaps between the values of the tables and the values of the policies at the
step `h`, summed over the episodes, are at most `1 + 1 / H` times the gaps at the next step, plus
the first visits, the bonuses and the deviations. -/
private lemma sum_ucbhValue_sub_value_castSucc_le (hM : M.RewardsIn (Set.Icc 0 1)) {K : ℕ} {ω : Ω}
    (hω : ∀ k < K, IsConfident M L X Y k ω)
    (hX : ∀ k < K, X k ω = ucbhPolicy M.meanReward L X Y k ω) (h : Fin H) :
    ∑ k ∈ range K, (ucbhValue (ucbhQValue M.meanReward L X Y k ω) h (Y k ω h.castSucc) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) h (Y k ω h.castSucc)) ≤
      Fintype.card (𝓢 × 𝓐) * H + 3 * (√(H ^ 3 * L) * (2 * √(2 * Fintype.card (𝓢 × 𝓐) * K))) +
        ∑ k ∈ range K, gapNoise M h (X k ω, Y k ω) +
        (1 + (H : ℝ)⁻¹) * ∑ k ∈ range K,
          (ucbhValue (ucbhQValue M.meanReward L X Y k ω) (h + 1) (Y k ω h.succ) -
            M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1)
              (Y k ω h.succ)) := by
  have hH : (0 : ℝ) < H := by exact_mod_cast h.pos
  have h_visit := sum_sum_learningRateWeight_qLearningRate_pullCount_mul_le
    (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) (ω := ω) hH (K := K)
    (φ := fun i ↦ ucbhValue (ucbhQValue M.meanReward L X Y i ω) (h + 1) (Y i ω h.succ) -
      M.optValue H (h + 1) (Y i ω h.succ))
    fun i hi ↦ sub_nonneg.2 (optValue_le_ucbhValue hM hω hi (h + 1) _)
  rw [one_div] at h_visit
  have h_first := sum_ite_add_ucbhBonus_le (X := X) (Y := Y) L h K ω
  -- the gap `V* - V^π` is nonnegative, so that multiplying it by `1 + 1 / H` increases it
  have h_gap : ∑ k ∈ range K, (M.optValue H (h + 1) (Y k ω h.succ) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1) (Y k ω h.succ)) ≤
      (1 + (H : ℝ)⁻¹) * ∑ k ∈ range K, (M.optValue H (h + 1) (Y k ω h.succ) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1) (Y k ω h.succ)) :=
    le_mul_of_one_le_left
      (sum_nonneg fun k _ ↦ (EpisodicMDP.optValue_sub_value_mem_Icc_zero_horizon hM _ _).1)
      (le_add_of_nonneg_right (by positivity))
  refine (sum_le_sum fun k hk ↦ (hω k (mem_range.1 hk)).ucbhValue_sub_value_le hM
    (hX k (mem_range.1 hk)) h).trans ?_
  simp only [visitSum, sum_add_distrib] at h_first ⊢
  have h_split : ∑ k ∈ range K,
        (ucbhValue (ucbhQValue M.meanReward L X Y k ω) (h + 1) (Y k ω h.succ) -
          M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1) (Y k ω h.succ)) =
      ∑ k ∈ range K, (ucbhValue (ucbhQValue M.meanReward L X Y k ω) (h + 1) (Y k ω h.succ) -
        M.optValue H (h + 1) (Y k ω h.succ)) +
      ∑ k ∈ range K, (M.optValue H (h + 1) (Y k ω h.succ) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (h + 1) (Y k ω h.succ)) := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun k _ ↦ by ring
  rw [h_split, mul_add]
  linarith

omit [MeasurableSingletonClass 𝓐] in
/-- **The regret of UCB-H on the confidence event** [JABJ18, proof of Theorem 1]: it is at most
`e H (S A H + 6 √2 √(H³ L S A K))` plus the weighted sum of the deviations. -/
private lemma regret_le_of_isConfident (hM : M.RewardsIn (Set.Icc 0 1)) {K : ℕ} {ω : Ω}
    (hω : ∀ k < K, IsConfident M L X Y k ω)
    (hX : ∀ k < K, X k ω = ucbhPolicy M.meanReward L X Y k ω) :
    M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤
      Real.exp 1 * (H * (Fintype.card (𝓢 × 𝓐) * H +
        3 * (√(H ^ 3 * L) * (2 * √(2 * Fintype.card (𝓢 × 𝓐) * K))))) +
      ∑ k ∈ range K, ∑ h : Fin H, (1 + (H : ℝ)⁻¹) ^ (h : ℕ) * gapNoise M h (X k ω, Y k ω) := by
  set c := Fintype.card (𝓢 × 𝓐) * H + 3 * (√(H ^ 3 * L) * (2 * √(2 * Fintype.card (𝓢 × 𝓐) * K)))
    with hc_def
  have hc : 0 ≤ c := by positivity
  have h_iter := Fin.le_sum_pow_mul_add_pow_mul (q := 1 + (H : ℝ)⁻¹) (by positivity)
    (u := fun h : Fin (H + 1) ↦ ∑ k ∈ range K,
      (ucbhValue (ucbhQValue M.meanReward L X Y k ω) h (Y k ω h) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) h (Y k ω h)))
    (c := fun h ↦ c + ∑ k ∈ range K, gapNoise M h (X k ω, Y k ω))
    fun h ↦ sum_ucbhValue_sub_value_castSucc_le hM hω hX h
  have h_last : ∑ k ∈ range K,
      (ucbhValue (ucbhQValue M.meanReward L X Y k ω) (Fin.last H) (Y k ω (Fin.last H)) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (Fin.last H)
          (Y k ω (Fin.last H))) = 0 :=
    sum_eq_zero fun k _ ↦ by
      rw [ucbhValue_of_le _ (Fin.val_last H).ge, EpisodicMDP.value_of_le (Fin.val_last H).ge,
        sub_zero]
  rw [h_last, mul_zero, add_zero] at h_iter
  -- the optimal value of the initial state is at most the value of the table
  have h_opt : M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤ ∑ k ∈ range K,
      (ucbhValue (ucbhQValue M.meanReward L X Y k ω) (0 : Fin (H + 1)) (Y k ω 0) -
        M.value H ((X k ω).toKernel fun _ ↦ measurable_of_countable _) (0 : Fin (H + 1))
          (Y k ω 0)) := by
    rw [EpisodicMDP.regret_def]
    exact sum_le_sum fun k hk ↦
      sub_le_sub_right (optValue_le_ucbhValue hM hω (mem_range.1 hk) 0 _) _
  refine (h_opt.trans h_iter).trans ?_
  rw [sum_comm (s := range K)]
  simp only [← mul_sum, mul_add _ c, sum_add_distrib]
  gcongr
  refine (sum_le_sum fun h _ ↦
    mul_le_mul_of_nonneg_right (Real.one_add_inv_pow_le_exp_of_le h.isLt.le) hc).trans_eq ?_
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-! ### The regret bound -/

variable {μ : Measure 𝓢} [IsProbabilityMeasure μ] [IsProbabilityMeasure P]

/-- For rewards in `[0, 1]` and `L ≥ 0`, in a run of any algorithm, the confidence event of UCB-H
fails before some episode `k < K` with probability at most `2 S A H K exp (-L)`. -/
private lemma measureReal_not_isConfident_le (hM : M.RewardsIn (Set.Icc 0 1))
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (hL : 0 ≤ L) (K : ℕ) :
    P.real {ω | ∃ k < K, ¬ IsConfident M L X Y k ω} ≤
      2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H * K * Real.exp (-L) := by
  have hlog : Real.log (2 / (2 * Real.exp (-L))) = L := by simp [div_mul_cancel_left₀]
  -- the deviation bound at a step and a pair, for the weights of the learning rate
  have h1 (q : Fin H × (𝓢 × 𝓐)) :=
    EpisodicMDP.measureReal_exists_lt_sqrt_lt_abs_sum_mul_sub_integral_statesEnv_le hr q.1 q.2 K
      (EpisodicMDP.optValue_mem_Icc_zero_horizon (H := H) hM (q.1 + 1))
      (fun N j ↦ learningRateWeight (qLearningRate H) N (j + 1))
      (mul_pos two_pos (Real.exp_pos (-L)))
  simp only [hlog, sub_zero] at h1
  -- the width of this bound is at most the bonus
  have h_width (h : Fin H) (N : ℕ) : H * √(L * (∑ j ∈ range N,
      learningRateWeight (qLearningRate H) N (j + 1) ^ 2) / 2) ≤ ucbhBonus H L N := by
    have hH : (1 : ℝ) ≤ H := by exact_mod_cast h.pos
    rcases Nat.eq_zero_or_pos N with rfl | hN
    · simp
    have h_sq := sum_learningRateWeight_qLearningRate_sq_le hH hN
    rw [range_eq_Ico, sum_Ico_add' (fun j ↦ learningRateWeight (qLearningRate H) N j ^ 2) 0 N 1,
      zero_add, Ico_add_one_right_eq_Icc, ucbhBonus_def]
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    calc _ ≤ (H : ℝ) ^ 2 * (L * (2 * H / N) / 2) := by gcongr
      _ = _ := by ring
  refine (measureReal_mono (fun ω hω ↦ ?_) (measure_ne_top _ _)).trans <|
    (measureReal_iUnion_fintype_le _).trans <| (sum_le_sum fun q _ ↦ h1 q).trans_eq ?_
  · obtain ⟨k, hk, hω⟩ := hω
    simp only [IsConfident, visitSum, not_forall, not_le] at hω
    obtain ⟨h, p, hω⟩ := hω
    exact Set.mem_iUnion.2 ⟨(h, p), k, hk, (h_width h _).trans_lt hω⟩
  · simp only [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring

/-- The arithmetic of the regret bound: with `n = S A`, a regret that is at most `K H` and at most
`e H (n H + 6 √2 √(H³ L n K)) + √2 e H² √(K L)` is at most `30 √(H⁵ n K L)`. -/
private lemma le_thirty_mul_sqrt {R : ℝ} {n H K : ℕ} (hn : 0 < n) (hH : 0 < H) (hL : 1 ≤ L)
    (hR : R ≤ K * H)
    (hR' : R ≤ Real.exp 1 * (H * (n * H + 3 * (√(H ^ 3 * L) * (2 * √(2 * n * K))))) +
      √2 * Real.exp 1 * H ^ 2 * √(K * L)) :
    R ≤ 30 * √(H ^ 5 * n * K * L) := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hH' : (1 : ℝ) ≤ H := by exact_mod_cast hH
  set B := √(H ^ 5 * n * K * L) with hB_def
  have hB : 0 ≤ B := Real.sqrt_nonneg _
  have h_base : (K : ℝ) * (n * H ^ 3) ≤ H ^ 5 * n * K * L := by
    calc (K : ℝ) * (n * H ^ 3) = H ^ 3 * n * K * 1 := by ring
      _ ≤ H ^ 5 * n * K * L := by gcongr; norm_num
  rcases le_total (K : ℝ) (n * H) with hK | hK
  · -- few episodes: the regret is at most `K H ≤ √(K n H³)`
    have : (K * H : ℝ) ≤ B := by
      refine Real.le_sqrt_of_sq_le ?_
      calc (K * H : ℝ) ^ 2 = (K * (K * H ^ 2) : ℝ) := by ring
        _ ≤ (K * (n * H * H ^ 2) : ℝ) := by gcongr
        _ = (K * (n * H ^ 3) : ℝ) := by ring
        _ ≤ _ := h_base
    linarith
  · have h1 : (H * (n * H) : ℝ) ≤ B := by
      refine Real.le_sqrt_of_sq_le ?_
      calc (H * (n * H) : ℝ) ^ 2 = (n * H * (n * H ^ 3) : ℝ) := by ring
        _ ≤ (K * (n * H ^ 3) : ℝ) := by gcongr
        _ ≤ _ := h_base
    have h2 : H * (√(H ^ 3 * L) * √(2 * n * K)) = √2 * B := by
      calc _ = √((H : ℝ) ^ 2) * (√(H ^ 3 * L) * √(2 * n * K)) := by rw [Real.sqrt_sq (by simp)]
        _ = √((H : ℝ) ^ 2 * (H ^ 3 * L * (2 * n * K))) := by
          rw [← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (sq_nonneg _)]
        _ = √(2 * (H ^ 5 * n * K * L)) := by congr 1; ring
        _ = √2 * B := Real.sqrt_mul zero_le_two _
    have h3 : (H : ℝ) ^ 2 * √(K * L) ≤ B := by
      rw [← Real.sqrt_sq (by positivity : (0 : ℝ) ≤ H ^ 2), ← Real.sqrt_mul (sq_nonneg _)]
      refine Real.sqrt_le_sqrt ?_
      calc ((H : ℝ) ^ 2) ^ 2 * (K * L) = H ^ 4 * 1 * K * L := by ring
        _ ≤ H ^ 5 * n * K * L := by gcongr; norm_num
    have h_sqrt : √2 ≤ 1.415 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
    have h_exp := Real.exp_one_lt_d9
    calc R ≤ Real.exp 1 * (H * (n * H)) + 6 * Real.exp 1 *
          (H * (√(H ^ 3 * L) * √(2 * n * K))) + √2 * Real.exp 1 * (H ^ 2 * √(K * L)) := by
          linarith
      _ ≤ Real.exp 1 * B + 6 * Real.exp 1 * (√2 * B) + √2 * Real.exp 1 * B := by
          rw [h2]
          gcongr
      _ = Real.exp 1 * (1 + 7 * √2) * B := by ring
      _ ≤ 2.7182818286 * (1 + 7 * 1.415) * B := by gcongr
      _ ≤ 30 * B := by gcongr; norm_num

/-- **Regret of UCB-H** for a general bonus parameter: in an episodic MDP `M` with rewards in
`[0, 1]`, `S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, for `1 ≤ L`, the regret at the
realized initial states after `K` episodes of UCB-H with the mean rewards of `M` and the bonus
`√(H³ L / t)` is at most `30 √(H⁵ S A K L)` with probability at least
`1 - (2 S A H K + 2) exp (-L)`. -/
theorem le_measureReal_regret_ucbh_le_of_one_le (hM : M.RewardsIn (Set.Icc 0 1)) (hL : 1 ≤ L)
    (hr : IsAlgEnvSeq O X Y (ucbh M.meanReward H L) (M.statesEnv H μ) P) (K : ℕ) :
    1 - (2 * Fintype.card 𝓢 * Fintype.card 𝓐 * H * K + 2) * Real.exp (-L) ≤
      P.real {ω | M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤
        30 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * L)} := by
  have h_conf := measureReal_not_isConfident_le hM hr (zero_le_one.trans hL) K
  have h_noise := le_measureReal_sum_gapNoise_le hM hr L K
  -- the regret is small when the confidence event holds and the deviations are small
  have h_sub : ∀ᵐ ω ∂P, ω ∈ {ω | ∑ k ∈ range K, ∑ h : Fin H, (1 + (H : ℝ)⁻¹) ^ (h : ℕ) *
        gapNoise M h (X k ω, Y k ω) ≤ √2 * Real.exp 1 * H ^ 2 * √(K * L)} →
      ω ∈ {ω | M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤
        30 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * L)} ∪
          {ω | ∃ k < K, ¬ IsConfident M L X Y k ω} := by
    filter_upwards [ae_forall_eq_ucbhPolicy hr] with ω hX hω
    by_cases h_all : ∃ k < K, ¬ IsConfident M L X Y k ω
    · exact Or.inr h_all
    · left
      push Not at h_all
      have h_le := EpisodicMDP.regret_le (H := H) (π := (X · ω)) (s := fun k ↦ Y k ω 0) (K := K) hM
      rcases Nat.eq_zero_or_pos H with rfl | hH
      · exact h_le.trans (by simp)
      have h_regret := (regret_le_of_isConfident hM h_all fun k _ ↦ hX k).trans
        (add_le_add_right hω _)
      have := le_thirty_mul_sqrt Fintype.card_pos hH hL h_le h_regret
      rw [Fintype.card_prod, Nat.cast_mul, ← mul_assoc] at this
      exact this
  linarith [(measureReal_mono_ae h_sub).trans (measureReal_union_le _ _)]

/-- The failure probability of UCB-H: for `n ≥ 2` and `0 < p < 1`, the bonus parameter
`L = 4 log (n / p)` is at least `1`, and `(2 n + 2) exp (-L) ≤ p`. -/
private lemma one_le_four_mul_log_and_mul_exp_le {n p : ℝ} (hn : 2 ≤ n) (hp : 0 < p) (hp1 : p < 1) :
    1 ≤ 4 * Real.log (n / p) ∧ (2 * n + 2) * Real.exp (-(4 * Real.log (n / p))) ≤ p := by
  have hnp : 2 ≤ n / p := hn.trans (le_div_self (by linarith) hp hp1.le)
  have h_exp : Real.exp (-(4 * Real.log (n / p))) = (p / n) ^ 4 := by
    rw [← mul_neg, ← Real.log_inv, inv_div, ← Real.exp_log (div_pos hp (by linarith : 0 < n)),
      ← Real.exp_natCast_mul, Real.log_exp]
    norm_num
  constructor
  · linarith [Real.log_le_log two_pos hnp, Real.log_two_gt_d9]
  · rw [h_exp, div_pow, ← mul_div_assoc, div_le_iff₀ (by positivity)]
    have h1 : 2 * n + 2 ≤ n ^ 4 := by nlinarith [sq_nonneg (n ^ 2 - 4), sq_nonneg (n - 2)]
    have h2 : p ^ 4 ≤ p := pow_le_of_le_one hp.le hp1.le (by norm_num)
    calc (2 * n + 2) * p ^ 4 ≤ n ^ 4 * p := by gcongr
      _ = p * n ^ 4 := mul_comm _ _

/-- **Regret of UCB-H** [JABJ18, Theorem 1]: in an episodic MDP `M` with rewards in `[0, 1]`,
`S = card 𝓢` states, `A = card 𝓐` actions and horizon `H`, let `p > 0` and `ι = log (S A K H / p)`.
With probability at least `1 - p`, the regret at the realized initial states after `K` episodes of
UCB-H with the mean rewards of `M` and the bonus parameter `4 ι`, that is, with the bonus
`2 √(H³ ι / t)`, is at most `60 √(H⁵ S A K ι)`. -/
theorem one_sub_le_measureReal_regret_ucbh_le (hM : M.RewardsIn (Set.Icc 0 1)) (K : ℕ) {p ι : ℝ}
    (hp : 0 < p) (hι : ι = Real.log (Fintype.card 𝓢 * Fintype.card 𝓐 * K * H / p))
    (hr : IsAlgEnvSeq O X Y (ucbh M.meanReward H (4 * ι)) (M.statesEnv H μ) P) :
    1 - p ≤ P.real {ω | M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤
      60 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * ι)} := by
  rcases le_or_gt 1 p with hp1 | hp1
  · exact (sub_nonpos.2 hp1).trans measureReal_nonneg
  rcases le_or_gt 2 (Fintype.card 𝓢 * Fintype.card 𝓐 * K * H) with hn | hn
  · obtain ⟨hL, h_exp⟩ := one_le_four_mul_log_and_mul_exp_le
      (n := Fintype.card 𝓢 * Fintype.card 𝓐 * K * H) (by exact_mod_cast hn) hp hp1
    rw [← hι] at hL h_exp
    have h_sqrt : 30 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * (4 * ι)) =
        60 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * ι) := by
      rw [show (H : ℝ) ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * (4 * ι) =
        2 ^ 2 * (H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * ι) by ring,
        Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq zero_le_two]
      ring
    rw [← h_sqrt]
    refine le_trans ?_ (le_measureReal_regret_ucbh_le_of_one_le hM hL hr K)
    refine sub_le_sub_left (le_of_eq_of_le ?_ h_exp) 1
    ring
  · -- there is no step to play, or there is only one action: the regret is zero
    have h_zero (ω : Ω) : M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤ 0 := by
      rcases Nat.eq_zero_or_pos (K * H) with hKH | hKH
      · exact (EpisodicMDP.regret_le hM).trans_eq (by exact_mod_cast hKH)
      · have hA : Fintype.card 𝓐 ≤ 1 := by
          have hS := Fintype.card_pos (α := 𝓢)
          by_contra! hA
          refine hn.not_ge ?_
          calc 2 = 1 * 2 * 1 := by norm_num
            _ ≤ Fintype.card 𝓢 * Fintype.card 𝓐 * (K * H) := by gcongr <;> assumption
            _ = _ := by rw [mul_assoc _ K]
        have := Fintype.card_le_one_iff_subsingleton.1 hA
        rw [EpisodicMDP.regret_of_subsingleton]
    have h_univ : {ω | M.regret H (X · ω) (fun k ↦ Y k ω 0) K ≤
        60 * √(H ^ 5 * Fintype.card 𝓢 * Fintype.card 𝓐 * K * ι)} = Set.univ :=
      Set.eq_univ_of_forall fun ω ↦ (h_zero ω).trans (by positivity)
    rw [h_univ, probReal_univ]
    linarith

end Regret

end LMLExplore.ReinforcementLearning
