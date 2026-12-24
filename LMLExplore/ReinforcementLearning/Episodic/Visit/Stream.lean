/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import LMLExplore.MarkovDecisionProcess.Episodic.EpisodeEnv
public import LMLExplore.ReinforcementLearning.EmpiricalTransitions
public import LMLExplore.ReinforcementLearning.Generative.Episodic.Basic
public import LMLExplore.SequentialLearning.FlattenSteps

import LMLExplore.Probability.HasLaw
import LMLExplore.SequentialLearning.Algorithm

/-!
# The stream model of the visits of episodes

A learner plays episodes of an episodic MDP `M` with horizon `H`, choosing an `H`-step policy at the
start of each episode from the previous ones. The next state observed when the step `h` of an
episode visits the state-action pair `p` is drawn from `M.trans h p`. This file proves that the next
states observed at the visits of `p` by the step `h`, in the order of the episodes, are the first
draws of a stream of independent variables with law `M.trans h p`, independent across the keys
`(h, p)`: the samples of the generative model `streamMeasure (M.generativeKernel H)`. The policy of
an episode decides which streams it reads, but does not change their law. A concentration bound for
independent draws, uniform over the number of draws, is therefore a confidence bound for the
empirical transition kernels of the run, at all episodes. This is where the confidence events of
optimistic algorithms for episodic MDPs come from.

An episode visits `H` pairs, and its states are not independent, so that the episodes are first cut
into their steps: the steps of all episodes, listed one after the other, are a run of some algorithm
against the stochastic bandit `Environment.bandit (M.generativeKernel H)`, whose arms are the keys
`(h, p)` (`LMLExplore/SequentialLearning/FlattenSteps.lean`).

The results are stated for the two environments of episodes:
* in `M.statesEnv H μ`, the learner observes the states, and the streams are those of the next
  states;
* in `M.episodeEnv H μ`, it also observes the rewards, and the streams are those of the pairs of the
  reward of a step and of the next state, with law `M.reward h p ⊗ M.trans h p`.

If the transitions are stationary, that is if `M.trans h` is the same kernel `T` for all steps
`h < H`, the visits of `p` by all the steps read a single stream of law `T p`: the steps of all
episodes of `M.statesEnv H μ` are a run against `Environment.bandit T`, whose arms are the
state-action pairs. If the rewards also have the same kernel `R` at all steps `h < H`, those of
`M.episodeEnv H μ` are a run against `Environment.bandit (R ×ₖ T)`. The results of
`LMLExplore/SequentialLearning/SumRewards.lean` on the rewards of a bandit apply to these runs,
whose first `k * H` rounds are the steps of the first `k` episodes.

For the policies `X k` and the state sequences `Y k` of the episodes, the number of visits of `p`
by the step `h` before the episode `k` is
`pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k`, and `armObs` lists the outcomes of these
visits. The state space is finite and the action space countable, with measurable singletons.

## Main statements

In the namespace `Learning.MDP.Episodic.EpisodicMDP`:

* `exists_isAlgEnvSeq_bandit_statesEnv`, `exists_isAlgEnvSeq_bandit_episodeEnv`: the steps of the
  episodes are a run against the bandit with arms `(h, p)`.
* `exists_isAlgEnvSeq_bandit_statesEnv_of_trans_eq`,
  `exists_isAlgEnvSeq_bandit_episodeEnv_of_reward_eq_of_trans_eq`: for stationary transitions, and
  stationary rewards if they are observed, the steps are a run against the bandit with arms `p`.
* `hasLaw_rewardByCount_statesEnv`, `hasLaw_rewardByCount_episodeEnv`: the table of the outcomes of
  the visits of all keys, completed by an independent stream, has the law of the stream model.
* `measure_exists_pullCount_armObs_statesEnv_pi_le`,
  `measure_exists_pullCount_armObs_episodeEnv_pi_le`: the probability that an event about the
  outcomes of the visits of all keys holds before some episode is at most its probability in the
  stream model.
* `measure_exists_lt_pullCount_armObs_statesEnv_le`,
  `measure_exists_lt_pullCount_armObs_episodeEnv_le`: the same for one key, up to a horizon.
* `measure_exists_lt_stepEmpTrans_statesEnv_le`, `measure_exists_lt_pooledEmpTrans_statesEnv_le`:
  the same for the empirical transition kernel of a step, and for the empirical kernel pooled over
  the steps, compared to the empirical laws of independent samples.
* `measureReal_exists_lt_pullCount_armObs_statesEnv_le_mul`: the union bound over the number of
  visits that turns a deviation bound for `N` independent samples into a bound for the states that
  follow the visits of a pair by a step, at all episodes;
  `measureReal_exists_lt_stepEmpTrans_statesEnv_le_mul` is its form for the empirical transition
  kernel of the step.
* `measureReal_exists_lt_sqrt_lt_abs_sum_mul_sub_integral_statesEnv_le`: the resulting confidence
  event for weighted sums of a bounded function over the visits of a pair by a step.
* `measureReal_exists_lt_sqrt_lt_abs_integral_sub_stepEmpTrans_statesEnv_le`,
  `measureReal_exists_lt_sqrt_le_tvDist_stepEmpTrans_statesEnv_le`,
  `measureReal_exists_lt_sqrt_add_le_abs_measureReal_singleton_sub_stepEmpTrans_statesEnv_le`:
  the confidence events for the next-state means of a bounded function, for the
  transitions in total variation, and for the probabilities of all the next states.

## Implementation notes

The stream model of the visits of `(h, p)` within the observed state sequences is that of the
formalization entropy-mdp (`github.com/RemyDegenne/entropy-mdp`, file `Visits.lean`, by Rémy
Degenne, Apache 2.0) of [EV26]. The proof through a bandit over the steps is different.

## References

* [EV26] A. Essakine and C. Vernade, *Tight sample complexity bounds for entropic best policy
  identification*, COLT 2026, arXiv:2605.13717.
-/

public section

open MeasureTheory ProbabilityTheory Learning Bandits Finset LMLExplore

namespace Learning.MDP.Episodic.EpisodicMDP

variable {𝓢 𝓐 : Type*} {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐}
  [Nonempty 𝓢] [Finite 𝓢] [Countable 𝓐] [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐] [Nonempty 𝓐] {M : EpisodicMDP 𝓢 𝓐} {H : ℕ} {μ : Measure 𝓢}
  [IsProbabilityMeasure μ] {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
  {O : ℕ → Ω → Unit} {X : ℕ → Ω → Policy 𝓢 𝓐 H}

/-! ### The steps of an episode -/

/-- In an episode of the `H`-step policy `π`, the reward of the step `h` and the next state have
conditional law `M.reward h ⊗ M.trans h` at the state-action pair of the step `h`, given this pair
and the state-action pairs, rewards and next states of the previous steps. -/
lemma hasCondDistrib_step_episodeKernel (M : EpisodicMDP 𝓢 𝓐) (μ : Measure 𝓢)
    [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) (h : Fin H) :
    HasCondDistrib (fun e ↦ (e.2 h, e.1 h.succ))
      (fun e ↦ ((fun j : Set.Iio h ↦
          (((j : Fin H), stepPair π e.1 j), (e.2 j, e.1 (j : Fin H).succ))),
        (h, stepPair π e.1 h)))
      ((M.generativeRewardKernel H ×ₖ M.generativeKernel H).prodMkLeft _)
      (M.episodeKernel H μ π) := by
  have hπ (j : Fin H) : Measurable (π j) := measurable_of_countable _
  have hc := hasCondDistrib_episodeLaw (M := M) (μ := μ) (π := π.toKernel hπ) h
  have hlt (j : Set.Iio h) : ((j : Fin H) : ℕ) < h := Set.mem_Iio.1 j.property
  -- the conditioning variable is a function of the states and the rewards of the past
  have hf : Measurable fun q : (Fin (h + 1) → 𝓢) × (Fin h → ℝ) ↦
      ((fun j : Set.Iio h ↦ (((j : Fin H), (q.1 ⟨j, (hlt j).trans h.val.lt_succ_self⟩,
          π j (q.1 ⟨j, (hlt j).trans h.val.lt_succ_self⟩))),
            (q.2 ⟨j, hlt j⟩, q.1 ⟨j + 1, Nat.succ_lt_succ (hlt j)⟩))),
        (h, (q.1 (Fin.last h), π h (q.1 (Fin.last h))))) := by fun_prop
  have h_ker : (((M.reward h ×ₖ M.trans h) ∘ₖ (Kernel.id ×ₖ π.toKernel hπ h)).comap
      (fun τ : Fin (h + 1) → 𝓢 ↦ τ (Fin.last h)) (measurable_pi_apply _)).prodMkRight
        (Fin h → ℝ) =
      ((M.generativeRewardKernel H ×ₖ M.generativeKernel H).prodMkLeft _).comap _ hf := by
    ext q : 1
    simp only [Kernel.prodMkRight_apply, Kernel.comap_apply, Kernel.prodMkLeft_apply,
      Policy.toKernel_def, Kernel.comp_id_prod_deterministic_apply, Policy.extend_fin,
      Kernel.prod_apply, generativeRewardKernel_apply, generativeKernel_apply]
  rw [h_ker] at hc
  rw [episodeKernel_apply]
  simp only [stepPair_def]
  -- the function of `hf` at the past states and rewards is the conditioning variable by definition
  exact hc.comp_right

/-- In an episode of the `H`-step policy `π`, the state after the step `h` has conditional law
`M.trans h` at the state-action pair of the step `h`, given this pair and the state-action pairs and
next states of the previous steps. -/
lemma hasCondDistrib_step_statesKernel (M : EpisodicMDP 𝓢 𝓐) (μ : Measure 𝓢)
    [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) (h : Fin H) :
    HasCondDistrib (fun τ ↦ τ h.succ)
      (fun τ ↦ ((fun j : Set.Iio h ↦ (((j : Fin H), stepPair π τ j), τ (j : Fin H).succ)),
        (h, stepPair π τ h)))
      ((M.generativeKernel H).prodMkLeft _) (M.statesKernel H μ π) := by
  have hlaw : HasLaw Prod.fst (M.statesKernel H μ π) (M.episodeKernel H μ π) :=
    ⟨measurable_fst.aemeasurable, by
      rw [← map_fst_episodeKernel, Kernel.map_apply _ measurable_fst]⟩
  -- forget the rewards, in the outcome of the step `h` and in the past
  have hc := (hasCondDistrib_step_episodeKernel M μ π h).snd
  have hf : Measurable fun q : (Set.Iio h → (Fin H × (𝓢 × 𝓐)) × (ℝ × 𝓢)) × (Fin H × (𝓢 × 𝓐)) ↦
      ((fun j ↦ ((q.1 j).1, (q.1 j).2.2)), q.2) := by fun_prop
  have h_ker : ((M.generativeRewardKernel H ×ₖ M.generativeKernel H).prodMkLeft
      (Set.Iio h → (Fin H × (𝓢 × 𝓐)) × (ℝ × 𝓢))).snd =
        ((M.generativeKernel H).prodMkLeft _).comap _ hf := by
    rw [Kernel.snd_prodMkLeft, Kernel.snd_prod]
    ext q : 1
    simp only [Kernel.prodMkLeft_apply, Kernel.comap_apply]
  rw [h_ker] at hc
  exact hc.comp_right.of_comp_hasLaw hlaw (measurable_of_countable _).aemeasurable
    (measurable_pi_apply _).aemeasurable

/-! ### Episodes without steps

With the horizon `H = 0` there are no keys, and the stream model is trivial. -/

/-- Without keys, the predicate `q` has only one instance, and it holds with probability `0` or `1`
in all models. -/
private lemma measure_exists_le_of_isEmpty {κ 𝓩 Ω Ω' : Type*} [IsEmpty κ] [MeasurableSpace Ω]
    [MeasurableSpace Ω'] {P : Measure Ω} [IsProbabilityMeasure P] {Q : Measure Ω'}
    [IsProbabilityMeasure Q] (q : (s : κ → ℕ) → ((p : κ) → Fin (s p) → 𝓩) → Prop)
    (s : ℕ → Ω → κ → ℕ) (y : (k : ℕ) → (ω : Ω) → (p : κ) → Fin (s k ω p) → 𝓩)
    (x : Ω' → (s : κ → ℕ) → (p : κ) → Fin (s p) → 𝓩) :
    P {ω | ∃ k, q (s k ω) (y k ω)} ≤ Q {ω' | ∃ s, q s (x ω' s)} := by
  by_cases h : ∃ s y, q s y
  · obtain ⟨s₀, y₀, h₀⟩ := h
    have huniv : {ω' | ∃ s, q s (x ω' s)} = Set.univ :=
      Set.eq_univ_of_forall fun ω' ↦ ⟨s₀, by rwa [Subsingleton.elim (x ω' s₀) y₀]⟩
    rw [huniv, measure_univ]
    exact prob_le_one
  · push Not at h
    simp [h]

/-! ### The steps of the episodes are a bandit run -/

variable [IsProbabilityMeasure P]

section StatesEnv

variable {Y : ℕ → Ω → Fin (H + 1) → 𝓢} {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}

/-- **The steps of the episodes are a bandit run, for observed states.** In a run of any algorithm
in `M.statesEnv H μ`, the keys `(h, (s_h, a_h))` and the next states `s_{h+1}` of the steps of all
episodes, listed one after the other, are a run of some algorithm against the stochastic bandit
whose arms are the keys, and whose arm `(h, p)` has law `M.trans h p`. -/
theorem exists_isAlgEnvSeq_bandit_statesEnv [NeZero H]
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) :
    ∃ alg', IsAlgEnvSeq (noObs Ω)
      (flattenSteps fun k (h : Fin H) ω ↦ (h, stepPair (X k ω) (Y k ω) h))
      (flattenSteps fun k (h : Fin H) ω ↦ Y k ω h.succ) alg'
      (Environment.bandit (M.generativeKernel H)) P := by
  rw [statesEnv_def] at hr
  exact hr.exists_flattenSteps_bandit (key := fun h q ↦ (h, stepPair q.1 q.2 h))
    (out := fun h τ ↦ τ h.succ) (fun h ↦ measurable_const.prodMk (measurable_stepPair h))
    (fun h ↦ measurable_pi_apply _) (hasCondDistrib_step_statesKernel M μ)

/-- **The steps of the episodes are a bandit run, for observed states and stationary transitions.**
If `M.trans h = T` for all steps `h < H`, then in a run of any algorithm in `M.statesEnv H μ`, the
state-action pairs `(s_h, a_h)` and the next states `s_{h+1}` of the steps of all episodes, listed
one after the other, are a run of some algorithm against the stochastic bandit `T`, whose arms are
the state-action pairs. -/
theorem exists_isAlgEnvSeq_bandit_statesEnv_of_trans_eq [NeZero H] {T : Kernel (𝓢 × 𝓐) 𝓢}
    [IsMarkovKernel T] (hT : ∀ h : Fin H, M.trans h = T)
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) :
    ∃ alg', IsAlgEnvSeq (noObs Ω) (flattenSteps fun k (h : Fin H) ω ↦ stepPair (X k ω) (Y k ω) h)
      (flattenSteps fun k (h : Fin H) ω ↦ Y k ω h.succ) alg' (Environment.bandit T) P := by
  obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_statesEnv hr
  simpa only [comp_flattenSteps Prod.snd] using
    h'.exists_comp_action_bandit measurable_snd fun ⟨h, p⟩ ↦ by
      rw [generativeKernel_apply, hT]

variable [DecidableEq 𝓢] [DecidableEq 𝓐]

/-- **The streams of the next states.** Take a run of any algorithm in `M.statesEnv H μ`, and an
independent stream of law `streamMeasure (M.generativeKernel H)`. The table whose entry
`(i, (h, p))` is the state that follows the `(i + 1)`-th visit of `p` by the step `h` of an episode,
and the entry `(i + 1, (h, p))` of the stream if there is no such visit, has the law
`streamMeasure (M.generativeKernel H)`: its entries are independent, and those of `(h, p)` have law
`M.trans h p`. -/
theorem hasLaw_rewardByCount_statesEnv (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) :
    HasLaw (fun (ω : Ω × (ℕ → Fin H × (𝓢 × 𝓐) → 𝓢)) i (p : Fin H × (𝓢 × 𝓐)) ↦
      rewardByCount (fun k ω ↦ stepPair (X k ω) (Y k ω) p.1) (fun k ω ↦ Y k ω p.1.succ) p.2 (i + 1)
        (ω.1, fun j a ↦ ω.2 j (p.1, a))) (streamMeasure (M.generativeKernel H))
      (P.prod (streamMeasure (M.generativeKernel H))) := by
  rcases Nat.eq_zero_or_pos H with rfl | hH
  · exact hasLaw_of_subsingleton_codomain _ _ _
  · have : NeZero H := ⟨hH.ne'⟩
    obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_statesEnv hr
    exact hasLaw_rewardByCount_streamMeasure_of_flattenSteps h'

/-- **Joint transfer at the visits of the episodes, for observed states.** In a run of any algorithm
in `M.statesEnv H μ`, the probability that `q` holds before some episode, for the numbers of
previous visits of all state-action pairs by all steps and the states that follow these visits, is
at most the probability that `q s (fun p ↦ (X₀ p, …, X_{s p - 1} p))` holds for some numbers of
visits `s : Fin H × (𝓢 × 𝓐) → ℕ`, for independent draws `X i (h, p)` of law `M.trans h p`. The
predicate `q` need not be measurable. -/
theorem measure_exists_pullCount_armObs_statesEnv_pi_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P)
    (q : (s : Fin H × (𝓢 × 𝓐) → ℕ) → ((p : Fin H × (𝓢 × 𝓐)) → Fin (s p) → 𝓢) → Prop) :
    P {ω | ∃ k, q (fun p ↦ pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) p.1) p.2 k ω)
      (fun p ↦ armObs (fun i ω ↦ stepPair (X i ω) (Y i ω) p.1) (fun i ω ↦ Y i ω p.1.succ) p.2 k
        ω)} ≤
      streamMeasure (M.generativeKernel H)
        {x | ∃ s : Fin H × (𝓢 × 𝓐) → ℕ, q s (fun p i ↦ x i p)} := by
  rcases Nat.eq_zero_or_pos H with rfl | hH
  · exact measure_exists_le_of_isEmpty q _ _ _
  · have : NeZero H := ⟨hH.ne'⟩
    obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_statesEnv hr
    exact measure_exists_pullCount_armObs_pi_le_of_flattenSteps h' q

/-- **Transfer of the next states at the visits of a state-action pair by a step.** In a run of any
algorithm in `M.statesEnv H μ`, the probability that `q` holds before some episode `k < n`, for the
number of previous episodes whose step `h` visits `p` and the states that follow these visits, is at
most the probability that `q s (X₀, …, X_{s-1})` holds for some `s < n`, for the independent samples
`X i` of law `M.trans h p` of the key `(h, p)` in the generative model. -/
theorem measure_exists_lt_pullCount_armObs_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    (q : (s : ℕ) → (Fin s → 𝓢) → Prop) :
    P {ω | ∃ k < n, q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
      (armObs (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (fun i ω ↦ Y i ω h.succ) p k ω)} ≤
      streamMeasure (M.generativeKernel H) {x | ∃ s < n, q s (fun i ↦ x i (h, p))} := by
  have : NeZero H := ⟨h.pos.ne'⟩
  obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_statesEnv hr
  exact measure_exists_lt_pullCount_armObs_le_of_flattenSteps h' h p n q

/-- **Union bound over the number of visits.** If a predicate `q N` holds with probability at most
`δ` for `N` independent samples of law `M.trans h p`, for every `N < n`, then in a run of any
algorithm in `M.statesEnv H μ`, the probability that `q` holds before some episode `k < n`, for the
number of previous episodes whose step `h` visits `p` and the states that follow these visits, is at
most `n * δ`. -/
theorem measureReal_exists_lt_pullCount_armObs_statesEnv_le_mul
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    {q : (s : ℕ) → (Fin s → 𝓢) → Prop} {δ : ℝ}
    (hq : ∀ N < n, (streamMeasure (M.generativeKernel H)).real {x | q N fun i ↦ x i (h, p)} ≤ δ) :
    P.real {ω | ∃ k < n, q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
      (armObs (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (fun i ω ↦ Y i ω h.succ) p k ω)} ≤
      n * δ := by
  have h_sub : {x | ∃ N < n, q N fun i ↦ x i (h, p)} ⊆
      ⋃ N ∈ range n, {x : ℕ → Fin H × (𝓢 × 𝓐) → 𝓢 | q N fun i ↦ x i (h, p)} := fun x ⟨N, hN, hx⟩ ↦
    Set.mem_iUnion₂.2 ⟨N, mem_range.2 hN, hx⟩
  calc _ ≤ (streamMeasure (M.generativeKernel H)).real {x | ∃ N < n, q N fun i ↦ x i (h, p)} :=
        ENNReal.toReal_mono (measure_ne_top _ _)
          (measure_exists_lt_pullCount_armObs_statesEnv_le hr h p n q)
    _ ≤ ∑ N ∈ range n, (streamMeasure (M.generativeKernel H)).real {x | q N fun i ↦ x i (h, p)} :=
        (measureReal_mono h_sub (measure_ne_top _ _)).trans (measureReal_biUnion_finset_le _ _)
    _ ≤ ∑ _N ∈ range n, δ := sum_le_sum fun N hN ↦ hq N (mem_range.1 hN)
    _ = n * δ := by simp

omit [Nonempty 𝓢] [Nonempty 𝓐] [IsProbabilityMeasure P] in
/-- The empirical transition kernel of the step `h` at a visited pair `p` is the empirical law of
the states that follow the visits of `p`. -/
private lemma setOf_exists_lt_stepEmpTrans_subset (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    (q : ℕ → Measure 𝓢 → Prop) :
    {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) (stepEmpTrans X Y h k ω p)} ⊆
      {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
        q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
          (TauCeti.Probability.empiricalFiniteMeasure (armObs
            (fun i ω ↦ stepPair (X i ω) (Y i ω) h) (fun i ω ↦ Y i ω h.succ) p k ω) :
              Measure 𝓢)} := by
  rintro ω ⟨k, hk, hne, hq⟩
  rw [stepEmpTrans_apply, empiricalLaw_eq_empiricalFiniteMeasure_armObs
    (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) (Y := fun i ω ↦ Y i ω h.succ) hne] at hq
  exact ⟨k, hk, hne, hq⟩

/-- **Transfer of the empirical transitions of a step.** In a run of any algorithm in
`M.statesEnv H μ`, the probability that `q` holds before some episode `k < n` such that the step `h`
of a previous episode visits `p`, for the number of these visits and the empirical transition kernel
of the step `h` at `p`, is at most the probability that `q` holds for some `0 < s < n` and the
empirical law of `s` independent samples of law `M.trans h p`. -/
theorem measure_exists_lt_stepEmpTrans_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    (q : ℕ → Measure 𝓢 → Prop) :
    P {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) (stepEmpTrans X Y h k ω p)} ≤
      streamMeasure (M.generativeKernel H)
        {x | ∃ s < n, s ≠ 0 ∧ q s (empiricalKernel s x (h, p))} := by
  simp only [empiricalKernel_apply]
  exact (measure_mono (setOf_exists_lt_stepEmpTrans_subset h p n q)).trans
    (measure_exists_lt_pullCount_armObs_statesEnv_le hr h p n
      fun s y ↦ s ≠ 0 ∧ q s (TauCeti.Probability.empiricalFiniteMeasure y : Measure 𝓢))

/-- **Union bound over the number of visits, for the empirical transitions.** If a predicate `q N`
holds with probability at most `δ` for the empirical law of `N` independent samples of law
`M.trans h p`, for every `0 < N < n`, then in a run of any algorithm in `M.statesEnv H μ`, the
probability that `q` holds before some episode `k < n` such that the step `h` of a previous episode
visits `p`, for the number of these visits and the empirical transition kernel of the step `h` at
`p`, is at most `n * δ`. -/
theorem measureReal_exists_lt_stepEmpTrans_statesEnv_le_mul
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    {q : ℕ → Measure 𝓢 → Prop} {δ : ℝ} (hδ : 0 ≤ δ)
    (hq : ∀ N < n, N ≠ 0 →
      (streamMeasure (M.generativeKernel H)).real {x | q N (empiricalKernel N x (h, p))} ≤ δ) :
    P.real {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) (stepEmpTrans X Y h k ω p)} ≤
      n * δ := by
  refine (measureReal_mono (setOf_exists_lt_stepEmpTrans_subset h p n q)
    (measure_ne_top _ _)).trans (measureReal_exists_lt_pullCount_armObs_statesEnv_le_mul hr h p n
      (q := fun s y ↦ s ≠ 0 ∧ q s (TauCeti.Probability.empiricalFiniteMeasure y : Measure 𝓢))
      fun N hN ↦ ?_)
  rcases eq_or_ne N 0 with rfl | hN0
  · simpa using hδ
  · simpa only [hN0, ne_eq, not_false_eq_true, true_and, empiricalKernel_apply] using hq N hN hN0

/-- **Confidence event for weighted sums over the visits of a step.** In a run of any algorithm in
`M.statesEnv H μ`, let `f` have values in `[l, u]`, and let `N_k` be the number of episodes before
`k` whose step `h` visits `p`. Give the weight `w N_k N_i` to the state that follows the visit of an
episode `i < k`. For `δ > 0`, the probability that before some episode `k < n`, the weighted sum of
the deviations of `f` at these states from its mean under `M.trans h p` exceeds
`(u - l) √(log (2 / δ) (∑_{j < N_k} (w N_k j)²) / 2)` in absolute value is at most `n * δ`. -/
theorem measureReal_exists_lt_sqrt_lt_abs_sum_mul_sub_integral_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    {f : 𝓢 → ℝ} {l u : ℝ} (hf : ∀ s, f s ∈ Set.Icc l u) (w : ℕ → ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ) :
    P.real {ω | ∃ k < n, (u - l) * √(Real.log (2 / δ) *
        (∑ j ∈ range (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω),
          w (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) j ^ 2) / 2) <
      |∑ i ∈ range k, if stepPair (X i ω) (Y i ω) h = p then
        w (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
            (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p i ω) *
          (f (Y i ω h.succ) - ∫ s, f s ∂(M.trans h p)) else 0|} ≤ n * δ := by
  refine (measureReal_mono ?_ (measure_ne_top _ _)).trans
    (measureReal_exists_lt_pullCount_armObs_statesEnv_le_mul hr h p n
      (q := fun N y ↦ (u - l) * √(Real.log (2 / δ) * (∑ j ∈ range N, w N j ^ 2) / 2) <
        |∑ i : Fin N, w N i * (f (y i) - ∫ s, f s ∂(M.trans h p))|) fun N _ ↦ ?_)
  · rintro ω ⟨k, hk, hω⟩
    refine ⟨k, hk, ?_⟩
    rwa [sum_comp_armObs (A := fun i ω ↦ stepPair (X i ω) (Y i ω) h) (fun i ω ↦ Y i ω h.succ)
      fun j y ↦ w _ j * (f y - ∫ s, f s ∂(M.trans h p))]
  · refine (measureReal_mono fun x hx ↦ ?_).trans <|
      (iIndepFun_eval_streamMeasure'' (M.generativeKernel H)
        (h, p)).measureReal_lt_abs_sum_mul_sub_integral_le (s := range N)
        (fun i _ ↦ hasLaw_eval_eval_streamMeasure _ i (h, p)) (measurable_of_countable f)
        (.of_forall hf) (w N) hδ
    rw [Set.mem_ofPred_eq, Fin.sum_univ_eq_sum_range
      (fun i ↦ w N i * (f (x i (h, p)) - ∫ s, f s ∂(M.trans h p)))] at hx
    rwa [Set.mem_ofPred_eq, EpisodicMDP.generativeKernel_apply]

/-- **Confidence event for the next-state means of a step.** In a run of any algorithm in
`M.statesEnv H μ`, let `f` have values in `[l, u]`. For `δ > 0`, the probability that before some
episode `k < n`, the pair `p` has been visited `N ≠ 0` times by the step `h` and the mean of `f`
under the empirical transition kernel of the step `h` at `p` deviates from its mean under
`M.trans h p` by more than `(u - l) √(log (2 / δ) / (2 N))` is at most `n * δ`. -/
theorem measureReal_exists_lt_sqrt_lt_abs_integral_sub_stepEmpTrans_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    {f : 𝓢 → ℝ} {l u : ℝ} (hf : ∀ s, f s ∈ Set.Icc l u) {δ : ℝ} (hδ : 0 < δ) :
    P.real {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      (u - l) * √(Real.log (2 / δ) /
          (2 * pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)) <
        |∫ s, f s ∂(M.trans h p) - ∫ s, f s ∂(stepEmpTrans X Y h k ω p)|} ≤ n * δ :=
  measureReal_exists_lt_stepEmpTrans_statesEnv_le_mul hr h p n
    (q := fun N ν ↦ (u - l) * √(Real.log (2 / δ) / (2 * N)) <
      |∫ s, f s ∂(M.trans h p) - ∫ s, f s ∂ν|) hδ.le fun N _ hN ↦ by
    have : NeZero N := ⟨hN⟩
    simpa only [generativeKernel_apply] using
      measureReal_sqrt_lt_abs_integral_sub_integral_empiricalKernel_le (M.generativeKernel H)
        (measurable_of_countable f) (a := (h, p)) (.of_forall hf) N hδ

/-- **Confidence event for the transitions of a step in total variation.** In a run of any
algorithm in `M.statesEnv H μ`, for `δ > 0`, the probability that before some episode `k < n`, the
pair `p` has been visited `N ≠ 0` times by the step `h` and the total variation distance between
`M.trans h p` and the empirical transition kernel of the step `h` at `p` is at least
`√(2 (log (1 / δ) + Nat.card 𝓢 log 2) / N)` is at most `n * δ`. -/
theorem measureReal_exists_lt_sqrt_le_tvDist_stepEmpTrans_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    {δ : ℝ} (hδ : 0 < δ) :
    P.real {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      √(2 * (Real.log (1 / δ) + Nat.card 𝓢 * Real.log 2) /
          pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) ≤
        tvDist (M.trans h p) (stepEmpTrans X Y h k ω p)} ≤ n * δ := by
  have := Fintype.ofFinite 𝓢
  refine measureReal_exists_lt_stepEmpTrans_statesEnv_le_mul hr h p n
    (q := fun N ν ↦ √(2 * (Real.log (1 / δ) + Nat.card 𝓢 * Real.log 2) / N) ≤
      tvDist (M.trans h p) ν) hδ.le fun N _ hN ↦ ?_
  have : NeZero N := ⟨hN⟩
  simpa only [generativeKernel_apply, Nat.card_eq_fintype_card] using
    measureReal_sqrt_le_tvDist_empiricalKernel_le (M.generativeKernel H) (h, p) N hδ

/-- **Confidence event for the probabilities of the next states of a step.** In a run of any
algorithm in `M.statesEnv H μ`, let `q s'` be the probability of `s'` under `M.trans h p`. For every
`x`, the probability that before some episode `k < n`, the pair `p` has been visited `N ≠ 0` times
by the step `h` and some next state `s'` has a probability under the empirical transition kernel of
the step `h` at `p` that deviates from `q s'` by at least `√(2 (q s') x / N) + x / (3 N)` is at most
`n * (2 * Nat.card 𝓢 * exp (-x))`. -/
theorem measureReal_exists_lt_sqrt_add_le_abs_measureReal_singleton_sub_stepEmpTrans_statesEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ) (x : ℝ) :
    P.real {ω | ∃ k < n, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      ∃ s', √(2 * (M.trans h p).real {s'} * x /
          pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) +
          x / (3 * pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω) ≤
        |(M.trans h p).real {s'} - (stepEmpTrans X Y h k ω p).real {s'}|} ≤
      n * (2 * Nat.card 𝓢 * Real.exp (-x)) := by
  have := Fintype.ofFinite 𝓢
  refine measureReal_exists_lt_stepEmpTrans_statesEnv_le_mul hr h p n
    (q := fun N ν ↦ ∃ s', √(2 * (M.trans h p).real {s'} * x / N) + x / (3 * N) ≤
      |(M.trans h p).real {s'} - ν.real {s'}|) (by positivity) fun N _ hN ↦ ?_
  have : NeZero N := ⟨hN⟩
  simpa only [generativeKernel_apply, Nat.card_eq_fintype_card] using
    measureReal_exists_sqrt_add_le_abs_measureReal_singleton_sub_empiricalKernel_le
      (M.generativeKernel H) (h, p) N x

/-- **Transfer of the pooled empirical transitions.** If `M.trans h = T` for all steps `h < H`, then
in a run of any algorithm in `M.statesEnv H μ`, the probability that `q` holds before some episode
`k < n` such that a previous episode visits `p`, for the number of visits of `p` by all steps of
these episodes and the pooled empirical transition kernel at `p`, is at most the probability that
`q` holds for some `0 < s < n * H` and the empirical law of `s` independent samples of law `T p`. -/
theorem measure_exists_lt_pooledEmpTrans_statesEnv_le {T : Kernel (𝓢 × 𝓐) 𝓢} [IsMarkovKernel T]
    (hT : ∀ h : Fin H, M.trans h = T) (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P)
    (p : 𝓢 × 𝓐) (n : ℕ) (q : ℕ → Measure 𝓢 → Prop) :
    P {ω | ∃ k < n, ∑ h, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω ≠ 0 ∧
      q (∑ h, pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω) h) p k ω)
        (pooledEmpTrans X Y k ω p)} ≤
      streamMeasure T {x | ∃ s < n * H, s ≠ 0 ∧ q s (empiricalKernel s x p)} := by
  rcases Nat.eq_zero_or_pos H with rfl | hH
  · simp
  have : NeZero H := ⟨hH.ne'⟩
  obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_statesEnv_of_trans_eq hT hr
  simp only [empiricalKernel_apply]
  refine le_trans (measure_mono ?_) (measure_exists_lt_pullCount_armObs_le h' p (n * H)
    fun s y ↦ s ≠ 0 ∧ q s (TauCeti.Probability.empiricalFiniteMeasure y : Measure 𝓢))
  rintro ω ⟨k, hk, hne, hq⟩
  -- the visits of `p` in the first `k` episodes are those of the first `k * H` steps
  refine ⟨k * H, Nat.mul_lt_mul_of_pos_right hk hH, ?_⟩
  rw [← pullCount_flattenSteps_mul (fun i h ω ↦ stepPair (X i ω) (Y i ω) h)] at hne hq
  rw [pooledEmpTrans_apply, ← empiricalLaw_flattenSteps_mul (fun i h ω ↦ stepPair (X i ω) (Y i ω) h)
    (fun i h ω ↦ Y i ω h.succ), empiricalLaw_eq_empiricalFiniteMeasure_armObs hne] at hq
  exact ⟨hne, hq⟩

end StatesEnv

section EpisodeEnv

variable {Y : ℕ → Ω → (Fin (H + 1) → 𝓢) × (Fin H → ℝ)}
  {alg : Algorithm Unit (Policy 𝓢 𝓐 H) ((Fin (H + 1) → 𝓢) × (Fin H → ℝ))}

/-- **The steps of the episodes are a bandit run, for observed states and rewards.** In a run of any
algorithm in `M.episodeEnv H μ`, the keys `(h, (s_h, a_h))` and the pairs `(r_h, s_{h+1})` of the
reward and the next state of the steps of all episodes, listed one after the other, are a run of
some algorithm against the stochastic bandit whose arms are the keys, and whose arm `(h, p)` has law
`M.reward h p ⊗ M.trans h p`. -/
theorem exists_isAlgEnvSeq_bandit_episodeEnv [NeZero H]
    (hr : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P) :
    ∃ alg', IsAlgEnvSeq (noObs Ω)
      (flattenSteps fun k (h : Fin H) ω ↦ (h, stepPair (X k ω) (Y k ω).1 h))
      (flattenSteps fun k (h : Fin H) ω ↦ ((Y k ω).2 h, (Y k ω).1 h.succ)) alg'
      (Environment.bandit (M.generativeRewardKernel H ×ₖ M.generativeKernel H)) P := by
  rw [episodeEnv_def] at hr
  exact hr.exists_flattenSteps_bandit (key := fun h q ↦ (h, stepPair q.1 q.2.1 h))
    (out := fun h e ↦ (e.2 h, e.1 h.succ))
    (fun h ↦ measurable_const.prodMk
      ((measurable_stepPair h).comp (measurable_id.prodMap measurable_fst)))
    (fun h ↦ by fun_prop) (hasCondDistrib_step_episodeKernel M μ)

/-- **The steps of the episodes are a bandit run, for observed states and rewards, and stationary
rewards and transitions.** If `M.reward h = R` and `M.trans h = T` for all steps `h < H`, then in a
run of any algorithm in `M.episodeEnv H μ`, the state-action pairs `(s_h, a_h)` and the pairs
`(r_h, s_{h+1})` of the reward and the next state of the steps of all episodes, listed one after the
other, are a run of some algorithm against the stochastic bandit whose arms are the state-action
pairs, and whose arm `p` has law `R p ⊗ T p`. -/
theorem exists_isAlgEnvSeq_bandit_episodeEnv_of_reward_eq_of_trans_eq [NeZero H]
    {R : Kernel (𝓢 × 𝓐) ℝ} {T : Kernel (𝓢 × 𝓐) 𝓢} [IsMarkovKernel R] [IsMarkovKernel T]
    (hR : ∀ h : Fin H, M.reward h = R) (hT : ∀ h : Fin H, M.trans h = T)
    (hr : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P) :
    ∃ alg', IsAlgEnvSeq (noObs Ω)
      (flattenSteps fun k (h : Fin H) ω ↦ stepPair (X k ω) (Y k ω).1 h)
      (flattenSteps fun k (h : Fin H) ω ↦ ((Y k ω).2 h, (Y k ω).1 h.succ)) alg'
      (Environment.bandit (R ×ₖ T)) P := by
  obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_episodeEnv hr
  simpa only [comp_flattenSteps Prod.snd] using
    h'.exists_comp_action_bandit measurable_snd fun ⟨h, p⟩ ↦ by
      rw [Kernel.prod_apply, Kernel.prod_apply, generativeRewardKernel_apply,
        generativeKernel_apply, hR, hT]

variable [DecidableEq 𝓢] [DecidableEq 𝓐]

/-- **The streams of the rewards and next states.** Take a run of any algorithm in
`M.episodeEnv H μ`, and an independent stream of law
`streamMeasure (M.generativeRewardKernel H ×ₖ M.generativeKernel H)`. The table whose entry
`(i, (h, p))` is the reward and the next state at the `(i + 1)`-th visit of `p` by the step `h` of
an episode, and the entry `(i + 1, (h, p))` of the stream if there is no such visit, has the law of
the stream: its entries are independent, and those of `(h, p)` have law
`M.reward h p ⊗ M.trans h p`. -/
theorem hasLaw_rewardByCount_episodeEnv (hr : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P) :
    HasLaw (fun (ω : Ω × (ℕ → Fin H × (𝓢 × 𝓐) → ℝ × 𝓢)) i (p : Fin H × (𝓢 × 𝓐)) ↦
      rewardByCount (fun k ω ↦ stepPair (X k ω) (Y k ω).1 p.1)
        (fun k ω ↦ ((Y k ω).2 p.1, (Y k ω).1 p.1.succ)) p.2 (i + 1)
        (ω.1, fun j a ↦ ω.2 j (p.1, a)))
      (streamMeasure (M.generativeRewardKernel H ×ₖ M.generativeKernel H))
      (P.prod (streamMeasure (M.generativeRewardKernel H ×ₖ M.generativeKernel H))) := by
  rcases Nat.eq_zero_or_pos H with rfl | hH
  · exact hasLaw_of_subsingleton_codomain _ _ _
  · have : NeZero H := ⟨hH.ne'⟩
    obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_episodeEnv hr
    exact hasLaw_rewardByCount_streamMeasure_of_flattenSteps h'

/-- **Joint transfer at the visits of the episodes, for observed states and rewards.** In a run of
any algorithm in `M.episodeEnv H μ`, the probability that `q` holds before some episode, for the
numbers of previous visits of all state-action pairs by all steps and the rewards and next states
of these visits, is at most the probability that `q s (fun p ↦ (X₀ p, …, X_{s p - 1} p))` holds for
some numbers of visits `s : Fin H × (𝓢 × 𝓐) → ℕ`, for independent draws `X i (h, p)` of law
`M.reward h p ⊗ M.trans h p`. The predicate `q` need not be measurable. -/
theorem measure_exists_pullCount_armObs_episodeEnv_pi_le
    (hr : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P)
    (q : (s : Fin H × (𝓢 × 𝓐) → ℕ) → ((p : Fin H × (𝓢 × 𝓐)) → Fin (s p) → ℝ × 𝓢) → Prop) :
    P {ω | ∃ k, q (fun p ↦ pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω).1 p.1) p.2 k ω)
      (fun p ↦ armObs (fun i ω ↦ stepPair (X i ω) (Y i ω).1 p.1)
        (fun i ω ↦ ((Y i ω).2 p.1, (Y i ω).1 p.1.succ)) p.2 k ω)} ≤
      streamMeasure (M.generativeRewardKernel H ×ₖ M.generativeKernel H)
        {x | ∃ s : Fin H × (𝓢 × 𝓐) → ℕ, q s (fun p i ↦ x i p)} := by
  rcases Nat.eq_zero_or_pos H with rfl | hH
  · exact measure_exists_le_of_isEmpty q _ _ _
  · have : NeZero H := ⟨hH.ne'⟩
    obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_episodeEnv hr
    exact measure_exists_pullCount_armObs_pi_le_of_flattenSteps h' q

/-- **Transfer of the rewards and next states at the visits of a state-action pair by a step.** In a
run of any algorithm in `M.episodeEnv H μ`, the probability that `q` holds before some episode
`k < n`, for the number of previous episodes whose step `h` visits `p` and the rewards and next
states of these visits, is at most the probability that `q s (X₀, …, X_{s-1})` holds for some
`s < n`, for independent draws `X i` of law `M.reward h p ⊗ M.trans h p`. -/
theorem measure_exists_lt_pullCount_armObs_episodeEnv_le
    (hr : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P) (h : Fin H) (p : 𝓢 × 𝓐) (n : ℕ)
    (q : (s : ℕ) → (Fin s → ℝ × 𝓢) → Prop) :
    P {ω | ∃ k < n, q (pullCount (fun i ω ↦ stepPair (X i ω) (Y i ω).1 h) p k ω)
      (armObs (fun i ω ↦ stepPair (X i ω) (Y i ω).1 h)
        (fun i ω ↦ ((Y i ω).2 h, (Y i ω).1 h.succ)) p k ω)} ≤
      streamMeasure (M.generativeRewardKernel H ×ₖ M.generativeKernel H)
        {x | ∃ s < n, q s (fun i ↦ x i (h, p))} := by
  have : NeZero H := ⟨h.pos.ne'⟩
  obtain ⟨_, h'⟩ := exists_isAlgEnvSeq_bandit_episodeEnv hr
  exact measure_exists_lt_pullCount_armObs_le_of_flattenSteps h' h p n q

end EpisodeEnv

end Learning.MDP.Episodic.EpisodicMDP
