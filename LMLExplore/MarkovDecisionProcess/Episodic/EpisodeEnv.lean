/-
Copyright (c) 2026 LMLExplore contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LMLExplore contributors
-/
module

public import LMLExplore.MarkovDecisionProcess.Episodic.Occupancy
public import LMLExplore.MarkovDecisionProcess.Episodic.Policy
public import LeanMachineLearning.SequentialLearning.IdentificationAlg
public import LeanMachineLearning.SequentialLearning.StationaryEnv
public import Mathlib.InformationTheory.KullbackLeibler.Basic
import LMLExplore.MeasureTheory.Integral.BoundedMeasurable
import LMLExplore.MeasureTheory.MeasurableSpace.Constructions
import LMLExplore.MeasureTheory.Measure.Prod
import LMLExplore.Probability.HasCondDistrib
import LeanMachineLearning.ForMathlib.InformationTheory.KullbackLeibler.DataProcessing
import LeanMachineLearning.ForMathlib.MeasureTheory.MeasurableSpace.Embedding
import LeanMachineLearning.ForMathlib.Probability.HasCondDistrib
import TauCeti.InformationTheory.KullbackLeibler.ChainRule

/-!
# Episodes as rounds

In online episodic learning, each round of the interaction is a whole episode of an episodic MDP
`M : EpisodicMDP 𝓢 𝓐` with horizon `H`: at the start of every episode, the learner chooses an
`H`-step policy from the previous episodes, plays it from an initial state drawn from the initial
law `μ`, and observes the episode. This file builds the corresponding environments of LML's
interaction protocol.

An episode played with the Markov policy `π : ℕ → Kernel 𝓢 𝓐` is the run of `augMarkovPolicy π`
in the time-augmented MDP `M.augmented`, started from `μ` at the step `0`. Its law is a measure on
trajectories of `M.augmented`; the states `s_0, …, s_H` of an episode are `episodeStates H` of the
trajectory and its rewards `r_0, …, r_{H-1}` are `episodeRewards H`. The law of the state sequence
of an episode is `M.statesLaw H μ π`, and the joint law of the state sequence and the reward
sequence is `M.episodeLaw H μ π`.

Under `M.statesLaw H μ π`, the first state has law `μ`, and the state of the step `h + 1` has
conditional law `∫ P_h(· | s_h, a) dπ_h(a | s_h)` given the states `s_0, …, s_h`
(`hasCondDistrib_statesLaw`). This comes from the same property along every run of `π`
(`hasCondDistrib_obs_fst_add_one_states`). Under `M.episodeLaw H μ π`, the reward of the step `h`
and the next state have the joint conditional law `∫ R_h(s_h, a) ⊗ P_h(s_h, a) dπ_h(a | s_h)` given
the past states and rewards (`hasCondDistrib_episodeLaw`), and the expected sum of the rewards is
the value `∫ V^π_0 dμ` of `π` (`integral_sum_episodeLaw`).

The conditional laws of the next states give the chain rule for the relative entropy between the
state laws of two episodic MDPs `M` and `M'` played with the same policy from the same initial
law: it is the sum over the steps `h < H` of the expected relative entropy between the next-state
laws `M.stateKernel π h` and `M'.stateKernel π h` at the state of the step `h`
(`klDiv_statesLaw_eq_sum`), and for an `H`-step policy `π` the sum of the expected relative
entropies between `P_h(s_h, π_h(s_h))` and `P'_h(s_h, π_h(s_h))` (`klDiv_statesKernel_eq_sum`),
which are integrals against the occupancy measures of `π` in `M`
(`klDiv_statesKernel_eq_sum_lintegral_occupancy`). This is the episode term of the divergence
decomposition of runs of episodes, behind the lower bounds of episodic reinforcement learning. When
`M` and `M'` have the same deterministic rewards, observing the rewards does not change the relative
entropy (`klDiv_episodeKernel_eq_of_hasRewardFn`).

For a finite state space and a countable action space, the `H`-step policies form a countable
discrete type. The episode-level environments are then the stationary environments, without
observations, of the kernels from `H`-step policies to the laws of an episode:
* `M.statesEnv H μ`: the feedback of a round is the state sequence of the episode. It models
  learners that know the rewards, as when the rewards are deterministic;
* `M.episodeEnv H μ`: the feedback of a round is the pair of the state sequence and the reward
  sequence. A learner in it also learns unknown stochastic rewards.

Forgetting the rewards maps the episode laws of `M.episodeEnv H μ` to those of `M.statesEnv H μ`
(`map_fst_episodeKernel`). A best policy identification algorithm is an LML identification
algorithm in `M.statesEnv H μ` with an `H`-step policy as output (`BPIAlg`).

The definitions `statesLaw`, `statesKernel`, `statesEnv` and `BPIAlg` are adapted, with their
names and namespace, from the formalization entropy-mdp (`github.com/RemyDegenne/entropy-mdp`,
file `Essakine2026Tight/ForLMLExplore/MarkovDecisionProcess/Episodic/Basic.lean`, by Rémy
Degenne, Apache 2.0) of [EV26], from a fixed initial state to an initial law, and from
deterministic to Markov policies for `statesLaw`. The statements of `hasCondDistrib_statesLaw`
and `hasCondDistrib_feedback_statesEnv` are adapted, with their names, from the file
`Essakine2026Tight/ForLMLExplore/MarkovDecisionProcess/Episodic/StepLaw.lean` of entropy-mdp,
with the same generalizations; here `hasCondDistrib_statesLaw` is proved directly from the run
lemmas instead of the source's iterated Markov property along an episode.

## Main definitions

* `Learning.MDP.Episodic.episodeStates H`, `Learning.MDP.Episodic.episodeRewards H`: the state
  and reward sequences of an episode of horizon `H`.
* `Learning.MDP.Episodic.EpisodicMDP.statesLaw M H μ π`: the law of the state sequence of an
  episode of the Markov policy `π`.
* `Learning.MDP.Episodic.EpisodicMDP.episodeLaw M H μ π`: the joint law of the state and reward
  sequences of an episode of `π`.
* `Learning.MDP.Episodic.EpisodicMDP.statesKernel M H μ`,
  `Learning.MDP.Episodic.EpisodicMDP.episodeKernel M H μ`: the same laws as kernels from
  `H`-step policies.
* `Learning.MDP.Episodic.EpisodicMDP.statesEnv M H μ`,
  `Learning.MDP.Episodic.EpisodicMDP.episodeEnv M H μ`: the episode-level environments.
* `Learning.MDP.Episodic.BPIAlg 𝓢 𝓐 H`: the best policy identification algorithms.

## Main statements

* `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_feedback_obs_fst_add_one_states`: along a run
  of the Markov policy `π` in `M.augmented` started at the step `h₀`, the pair of the reward of
  round `n` and of the state of round `n + 1` has conditional law
  `∫ R_{h₀+n}(s_n, a) ⊗ P_{h₀+n}(s_n, a) dπ_{h₀+n}(a | s_n)` given the states of the rounds
  `0, …, n` and the rewards of the rounds `0, …, n - 1`.
* `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_obs_fst_add_one_states`: along a run of the
  Markov policy `π` in `M.augmented` started at the step `h₀`, the state of round `n + 1` has
  conditional law `∫ P_{h₀+n}(· | s_n, a) dπ_{h₀+n}(a | s_n)` given the states of the rounds
  `0, …, n`.
* `Learning.MDP.Episodic.EpisodicMDP.hasLaw_statesLaw`,
  `Learning.MDP.Episodic.EpisodicMDP.hasLaw_episodeLaw`: the episodes of every run have these
  laws.
* `Learning.MDP.Episodic.EpisodicMDP.hasLaw_statesLaw_apply`,
  `Learning.MDP.Episodic.EpisodicMDP.hasLaw_statesLaw_zero`,
  `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_statesLaw`: the law of each state, the law of
  the first state and the conditional law of each next state under `M.statesLaw H μ π`.
* `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_episodeLaw`: the joint conditional law of the
  reward of a step and of the next state given the past of the episode, under
  `M.episodeLaw H μ π`.
* `Learning.MDP.Episodic.EpisodicMDP.episodeLaw_deterministic_of_hasRewardFn`: for deterministic
  rewards, the law of an episode of a deterministic Markov policy is the image of the law of its
  state sequence.
* `Learning.MDP.Episodic.EpisodicMDP.integral_succ_statesKernel`: in an episode of an `H`-step
  policy, the mean of a function of the state that follows a step is the mean of its integral
  against the transition kernel at the state-action pair of the step.
* `Learning.MDP.Episodic.EpisodicMDP.statesLaw_zero`,
  `Learning.MDP.Episodic.EpisodicMDP.map_init_statesLaw`,
  `Learning.MDP.Episodic.EpisodicMDP.map_finSuccProd_statesLaw`: an episode of horizon `0` is its
  initial state; the states of the first `H + 1` steps of an episode of horizon `H + 1` form an
  episode of horizon `H`, followed by a state drawn from `M.stateKernel π H`.
* `Learning.MDP.Episodic.EpisodicMDP.klDiv_statesLaw_eq_sum`,
  `Learning.MDP.Episodic.EpisodicMDP.klDiv_statesKernel_eq_sum`,
  `Learning.MDP.Episodic.EpisodicMDP.klDiv_statesKernel_eq_sum_lintegral_occupancy`: the chain rule
  for the relative entropy between the state laws of an episode in two episodic MDPs.
* `Learning.MDP.Episodic.EpisodicMDP.klDiv_episodeKernel_eq_of_hasRewardFn`: for two episodic MDPs
  with the same deterministic rewards, the relative entropy between the joint laws of the states
  and the rewards is that between the state laws.
* `Learning.MDP.Episodic.EpisodicMDP.integral_sum_episodeLaw`: the expected return of an episode
  is the value `∫ V^π_0 dμ`.
* `Learning.MDP.Episodic.EpisodicMDP.map_fst_episodeKernel`: forgetting the rewards maps the
  episode laws of `M.episodeEnv H μ` to those of `M.statesEnv H μ`.
* `Learning.MDP.Episodic.EpisodicMDP.hasLaw_statesKernel_zero`,
  `Learning.MDP.Episodic.EpisodicMDP.hasLaw_episodeKernel_zero`: the first state of an episode of
  every `H`-step policy has the initial law `μ`.
* `Learning.MDP.Episodic.EpisodicMDP.hasLaw_state_action_statesKernel`: the state-action pair of a
  step of an episode of an `H`-step policy has the occupancy measure of the policy as law.
* `Learning.MDP.Episodic.EpisodicMDP.integrable_integral_occupancy_history`: along a run, the
  integral of a bounded function of the past against the occupancy measure of the next policy is
  integrable.
* `Learning.MDP.Episodic.EpisodicMDP.integral_integral_occupancy_statesEnv`: along a run, the
  expected integral of a bounded function of the past against the occupancy measure of the next
  policy is its expectation at the pair visited by the next episode.
* `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_feedback_statesEnv`,
  `Learning.MDP.Episodic.EpisodicMDP.hasCondDistrib_feedback_episodeEnv`: in a run of these
  environments, the episode of round `t` has the law of an episode of the policy of round `t`.

## References

* [EV26] A. Essakine and C. Vernade, *Tight sample complexity bounds for entropic best policy
  identification*, COLT 2026, arXiv:2605.13717.
-/

public section

open MeasureTheory ProbabilityTheory InformationTheory Learning Finset

namespace Learning.MDP.Episodic

variable {𝓢 𝓐 : Type*} {m𝓢 : MeasurableSpace 𝓢} {m𝓐 : MeasurableSpace 𝓐}

/-! ### The states and rewards of an episode -/

/-- The states `s_0, …, s_H` of the first `H + 1` rounds of a trajectory of the time-augmented
MDP. -/
def episodeStates (H : ℕ) (x : ℕ → Round (𝓢 × ℕ) 𝓐 ℝ) : Fin (H + 1) → 𝓢 :=
  fun h ↦ (IT.obs h x).1

@[simp]
lemma episodeStates_apply (H : ℕ) (x : ℕ → Round (𝓢 × ℕ) 𝓐 ℝ) (h : Fin (H + 1)) :
    episodeStates H x h = (IT.obs h x).1 :=
  (rfl)

@[fun_prop]
lemma measurable_episodeStates (H : ℕ) : Measurable (episodeStates (𝓢 := 𝓢) (𝓐 := 𝓐) H) :=
  Measurable.of_eval fun h ↦ (IT.measurable_obs h).fst

/-- The rewards `r_0, …, r_{H-1}` of the first `H` rounds of a trajectory of the time-augmented
MDP. -/
def episodeRewards (H : ℕ) (x : ℕ → Round (𝓢 × ℕ) 𝓐 ℝ) : Fin H → ℝ :=
  fun h ↦ IT.feedback h x

@[simp]
lemma episodeRewards_apply (H : ℕ) (x : ℕ → Round (𝓢 × ℕ) 𝓐 ℝ) (h : Fin H) :
    episodeRewards H x h = IT.feedback h x :=
  (rfl)

@[fun_prop]
lemma measurable_episodeRewards (H : ℕ) : Measurable (episodeRewards (𝓢 := 𝓢) (𝓐 := 𝓐) H) :=
  Measurable.of_eval fun h ↦ IT.measurable_feedback h

namespace EpisodicMDP

/-! ### The next state given the past states, along a run -/

/-- The states of a history of `n` rounds followed by the state `s` of round `n`. -/
private def snocStates {n : ℕ} (p : Hist (𝓢 × ℕ) 𝓐 ℝ n × 𝓢) : Fin (n + 1) → 𝓢 :=
  Fin.snoc (α := fun _ ↦ 𝓢) (fun i ↦ (p.1 i).obs.1) p.2

private lemma measurable_snocStates (n : ℕ) :
    Measurable (snocStates (𝓢 := 𝓢) (𝓐 := 𝓐) (n := n)) := by
  refine Measurable.of_eval fun i ↦ ?_
  induction i using Fin.lastCases with
  | last => simpa [snocStates] using measurable_snd
  | cast i => simp only [snocStates, Fin.snoc_castSucc]; fun_prop

/-- The kernel of the reward and the next augmented state given the past and the action of round
`n`, composed with the policy and restricted to the states at the step `k`, is the kernel of the
reward and the next state given the state of the step `k`. -/
private lemma comap_map_snd_compProd_augmented (M : EpisodicMDP 𝓢 𝓐) (π : ℕ → Kernel 𝓢 𝓐)
    [∀ h, IsMarkovKernel (π h)] (n k : ℕ) :
    ((Kernel.prodMkLeft (Hist (𝓢 × ℕ) 𝓐 ℝ n) (augMarkovPolicy π) ⊗ₖ
      (M.augmented.R ×ₖ M.augmented.P).comap (fun p ↦ (p.1.2, p.2)) (by fun_prop)).snd.map
        (Prod.map id Prod.fst)).comap
          (fun p : Hist (𝓢 × ℕ) 𝓐 ℝ n × 𝓢 ↦ (p.1, (p.2, k))) (by fun_prop) =
      ((M.reward k ×ₖ M.trans k) ∘ₖ (Kernel.id ×ₖ π k)).comap Prod.snd measurable_snd := by
  ext p t ht
  -- the mass of `t`, integrated over the state and the action below, is measurable
  have := (M.reward k ×ₖ M.trans k).measurable_coe ht
  simp only [Kernel.prod_apply, Measure.prod_apply ht] at this
  -- unfold the composite kernels at `p`, then integrate against the Dirac mass at `p.2`
  simp (disch := measurability) [Kernel.map_apply', Kernel.snd_apply', Kernel.compProd_apply,
    Kernel.comp_apply', Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod, lintegral_map,
    Measure.prod_apply, Set.preimage_preimage]

section Runs

variable [Nonempty 𝓢] {M : EpisodicMDP 𝓢 𝓐} {π : ℕ → Kernel 𝓢 𝓐} [∀ h, IsMarkovKernel (π h)]
  {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P]
  {O : ℕ → Ω → 𝓢 × ℕ} {A : ℕ → Ω → 𝓐} {Y : ℕ → Ω → ℝ}

/-- **The reward and the next state given the past**: along a run of the Markov policy `π` in the
augmented MDP started at the step `h₀`, the pair of the reward of round `n` and of the state of
round `n + 1` has conditional law `∫ R_{h₀+n}(s_n, a) ⊗ P_{h₀+n}(s_n, a) dπ_{h₀+n}(a | s_n)` given
the states `s_0, …, s_n` and the rewards `r_0, …, r_{n-1}`. -/
theorem hasCondDistrib_feedback_obs_fst_add_one_states {μ : Measure (𝓢 × ℕ)}
    [IsProbabilityMeasure μ] {h₀ : ℕ} (hμ : ∀ᵐ p ∂μ, p.2 = h₀)
    (h : IsAlgEnvSeq O A Y (Algorithm.markov fun _ ↦ augMarkovPolicy π) (M.augmented.env μ) P)
    (n : ℕ) :
    HasCondDistrib (fun ω ↦ (Y n ω, (O (n + 1) ω).1))
      (fun ω ↦ ((fun i : Fin (n + 1) ↦ (O i ω).1), fun i : Fin n ↦ Y i ω))
      ((((M.reward (h₀ + n) ×ₖ M.trans (h₀ + n)) ∘ₖ (Kernel.id ×ₖ π (h₀ + n))).comap
        (fun τ ↦ τ (Fin.last n)) (measurable_pi_apply _)).prodMkRight (Fin n → ℝ)) P := by
  -- the reward and the next augmented state given the history, the state and the action
  have hO := (M.augmented.isKeyDetermined_env μ).hasCondDistrib_feedback_obs_add_one h n
  -- integrate out the action, drawn from `π` given the history and the state of round `n`
  have hS := ((h.hasCondDistrib_action_history_obs_markov n).compProd hO).snd.comp_left
    (f := Prod.map id Prod.fst) (by fun_prop)
  -- the step of round `n` is almost surely `h₀ + n`
  have hae : (fun ω ↦ (history O A Y n ω, O n ω)) =ᵐ[P]
      (fun p : Hist (𝓢 × ℕ) 𝓐 ℝ n × 𝓢 ↦ (p.1, (p.2, h₀ + n))) ∘
        fun ω ↦ (history O A Y n ω, (O n ω).1) := by
    filter_upwards [ae_obs_snd_eq hμ h n] with ω hω
    simp [← hω]
  have he : MeasurableEmbedding fun p : Hist (𝓢 × ℕ) 𝓐 ℝ n × 𝓢 ↦ (p.1, (p.2, h₀ + n)) :=
    MeasurableEmbedding.id.prodMap (measurableEmbedding_prod_mk_right (h₀ + n))
  have hS' := (hS.congr hae.symm .rfl).of_measurableEmbedding_comp_right he
  rw [comap_map_snd_compProd_augmented] at hS'
  -- the resulting kernel only depends on the states and the rewards of the past
  have hf : Measurable fun p : Hist (𝓢 × ℕ) 𝓐 ℝ n × 𝓢 ↦
      (snocStates p, fun i ↦ (p.1 i).feedback) := (measurable_snocStates n).prodMk (by fun_prop)
  have h_ker : ((M.reward (h₀ + n) ×ₖ M.trans (h₀ + n)) ∘ₖ (Kernel.id ×ₖ π (h₀ + n))).comap
      Prod.snd measurable_snd = ((((M.reward (h₀ + n) ×ₖ M.trans (h₀ + n)) ∘ₖ
        (Kernel.id ×ₖ π (h₀ + n))).comap (fun τ ↦ τ (Fin.last n))
          (measurable_pi_apply _)).prodMkRight (Fin n → ℝ)).comap _ hf := by
    ext p : 1
    simp [snocStates]
  rw [h_ker] at hS'
  refine hS'.comp_right.congr (.of_forall fun ω ↦ Prod.ext (funext fun i ↦ ?_) ?_) .rfl
  · induction i using Fin.lastCases with
    | last => simp [snocStates]
    | cast i => simp [snocStates, history_apply]
  · simp [history_apply]

/-- **Markov property of the states**: along a run of the Markov policy `π` in the augmented MDP
started at the step `h₀`, the state of round `n + 1` has conditional law
`∫ P_{h₀+n}(· | s_n, a) dπ_{h₀+n}(a | s_n)` given the states `s_0, …, s_n` of the rounds
`0, …, n`. -/
theorem hasCondDistrib_obs_fst_add_one_states {μ : Measure (𝓢 × ℕ)} [IsProbabilityMeasure μ]
    {h₀ : ℕ} (hμ : ∀ᵐ p ∂μ, p.2 = h₀)
    (h : IsAlgEnvSeq O A Y (Algorithm.markov fun _ ↦ augMarkovPolicy π) (M.augmented.env μ) P)
    (n : ℕ) :
    HasCondDistrib (fun ω ↦ (O (n + 1) ω).1) (fun ω (i : Fin (n + 1)) ↦ (O i ω).1)
      ((M.trans (h₀ + n) ∘ₖ (Kernel.id ×ₖ π (h₀ + n))).comap (fun τ ↦ τ (Fin.last n))
        (measurable_pi_apply _)) P := by
  -- forget the rewards
  have hS := (hasCondDistrib_feedback_obs_fst_add_one_states hμ h n).snd
  have h_ker : (((M.reward (h₀ + n) ×ₖ M.trans (h₀ + n)) ∘ₖ (Kernel.id ×ₖ π (h₀ + n))).comap
      (fun τ : Fin (n + 1) → 𝓢 ↦ τ (Fin.last n)) (measurable_pi_apply _)).snd =
        (M.trans (h₀ + n) ∘ₖ (Kernel.id ×ₖ π (h₀ + n))).comap (fun τ ↦ τ (Fin.last n))
          (measurable_pi_apply _) := by
    rw [← Kernel.snd_prod (M.reward (h₀ + n)) (M.trans (h₀ + n)), ← Kernel.snd_comp]
    ext τ : 1
    simp [Kernel.snd_apply]
  rw [Kernel.snd_prodMkRight, h_ker] at hS
  exact HasCondDistrib.comp_right (f := Prod.fst) (hf := measurable_fst) hS

end Runs

/-! ### The laws of an episode -/

variable (M : EpisodicMDP 𝓢 𝓐) (H : ℕ) (μ : Measure 𝓢)

section Laws

variable [Nonempty 𝓢] (π : ℕ → Kernel 𝓢 𝓐) [∀ h, IsMarkovKernel (π h)]

/-- The trajectories of the episodes of `π` from `μ` form a run of `π` in the augmented MDP. -/
private lemma isAlgEnvSeq_episode :
    IsAlgEnvSeq IT.obs IT.action IT.feedback (Algorithm.markov fun _ ↦ augMarkovPolicy π)
      (M.augmented.env (μ.map fun s ↦ (s, 0)))
      (trajMeasure (Algorithm.markov fun _ ↦ augMarkovPolicy π)
        (M.augmented.env (μ.map fun s ↦ (s, 0)))) :=
  IT.isAlgEnvSeq_trajMeasure _ _

/-- The law of the state sequence `s_0, …, s_H` of an episode of horizon `H` played with the
Markov policy `π` from the initial law `μ`. -/
noncomputable def statesLaw : Measure (Fin (H + 1) → 𝓢) :=
  (trajMeasure (Algorithm.markov fun _ ↦ augMarkovPolicy π)
    (M.augmented.env (μ.map fun s ↦ (s, 0)))).map (episodeStates H)

/-- The joint law of the state sequence `s_0, …, s_H` and the reward sequence
`r_0, …, r_{H-1}` of an episode of horizon `H` played with the Markov policy `π` from the initial
law `μ`. -/
noncomputable def episodeLaw : Measure ((Fin (H + 1) → 𝓢) × (Fin H → ℝ)) :=
  (trajMeasure (Algorithm.markov fun _ ↦ augMarkovPolicy π)
    (M.augmented.env (μ.map fun s ↦ (s, 0)))).map fun x ↦ (episodeStates H x, episodeRewards H x)

instance : IsProbabilityMeasure (M.statesLaw H μ π) :=
  (Measure.isProbabilityMeasure_map_iff (measurable_episodeStates H).aemeasurable).2 inferInstance

instance : IsProbabilityMeasure (M.episodeLaw H μ π) :=
  (Measure.isProbabilityMeasure_map_iff
    ((measurable_episodeStates H).prodMk (measurable_episodeRewards H)).aemeasurable).2
    inferInstance

/-- Forgetting the rewards maps the law of an episode to the law of its state sequence. -/
@[simp]
lemma map_fst_episodeLaw : (M.episodeLaw H μ π).map Prod.fst = M.statesLaw H μ π := by
  rw [episodeLaw, Measure.map_map measurable_fst (by fun_prop), statesLaw]
  simp [Function.comp_def]

variable {M H μ π}

/-- The states of the first `H + 1` steps of an episode of horizon `H + 1` have the law of the
states of an episode of horizon `H`. -/
@[simp]
lemma map_init_statesLaw : (M.statesLaw (H + 1) μ π).map Fin.init = M.statesLaw H μ π := by
  rw [statesLaw, statesLaw, Measure.map_map (g := Fin.init) measurable_finInit
    (measurable_episodeStates _)]
  -- the state of the step `i.castSucc` is that of the step `i`, since `(i.castSucc : ℕ) = i`
  rfl

/-- Along every run of the Markov policy `π` in the augmented MDP started from `μ` at the step
`0`, the states of the rounds `0, …, H` have law `M.statesLaw H μ π`. -/
lemma hasLaw_statesLaw {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    [IsProbabilityMeasure P] {O : ℕ → Ω → 𝓢 × ℕ} {A : ℕ → Ω → 𝓐} {Y : ℕ → Ω → ℝ}
    (h : IsAlgEnvSeq O A Y (Algorithm.markov fun _ ↦ augMarkovPolicy π)
      (M.augmented.env (μ.map fun s ↦ (s, 0))) P) :
    HasLaw (fun ω (i : Fin (H + 1)) ↦ (O i ω).1) (M.statesLaw H μ π) P :=
  -- `episodeStates H ∘ trajectory O A Y` is the function of the statement by definition
  HasLaw.comp ⟨(measurable_episodeStates H).aemeasurable, rfl⟩ h.hasLaw_trajectory

/-- Along every run of the Markov policy `π` in the augmented MDP started from `μ` at the step
`0`, the states of the rounds `0, …, H` and the rewards of the rounds `0, …, H - 1` have law
`M.episodeLaw H μ π`. -/
lemma hasLaw_episodeLaw {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    [IsProbabilityMeasure P] {O : ℕ → Ω → 𝓢 × ℕ} {A : ℕ → Ω → 𝓐} {Y : ℕ → Ω → ℝ}
    (h : IsAlgEnvSeq O A Y (Algorithm.markov fun _ ↦ augMarkovPolicy π)
      (M.augmented.env (μ.map fun s ↦ (s, 0))) P) :
    HasLaw (fun ω ↦ (fun i : Fin (H + 1) ↦ (O i ω).1, fun i : Fin H ↦ Y i ω))
      (M.episodeLaw H μ π) P :=
  -- the composite with `trajectory O A Y` is the function of the statement by definition
  HasLaw.comp ⟨((measurable_episodeStates H).prodMk (measurable_episodeRewards H)).aemeasurable,
    rfl⟩ h.hasLaw_trajectory

variable [IsProbabilityMeasure μ]

/-- Under the law of the state sequence of an episode of the Markov policy `π`, the state of the
step `h` has law `stateMarginal M.trans π μ h`. -/
lemma hasLaw_statesLaw_apply (h : Fin (H + 1)) :
    HasLaw (fun τ ↦ τ h) (stateMarginal M.trans π μ h) (M.statesLaw H μ π) := by
  have h' := isAlgEnvSeq_episode M μ π
  have hO := hasLaw_obs_fst_markov (Measure.ae_map_prodMk_right_snd_eq μ 0) h' h
  -- the first coordinate of the initial augmented state is the initial state
  rw [Measure.map_map measurable_fst measurable_prodMk_right, Function.comp_def, Measure.map_id']
    at hO
  exact HasLaw.comp_of_hasLaw_comp (measurable_pi_apply h).aemeasurable (hasLaw_statesLaw h') .id hO

/-- Under the law of the state sequence of an episode, the first state has law `μ`. -/
lemma hasLaw_statesLaw_zero : HasLaw (fun τ ↦ τ 0) μ (M.statesLaw H μ π) := by
  simpa using hasLaw_statesLaw_apply (M := M) (π := π) (μ := μ) (0 : Fin (H + 1))

/-- For deterministic rewards `r`, the episode of the deterministic Markov policy playing `d h s`
has the rewards `r_h (s_h, d h s_h)`: its law is the image of the law of its state sequence. -/
theorem episodeLaw_deterministic_of_hasRewardFn [MeasurableEq 𝓐] {r : ℕ → 𝓢 → 𝓐 → ℝ}
    (hM : M.HasRewardFn r) {d : ℕ → 𝓢 → 𝓐} (hd : ∀ h, Measurable (d h)) :
    M.episodeLaw H μ (fun h ↦ Kernel.deterministic (d h) (hd h)) =
      (M.statesLaw H μ fun h ↦ Kernel.deterministic (d h) (hd h)).map
        fun τ ↦ (τ, fun h : Fin H ↦ r h (τ h.castSucc) (d h (τ h.castSucc))) := by
  have hrun := isAlgEnvSeq_episode M μ fun h ↦ Kernel.deterministic (d h) (hd h)
  have h0 := Measure.ae_map_prodMk_right_snd_eq μ 0
  have hr (h : ℕ) : Measurable fun p : 𝓢 × 𝓐 ↦ r h p.1 p.2 := by
    simpa only [meanReward_eq_of_hasRewardFn hM] using M.measurable_meanReward h
  -- along the run, the action of the round `h` is `d h` and its reward is `r h`
  have hA (h : ℕ) := (hasCondDistrib_action_obs_fst_markov h0 hrun h).ae_eq_of_deterministic
  have hker (h : ℕ) : M.reward (0 + h) = Kernel.deterministic (fun p ↦ r h p.1 p.2) (hr h) :=
    Kernel.ext fun p ↦ by
      rw [zero_add, Kernel.deterministic_apply]
      exact (M.hasRewardFn_def r).1 hM h p.1 p.2
  have hY (h : ℕ) := (hker h ▸ hasCondDistrib_feedback h0 hrun h).ae_eq_of_deterministic
  rw [episodeLaw, statesLaw, Measure.map_map (by fun_prop) (measurable_episodeStates H)]
  refine Measure.map_congr ?_
  filter_upwards [ae_all_iff.2 hA, ae_all_iff.2 hY] with x hAx hYx
  ext i
  · simp
  · simp [hYx, hAx]

/-- An episode of horizon `0` is its initial state, of law `μ`. -/
@[simp]
lemma statesLaw_zero : M.statesLaw 0 μ π = μ.map fun s _ ↦ s := by
  have hτ : (fun τ : Fin 1 → 𝓢 ↦ τ) = (fun s _ ↦ s) ∘ fun τ ↦ τ 0 := by
    funext τ i
    rw [Function.comp_apply, Fin.fin_one_eq_zero i]
  calc M.statesLaw 0 μ π = (M.statesLaw 0 μ π).map ((fun s _ ↦ s) ∘ fun τ ↦ τ 0) := by
        rw [← hτ, Measure.map_id']
    _ = μ.map fun s _ ↦ s := by
        rw [← Measure.map_map (g := fun s (_ : Fin 1) ↦ s) (f := fun τ : Fin 1 → 𝓢 ↦ τ 0)
          (Measurable.of_eval fun _ ↦ measurable_id) (measurable_pi_apply 0),
          hasLaw_statesLaw_zero.map_eq]

/-- **Markov property of the states of an episode**: under the law of the state sequence of an
episode of the Markov policy `π`, the state of the step `h + 1` has conditional law
`∫ P_h(· | s_h, a) dπ_h(a | s_h)` given the states `s_0, …, s_h`. -/
theorem hasCondDistrib_statesLaw (h : Fin H) :
    HasCondDistrib (fun τ : Fin (H + 1) → 𝓢 ↦ τ h.succ)
      (fun τ (i : Fin (h + 1)) ↦ τ (Fin.castLE (Nat.succ_le_succ h.isLt.le) i))
      ((M.trans h ∘ₖ (Kernel.id ×ₖ π h)).comap (fun τ ↦ τ (Fin.last h))
        (measurable_pi_apply _)) (M.statesLaw H μ π) := by
  have h' := isAlgEnvSeq_episode M μ π
  have hc := hasCondDistrib_obs_fst_add_one_states (Measure.ae_map_prodMk_right_snd_eq μ 0) h' h
  rw [zero_add] at hc
  -- transfer the conditional law from the trajectories to their state sequences; composed with
  -- the state sequence, the two functions of the statement are those of `hc` by definition, since
  -- `(h.succ : ℕ) = h + 1` and `(Fin.castLE _ i : ℕ) = i` hold by `rfl`
  exact hc.of_comp_hasLaw (hasLaw_statesLaw h')
    (Measurable.of_eval fun _ ↦ measurable_pi_apply _).aemeasurable
    (measurable_pi_apply _).aemeasurable

/-- **The reward and the next state of a step given the past of the episode**: under the joint law
of the states and the rewards of an episode of the Markov policy `π`, the pair `(r_h, s_{h+1})` has
conditional law `∫ R_h(s_h, a) ⊗ P_h(s_h, a) dπ_h(a | s_h)` given the states `s_0, …, s_h` and the
rewards `r_0, …, r_{h-1}`. -/
theorem hasCondDistrib_episodeLaw (h : Fin H) :
    HasCondDistrib (fun e : (Fin (H + 1) → 𝓢) × (Fin H → ℝ) ↦ (e.2 h, e.1 h.succ))
      (fun e ↦ ((fun i : Fin (h + 1) ↦ e.1 (Fin.castLE (Nat.succ_le_succ h.isLt.le) i)),
        fun i : Fin h ↦ e.2 (Fin.castLE h.isLt.le i)))
      ((((M.reward h ×ₖ M.trans h) ∘ₖ (Kernel.id ×ₖ π h)).comap (fun τ ↦ τ (Fin.last h))
        (measurable_pi_apply _)).prodMkRight (Fin h → ℝ)) (M.episodeLaw H μ π) := by
  have h' := isAlgEnvSeq_episode M μ π
  have hc := hasCondDistrib_feedback_obs_fst_add_one_states
    (Measure.ae_map_prodMk_right_snd_eq μ 0) h' h
  rw [zero_add] at hc
  -- transfer the conditional law from the trajectories to their episodes; composed with the states
  -- and the rewards of the episode, the functions of the statement are those of `hc` by definition
  exact hc.of_comp_hasLaw (hasLaw_episodeLaw h') (by fun_prop) (by fun_prop)

/-- The state sequence of an episode of horizon `H + 1`, split into its first `H + 1` states and
its last state, has the law of an episode of horizon `H` followed by a state drawn from
`M.stateKernel π H` at the state of the step `H`. -/
lemma map_finSuccProd_statesLaw :
    (M.statesLaw (H + 1) μ π).map (MeasurableEquiv.finSuccProd 𝓢 (H + 1)) =
      M.statesLaw H μ π ⊗ₘ
        (M.stateKernel π H).comap (fun τ ↦ τ (Fin.last H)) (measurable_pi_apply _) := by
  have hc := (hasCondDistrib_statesLaw (M := M) (H := H + 1) (μ := μ) (π := π)
    (Fin.last H)).map_eq
  simp only [Fin.val_last, ← stateKernel_def] at hc
  have hf : (fun τ : Fin (H + 1 + 1) → 𝓢 ↦ ((fun i : Fin (H + 1) ↦
      τ (Fin.castLE (Nat.succ_le_succ (Fin.last H).isLt.le) i)), τ (Fin.last H).succ)) =
      MeasurableEquiv.finSuccProd 𝓢 (H + 1) := by
    funext τ
    rw [MeasurableEquiv.finSuccProd_apply, Fin.succ_last]
    -- `Fin.castLE _ i` and `i.castSucc` are the same element of `Fin (H + 1 + 1)`
    rfl
  rw [← hf]
  -- the states before the last step are read by `Fin.castLE`, which is `Fin.init` by definition
  exact hc.trans (congrArg (· ⊗ₘ _) (by rw [← map_init_statesLaw (H := H)]; rfl))

/-- **Chain rule for the state laws of an episode**: for two episodic MDPs `M` and `M'` with a
countably generated state space, played with the same Markov policy `π` from the same initial
law `μ`, the relative entropy between the laws of the state sequences of an episode of horizon `H`
is the sum over the steps `h < H` of the expected relative entropy between the next-state laws
`M.stateKernel π h` and `M'.stateKernel π h` at the state of the step `h`, the expectation being
under the episode law of `M`. -/
theorem klDiv_statesLaw_eq_sum [MeasurableSpace.CountablyGenerated 𝓢]
    (M' : EpisodicMDP 𝓢 𝓐) :
    klDiv (M.statesLaw H μ π) (M'.statesLaw H μ π) =
      ∑ h : Fin H, ∫⁻ τ, klDiv (M.stateKernel π h (τ h.castSucc))
        (M'.stateKernel π h (τ h.castSucc)) ∂(M.statesLaw H μ π) := by
  induction H with
  | zero =>
    -- an episode of horizon `0` is its initial state, of law `μ` under both MDPs
    rw [statesLaw_zero, statesLaw_zero, klDiv_self, Finset.univ_eq_empty, Finset.sum_empty]
  | succ H ih =>
    have hm (κ η : Kernel 𝓢 𝓢) [IsFiniteKernel κ] [IsFiniteKernel η] (i : Fin (H + 1)) :
        Measurable fun τ : Fin (H + 1) → 𝓢 ↦ klDiv (κ (τ i)) (η (τ i)) :=
      (Kernel.measurable_klDiv κ η).comp (measurable_pi_apply i)
    -- the state of the last step has the law `stateKernel π H` at the previous state, under `M`
    -- and under `M'`, given the states before it
    rw [← klDiv_map_measurableEquiv _ _ (MeasurableEquiv.finSuccProd 𝓢 (H + 1)),
      map_finSuccProd_statesLaw, map_finSuccProd_statesLaw,
      TauCeti.klDiv_compProd_eq_add_lintegral, ih, Fin.sum_univ_castSucc,
      ← map_init_statesLaw (H := H)]
    -- both sides integrate the same functions of the states, read through `Fin.init`
    simp only [Kernel.comap_apply]
    congr 1
    · refine Finset.sum_congr rfl fun h _ ↦ ?_
      rw [lintegral_map (hm _ _ _) measurable_finInit]
      simp [Fin.init_def]
    · rw [lintegral_map (hm _ _ _) measurable_finInit]
      simp [Fin.init_def]

/-- **The expected return of an episode** is the value `∫ V^π_0 dμ` of the Markov policy `π`,
for rewards bounded by `C`. -/
theorem integral_sum_episodeLaw {C : ℝ} (hM : M.RewardsIn (Set.Icc (-C) C)) :
    ∫ e, ∑ h, e.2 h ∂(M.episodeLaw H μ π) = ∫ s, M.value H π 0 s ∂μ := by
  have hv := integral_sum_feedback_eq_integral_value (H := H) hM
    (Measure.ae_map_prodMk_right_snd_eq μ 0) (isAlgEnvSeq_episode M μ π)
  have hmap : ∫ p : 𝓢 × ℕ, M.value H π 0 p.1 ∂(μ.map fun s ↦ (s, 0)) =
      ∫ s, M.value H π 0 s ∂μ :=
    integral_map measurable_prodMk_right.aemeasurable
      ((measurable_value 0).comp measurable_fst).aestronglyMeasurable
  rw [Nat.sub_zero, hmap] at hv
  rw [episodeLaw, integral_map (by fun_prop) (by fun_prop), ← hv]
  congr 1 with x
  exact Fin.sum_univ_eq_sum_range (fun n ↦ IT.feedback n x) H

end Laws

/-! ### The episode-level environments -/

section EpisodeEnv

variable [Nonempty 𝓢] [Finite 𝓢] [Countable 𝓐] [MeasurableSingletonClass 𝓢]
  [MeasurableSingletonClass 𝓐] [Nonempty 𝓐]

/-- The kernel from `H`-step policies to the law of the state sequence of an episode played with
the policy from the initial law `μ`. -/
noncomputable def statesKernel : Kernel (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) where
  toFun π := M.statesLaw H μ (π.toKernel fun _ ↦ measurable_of_countable _)
  measurable' := measurable_of_countable _

@[simp]
lemma statesKernel_apply (π : Policy 𝓢 𝓐 H) :
    M.statesKernel H μ π = M.statesLaw H μ (π.toKernel fun _ ↦ measurable_of_countable _) :=
  (rfl)

instance : IsMarkovKernel (M.statesKernel H μ) :=
  ⟨fun π ↦ by rw [statesKernel_apply]; infer_instance⟩

/-- The kernel from `H`-step policies to the joint law of the state sequence and the reward
sequence of an episode played with the policy from the initial law `μ`. -/
noncomputable def episodeKernel :
    Kernel (Policy 𝓢 𝓐 H) ((Fin (H + 1) → 𝓢) × (Fin H → ℝ)) where
  toFun π := M.episodeLaw H μ (π.toKernel fun _ ↦ measurable_of_countable _)
  measurable' := measurable_of_countable _

@[simp]
lemma episodeKernel_apply (π : Policy 𝓢 𝓐 H) :
    M.episodeKernel H μ π = M.episodeLaw H μ (π.toKernel fun _ ↦ measurable_of_countable _) :=
  (rfl)

instance : IsMarkovKernel (M.episodeKernel H μ) :=
  ⟨fun π ↦ by rw [episodeKernel_apply]; infer_instance⟩

/-- Forgetting the rewards maps the episode laws of `M.episodeEnv H μ` to those of
`M.statesEnv H μ`. -/
@[simp]
lemma map_fst_episodeKernel : (M.episodeKernel H μ).map Prod.fst = M.statesKernel H μ := by
  ext π : 1
  rw [Kernel.map_apply _ measurable_fst, episodeKernel_apply, map_fst_episodeLaw,
    statesKernel_apply]

/-- The first state of an episode of an `H`-step policy has the initial law `μ`. -/
lemma hasLaw_statesKernel_zero [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) :
    HasLaw (fun τ ↦ τ 0) μ (M.statesKernel H μ π) := by
  rw [statesKernel_apply]
  exact hasLaw_statesLaw_zero

/-- The first state of an episode of an `H`-step policy, read from the joint law of the states
and the rewards, has the initial law `μ`. -/
lemma hasLaw_episodeKernel_zero [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) :
    HasLaw (fun y ↦ y.1 0) μ (M.episodeKernel H μ π) := by
  have h := M.hasLaw_statesKernel_zero H μ π
  rw [← map_fst_episodeKernel, Kernel.map_apply _ measurable_fst] at h
  exact h.comp ⟨measurable_fst.aemeasurable, rfl⟩

/-- Under the state law of an episode of an `H`-step policy `π`, the state-action pair of the step
`h` has law `M.occupancy π μ h`, the occupancy measure of `π`. -/
lemma hasLaw_state_action_statesKernel [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) (h : Fin H) :
    HasLaw (fun τ ↦ (τ h.castSucc, π h (τ h.castSucc)))
      (M.occupancy (π.toKernel fun _ ↦ measurable_of_countable _) μ h) (M.statesKernel H μ π) := by
  rw [statesKernel_apply]
  refine HasLaw.comp ⟨(measurable_of_countable fun s ↦ (s, π h s)).aemeasurable, ?_⟩
    (hasLaw_statesLaw_apply h.castSucc)
  simp only [occupancy_def, Policy.toKernel_def, Measure.compProd_deterministic, Policy.extend_fin,
    Fin.val_castSucc]

/-- Under the state law of an episode of an `H`-step policy `π`, the mean of a function `f` of the
state that follows the step `h` is the mean of its integral against `M.trans h` at the state-action
pair of the step `h`. -/
lemma integral_succ_statesKernel [IsProbabilityMeasure μ] (π : Policy 𝓢 𝓐 H) (h : Fin H)
    (f : 𝓢 → ℝ) :
    ∫ τ, f (τ h.succ) ∂(M.statesKernel H μ π) =
      ∫ τ, ∫ s, f s ∂(M.trans h (τ h.castSucc, π h (τ h.castSucc))) ∂(M.statesKernel H μ π) := by
  have h_succ : HasLaw (fun τ ↦ τ h.succ)
      (stateMarginal M.trans (π.toKernel fun _ ↦ measurable_of_countable _) μ (h + 1))
      (M.statesKernel H μ π) := by
    rw [statesKernel_apply]
    exact hasLaw_statesLaw_apply h.succ
  have h1 := h_succ.integral_comp (measurable_of_countable f).aestronglyMeasurable
  have h2 := (M.hasLaw_state_action_statesKernel H μ π h).integral_comp
    (f := fun p ↦ ∫ s, f s ∂(M.trans h p)) (measurable_of_countable _).aestronglyMeasurable
  exact h1.trans ((integral_stateMarginal_add_one .of_finite).trans h2.symm)

/-- **Chain rule for the episode laws of an `H`-step policy**: for two episodic MDPs `M` and `M'`,
the relative entropy between the laws of the state sequences of an episode of the `H`-step
policy `π` from the initial law `μ` is
`∑_{h < H} E_M[KL(P_h(s_h, π_h(s_h)) ‖ P'_h(s_h, π_h(s_h)))]`, the expectation being under the
episode law of `M`. -/
theorem klDiv_statesKernel_eq_sum [IsProbabilityMeasure μ] (M' : EpisodicMDP 𝓢 𝓐)
    (π : Policy 𝓢 𝓐 H) :
    klDiv (M.statesKernel H μ π) (M'.statesKernel H μ π) =
      ∑ h : Fin H, ∫⁻ τ, klDiv (M.trans h (τ h.castSucc, π h (τ h.castSucc)))
        (M'.trans h (τ h.castSucc, π h (τ h.castSucc))) ∂(M.statesKernel H μ π) := by
  simp only [statesKernel_apply, klDiv_statesLaw_eq_sum, Policy.toKernel_def,
    stateKernel_deterministic_apply, Policy.extend_fin]

/-- **Chain rule for the episode laws of an `H`-step policy**, with occupancy measures: the relative
entropy between the laws of the state sequences of an episode of the `H`-step policy `π` in two
episodic MDPs `M` and `M'` is `∑_{h < H} ∫ KL(P_h(s, a) ‖ P'_h(s, a)) dd^π_h(s, a)`, with
`d^π_h` the occupancy measure of `π` in `M` at the step `h`. -/
theorem klDiv_statesKernel_eq_sum_lintegral_occupancy [IsProbabilityMeasure μ]
    (M' : EpisodicMDP 𝓢 𝓐) (π : Policy 𝓢 𝓐 H) :
    klDiv (M.statesKernel H μ π) (M'.statesKernel H μ π) =
      ∑ h : Fin H, ∫⁻ p, klDiv (M.trans h p) (M'.trans h p)
        ∂(M.occupancy (π.toKernel fun _ ↦ measurable_of_countable _) μ h) := by
  rw [klDiv_statesKernel_eq_sum]
  refine Finset.sum_congr rfl fun h _ ↦ ?_
  exact (M.hasLaw_state_action_statesKernel H μ π h).lintegral_comp
    (Kernel.measurable_klDiv (M.trans h) (M'.trans h)).aemeasurable

/-- If two episodic MDPs `M` and `M'` have the same deterministic rewards `r`, the relative entropy
between the joint laws of the states and the rewards of an episode of an `H`-step policy is that
between the laws of the states. -/
theorem klDiv_episodeKernel_eq_of_hasRewardFn [IsProbabilityMeasure μ] {M M' : EpisodicMDP 𝓢 𝓐}
    {r : ℕ → 𝓢 → 𝓐 → ℝ} (hM : M.HasRewardFn r) (hM' : M'.HasRewardFn r) (π : Policy 𝓢 𝓐 H) :
    klDiv (M.episodeKernel H μ π) (M'.episodeKernel H μ π) =
      klDiv (M.statesKernel H μ π) (M'.statesKernel H μ π) := by
  refine le_antisymm ?_ ?_
  · simp only [episodeKernel_apply, statesKernel_apply, Policy.toKernel_def,
      episodeLaw_deterministic_of_hasRewardFn hM, episodeLaw_deterministic_of_hasRewardFn hM']
    exact klDiv_map_le _ _ (by fun_prop)
  · rw [← map_fst_episodeKernel, ← map_fst_episodeKernel, Kernel.map_apply _ measurable_fst,
      Kernel.map_apply _ measurable_fst]
    exact klDiv_map_le _ _ measurable_fst

/-- The episode-level environment of the episodic MDP `M` with horizon `H` and initial law `μ`,
in which the learner observes the state sequences only, the rewards being known: at each round,
the learner plays an `H`-step policy and observes the state sequence of the episode. -/
noncomputable def statesEnv : Environment Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) :=
  Environment.bandit (M.statesKernel H μ)

/-- The episode-level environment of the episodic MDP `M` with horizon `H` and initial law `μ`,
in which the learner observes the state sequences and the reward sequences: at each round, the
learner plays an `H`-step policy and observes the states and the rewards of the episode. -/
noncomputable def episodeEnv :
    Environment Unit (Policy 𝓢 𝓐 H) ((Fin (H + 1) → 𝓢) × (Fin H → ℝ)) :=
  Environment.bandit (M.episodeKernel H μ)

lemma statesEnv_def : M.statesEnv H μ = Environment.bandit (M.statesKernel H μ) :=
  (rfl)

lemma episodeEnv_def : M.episodeEnv H μ = Environment.bandit (M.episodeKernel H μ) :=
  (rfl)

variable {M H μ} {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsFiniteMeasure P]
  {O : ℕ → Ω → Unit} {X : ℕ → Ω → Policy 𝓢 𝓐 H}

/-- In a run of the episode-level environment `M.statesEnv H μ`, the state sequence of the
episode `t` has the law of an episode of the policy `X t` of the episode `t`. -/
lemma hasCondDistrib_feedback_statesEnv {Y : ℕ → Ω → Fin (H + 1) → 𝓢}
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (h : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (t : ℕ) :
    HasCondDistrib (Y t) (X t) (M.statesKernel H μ) P :=
  h.hasCondDistrib_feedback_bandit t

omit [Nonempty 𝓢] in
/-- In a run of any algorithm whose actions are `H`-step policies, for a bounded function `f` of the
history of the first `k` episodes and of a state-action pair, the integral of `f` against the
occupancy measure at the step `h` of the policy `X k` is integrable. -/
lemma integrable_integral_occupancy_history [IsProbabilityMeasure μ] {𝓨 : Type*} [Countable 𝓨]
    {m𝓨 : MeasurableSpace 𝓨} [MeasurableSingletonClass 𝓨] {Y : ℕ → Ω → 𝓨}
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) 𝓨} {env : Environment Unit (Policy 𝓢 𝓐 H) 𝓨}
    (hr : IsAlgEnvSeq O X Y alg env P) (k h : ℕ) {f : Hist Unit (Policy 𝓢 𝓐 H) 𝓨 k → 𝓢 × 𝓐 → ℝ}
    {C : ℝ} (hf : ∀ x p, |f x p| ≤ C) :
    Integrable (fun ω ↦ ∫ p, f (history O X Y k ω) p
      ∂(M.occupancy ((X k ω).toKernel fun _ ↦ measurable_of_countable _) μ h)) P := by
  have hm : Measurable fun ω ↦ (history O X Y k ω, X k ω) :=
    (hr.measurable_history k).prodMk (hr.measurable_action k)
  refine (LMLExplore.integrable_of_abs_le (f := fun z : Hist Unit (Policy 𝓢 𝓐 H) 𝓨 k ×
    Policy 𝓢 𝓐 H ↦ ∫ p, f z.1 p
      ∂(M.occupancy (z.2.toKernel fun _ ↦ measurable_of_countable _) μ h))
    (measurable_of_countable _) (fun z ↦ LMLExplore.abs_integral_le_of_abs_le (hf z.1))
    (P.map fun ω ↦ (history O X Y k ω, X k ω))).comp_measurable hm

/-- **Occupancy measures along a run**: in a run of the episode-level environment
`M.statesEnv H μ`, for a bounded function `f` of the history of the first `k` episodes and of a
state-action pair, the expected integral of `f` against the occupancy measure at the step `h` of the
policy `X k` is the expectation of `f` at the state-action pair visited by the step `h` of the
episode `k`. -/
theorem integral_integral_occupancy_statesEnv [IsProbabilityMeasure μ] {Y : ℕ → Ω → Fin (H + 1) → 𝓢}
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢)}
    (hr : IsAlgEnvSeq O X Y alg (M.statesEnv H μ) P) (k : ℕ) (h : Fin H)
    {f : Hist Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) k → 𝓢 × 𝓐 → ℝ} {C : ℝ}
    (hf : ∀ x p, |f x p| ≤ C) :
    ∫ ω, ∫ p, f (history O X Y k ω) p
        ∂(M.occupancy ((X k ω).toKernel fun _ ↦ measurable_of_countable _) μ h) ∂P =
      ∫ ω, f (history O X Y k ω) (Y k ω h.castSucc, X k ω h (Y k ω h.castSucc)) ∂P := by
  -- the episode `k` has law `M.statesKernel H μ (X k)` given the history and the policy `X k`
  have hcd := hr.hasCondDistrib_feedback k
  rw [statesEnv_def, feedback_bandit] at hcd
  have hint := LMLExplore.integrable_of_abs_le
    (f := fun z : ((Hist Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) k × Unit) × Policy 𝓢 𝓐 H) ×
      (Fin (H + 1) → 𝓢) ↦ f z.1.1.1 (z.2 h.castSucc, z.1.2 h (z.2 h.castSucc)))
    (measurable_of_countable _) (fun _ ↦ hf _ _)
    (P.map (fun ω ↦ ((history O X Y k ω, O k ω), X k ω)) ⊗ₘ (M.statesKernel H μ).prodMkLeft _)
  rw [hcd.integral_comp_prodMk_eq_integral_integral hint]
  refine integral_congr_ae (.of_forall fun ω ↦ ?_)
  exact ((M.hasLaw_state_action_statesKernel H μ (X k ω) h).integral_comp
    (measurable_of_countable _).aestronglyMeasurable).symm

/-- In a run of the episode-level environment `M.episodeEnv H μ`, the state and reward sequences
of the episode `t` have the law of an episode of the policy `X t` of the episode `t`. -/
lemma hasCondDistrib_feedback_episodeEnv {Y : ℕ → Ω → (Fin (H + 1) → 𝓢) × (Fin H → ℝ)}
    {alg : Algorithm Unit (Policy 𝓢 𝓐 H) ((Fin (H + 1) → 𝓢) × (Fin H → ℝ))}
    (h : IsAlgEnvSeq O X Y alg (M.episodeEnv H μ) P) (t : ℕ) :
    HasCondDistrib (Y t) (X t) (M.episodeKernel H μ) P :=
  h.hasCondDistrib_feedback_bandit t

end EpisodeEnv

end EpisodicMDP

/-- A best policy identification algorithm with horizon `H`: an identification algorithm that
plays an `H`-step policy at each episode, observes the state sequence of the episode, and
outputs an `H`-step policy. -/
abbrev BPIAlg (𝓢 𝓐 : Type*) [MeasurableSpace 𝓢] [MeasurableSpace 𝓐] (H : ℕ) :=
  IdentAlg Unit (Policy 𝓢 𝓐 H) (Fin (H + 1) → 𝓢) (Policy 𝓢 𝓐 H)

end Learning.MDP.Episodic
