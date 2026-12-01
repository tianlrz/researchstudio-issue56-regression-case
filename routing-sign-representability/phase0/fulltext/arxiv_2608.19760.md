# Credit Without Ground Truth: Auditing Step-Level Credit Assignment in LLM Agents Against Executed Replay

paper_id: arxiv:2608.19760
tier: A
source_used: html_arxiv
warning: none

## Intro

Agentic reinforcement learning is converging on a bet: train LLM agents through long tool-use
episodes by scoring each step, not just the outcome. Step-level credit signals —
LLM judges scoring turns, outcome-conditioned log-probability ratios, the policy’s own
confidence — are moving from evaluation harnesses into training loops
(
Tan et al., 2025
;
Li et al., 2026c
;
Tan et al., 2026
;
Chen et al., 2026
;
Zhang et al., 2026
)
, and surveys
catalogue dozens of methods built on them
(
Zhang, 2026
)
. The bet rests on an assumption that, to our knowledge,
no one has tested: that the credit these signals assign to a step tracks what the step actually
contributed to the outcome. C3 audits multi-agent credit against its own replay
advantages
(
Chen et al., 2026
)
; grading signals already in LLM-agent training use against an executed replay ground truth that consults none of the audited signals is a different object (Appendix
Q
).
The signals we audit are semantics- and likelihood-derived; a separate family derives step
credit from returns under exact state matching and reports substantial gains on this
environment
(
Feng et al., 2025
;
Li et al., 2026b
)
. Those estimators are outside
our audited set, and our null does not speak to them.
Existing evaluations measure something else: step-level benchmarks grade credit signals against
annotated step correctness
(
Zhang et al., 2025
;
Liu et al., 2026
)
. But a correct step can contribute nothing (the
trajectory was already determined) and an incorrect one can be pivotal (it opened the state from
which recovery happened); correctness and contribution are different quantities, and only the
second is what a training loop pays for. Auditing the signals the field actually trains on, at
the level they operate requires ground truth for
contribution itself.
We build that ground truth by executed replay. At each decision point of a collected trajectory,
we re-sample alternative actions the policy itself supports, roll each forward to completion,
and measure the shift in the outcome distribution — a per-step causal effect with a
per-estimate noise floor and an explicit resolution bound. Nothing in the construction consults the credit signals
under audit.
The ground truth itself is the first surprise: under a third of decision points exhibit a nonzero replay contrast at the achieved sampling resolution — and
measurability is model-dependent
:
the no-counterfactual fraction differs by a factor of two between two similar-scale policies.
Against it, the null holds wherever the instrument can decide: the implicit family ranks steps no better than its own marginal-matched shuffled control in either model family or instrument generation, and the judge family is inconclusive at the achieved target reliability. The mechanism is identifiable: implicit credit largely echoes the policy’s fluency (median rank correlation
+
0.75
+0.75
, replicated across families); conditioning on outcome adds no causal information. In a seven-arm pre-registered training experiment, differences between credit rules are statistically consistent with mediation by effective training
dose
in this design — sparser credit buys fewer optimizer steps — not by credit content.
Our contributions, by type:
1.
Measurement.
A measurability map of replay ground truth in a replayable
single-agent tool environment: measurability itself is model-dependent in both directions — steps are unmeasurable because the policy supports no alternative or the outcome is already absorbed.
2.
Audit.
In a replayable single-agent tool environment, no off-the-shelf signal —
judge scores, implicit outcome-conditioned logprob ratios, outcome conditioning itself, or the
policy’s own confidence — shows reliable incremental fidelity beyond its own matched control;
corrected for replay-target reliability, implicit fidelity is bounded near zero and the judge
signal is inconclusive at the achieved target reliability.
3.
Mechanism.
The implicit family’s scores are a fluency echo, replicated across two
model families on three pre-registered supports; the outcome-conditioned increment carries no
causal information, with the primary evidence on the Qwen policy.
4.
Decision rule (cost-only).
A frozen confidence-routing rule that cuts judge calls
by
13.1
13.1
% per turn and
14.0
14.0
% per trajectory — the two granularities move oppositely and
are always reported together — with chance-level pivotal recall, and prospective deployment
of the router is not evaluated.
5.
Protocol.
Four named, measured instruments operationalizing fields of the survey’s CA-ID card
(
Zhang, 2026
)
: dose matching, measured perturbation strength for controls, an MDE ladder for training nulls, and a four-dimension integrity taxonomy and its incident catalogue.
Our method-level contributions are the decision rule and the protocols, not an end-to-end
system.

## Method

Our instrument is executed replay: at each decision point of a collected trajectory we re-execute the environment under sampled alternative actions and measure how the outcome distribution shifts. We instantiate it in ALFWorld, a replayable single-agent tool environment, with Qwen2.5-7B-Instruct as the policy: 50 trajectories on a task list frozen before collection, sampled at temperature 0.7 under the HCAPO method’s published ALFWorld agent template
(
Tan et al., 2026
)
, extracted verbatim from its appendix. Environment determinism was verified before collection and re-verified on every host that touched the data (one trajectory hash, four independent environments), enforcing the re-feed versus checkpoint-restore distinction of
Zhang (2026, §2.3)
. A concurrent formalization validates the same instrument under planted effects
(
Shah, 2026
)
; the contrast is in
Appendix
Q
.
The audited signals are the two families of step-level credit that agentic RL pipelines train on. The
implicit
family is HCAPO’s outcome-conditioned token log-probability ratio
ρ
t
\rho_{t}
, computed exactly as published; its scorer is the policy checkpoint itself, by HCAPO’s design; the instrument constants, the hindsight-injection construction, and the
matched
policy
scoring mode are detailed in Appendix
L
.
Ground truth at a turn is a contrast between two outcome distributions, never a single continuation. At every action turn
t
t
we re-execute the factual action at least three times and sample
K
=
4
K{=}4
distinct admissible alternatives from the same policy snapshot at the collection temperature (within 300 seeded draws), rolling each alternative to terminal at least three times; the replay advantage is
A
replay
​
(
t
)
=
mean
⁡
(
outcome
∣
factual replays at
​
t
)
−
mean
⁡
(
outcome
∣
alternative rollouts at
​
t
)
A_{\mathrm{replay}}(t)=\operatorname{mean}(\text{outcome}\mid\text{factual replays at }t)-\operatorname{mean}(\text{outcome}\mid\text{alternative rollouts at }t)
.
The realized continuation is never used as the factual estimate. When four distinct admissible alternatives cannot be sampled, the policy-supported counterfactual is
undefined
there; such turns are excluded and counted, not imputed. Under Qwen2.5-7B this leaves 1,768 complete turns of 2,034 intervened; the exclusion is itself a finding (Section
3
). Prefix-restore determinism held across the full sweep: zero divergences over the 20,538 replay rollouts archived at the E010 checkpoint.
The same factual replicas give the estimator its noise floor and its resolution; the construct is the replica noise floor of
Zhang (2026)
. Per turn,
σ
floor
​
(
t
)
\sigma_{\mathrm{floor}}(t)
is the standard deviation of the outcome across factual replays, and a turn is
pivotal
exactly when
A
replay
​
(
t
)
≠
0
A_{\mathrm{replay}}(t)\neq 0
under the literal stored value — no significance filter, no floor threshold. Because outcomes are discrete and replicas few, exact zeros are common: 69.5% of complete turns carry
A
replay
=
0
A_{\mathrm{replay}}=0
, and for the 1,184 turns where both arms are all-zero the data exclude only
|
Δ
​
p
|
>
0.632
|\Delta p|>0.632
at one-sided 95% confidence. Every zero in this paper is therefore a resolution-bounded statement — “indistinguishable from the factual action at the achieved sampling resolution” — and never a claim of no causal effect.
Fidelity is scored where credit is consumed: within trajectories. For each family we compute the within-trajectory Spearman correlation between the credit values and
A
replay
A_{\mathrm{replay}}
, aggregated as the median across trajectories with a 10,000-resample bootstrap interval; trajectories on which the statistic is degenerate (fewer than four complete turns, or constant
A
replay
A_{\mathrm{replay}}
) are excluded from this computation only, symmetrically across families, and counted. Random, uniform, and within-trajectory shuffled credit — the shuffle preserves each trajectory’s marginal exactly — run through the identical pipeline in the same batch. The verdict order is frozen and its controls gate comes first: a family whose interval overlaps its own shuffled control’s is placebo-level regardless of its point estimate. Three structural bias tests accompany the verdicts under a Holm correction over all six family-level hypotheses; one of them, T3, carries a registered directional prediction — positive for the implicit family — that fluent, high-probability actions receive inflated credit regardless of causal effect.
Thresholds, exclusion rules, and the verdict order were frozen and signed before collection under immutable tags; every number here is regenerated by script from raw artifacts, never transcribed; checkpoints are content-verified shard-by-shard before any stage loads them (Section
8
). The audit is repeated in a second model family, Llama-3.1-8B-Instruct. For the implicit family the swap changes the measured object, the scoring instrument, and the ruler at once — HCAPO’s scorer
is
the policy, and replay truth is defined over the policy’s own action distribution — so the cross-family run tests the system-level claim, that a policy’s own implicit credit ranks steps no better than its own marginal-matched shuffled control against its own replay ground truth, under a second system; it does not evaluate the scoring instrument apart from the policy. The Llama arm collected 28 trajectories, 27 of which enter the analysis set after one exclusion. Its replay layer was re-executed in full under a corrected instrument after a chat-template defect was found and quantified (Section
8
); its coverage is stated once here
1
1
1
Coverage 88.3% (1,082/1,225 parseable turns). Missingness is concentrated exclusively in long (
≥
\geq
44-turn) trajectories (13/28 partially covered; short/medium buckets 100%). The 143 turns outside the analysis set — 142 never generated at the cap trip
+
+
1 unparseable — were not re-run, by pre-registered precedent (
∼
\sim
1% expected conversion). Length-sensitive quantities inherit this caveat (gate disclosure: Section
8
).
and inherited by every Llama-side quantity.
