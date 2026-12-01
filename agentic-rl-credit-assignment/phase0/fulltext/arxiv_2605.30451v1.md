# VeriGate: Verifier-Gated Step-Level Supervision for GRPO

paper_id: arxiv:2605.30451v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Reinforcement learning with verifiable rewards (RLVR) has become a core driver of progress in large reasoning models (LRMs)
(
Jaech et al., 2024
,
Guo et al., 2025
,
Team et al., 2025
)
. In domains such as mathematics, GRPO
(
Shao et al., 2024
)
is especially appealing because it trains on verifier-based outcome rewards without a separate reward model or critic
(
Lambert et al., 2024
,
Guo et al., 2025
)
. This makes it efficient, relatively stable, and grounded in verifiable correctness. But the same outcome-only design is also GRPO’s main weakness on hard reasoning problems. Because GRPO assigns a single scalar reward to the full reasoning trajectory, it suffers from zero-gradient collapse when sampled trajectories receive identical verifier rewards
(
Sun et al., 2025
)
, provides no step-level credit assignment so all tokens in a correct solution are reinforced equally
(
Zhang et al., 2025a
)
, and offers weak guidance for exploration and generalization
(
Yue et al., 2025
,
Bragg and Herbert, 2018
,
Chen et al., 2025
,
Ruan et al., 2025
,
Wu et al., 2026
,
Yan et al., 2026
)
. In short, verifier rewards are trustworthy but too sparse to teach the reasoning process, which motivates adding denser process supervision.
Process Reward Models (PRMs) are a natural way to provide this denser supervision: they score intermediate reasoning steps and can provide feedback that outcome-only training lacks
(
Lightman et al., 2023
,
Wang et al., 2024
,
Luo et al., 2024
,
Zhang et al., 2024
,
Zhang et al., 2025a
,
Yang et al., 2025
)
. In principle, this should help learning on hard prompts, improve credit assignment, and encourage more faithful reasoning trajectories.
But integrating PRMs into GRPO is not straightforward.
It requires addressing three coupled
challenges
.
(C1) Preserve verifier authority.
PRMs are learned models trained on imperfect supervision, so they inherit biases and blind spots, and the rewards they generate can be noisy; using them naively can let an imperfect signal override a trustworthy verifier and invite reward hacking.
(C2) Avoid brittle reward aggregation.
PRMs score individual steps, whereas GRPO is naturally driven by trajectory-level rewards; collapsing step scores into a single scalar induces compounding errors, because one biased step can distort the effective reward assigned to the whole response while discarding fine-grained credit assignment
(
Zhang et al., 2025a
)
.
(C3) Convert dense feedback into a GRPO-compatible objective.
Even if we keep PRM feedback dense, it still must be converted into a GRPO-compatible learning signal. Existing approaches typically fail on one or more of these fronts: PRM-as-outcome
(
Zhang et al., 2025a
)
methods replace the verifier with an aggregated PRM score, while intrinsic process supervision based methods use token-level, entropy which is unreliable and heavily constrained by the policy model’s own capabilities
(
Agrawal et al., 2025
,
Baker et al., 2025
,
Denison et al., 2024
)
.
This raises a central question:
Can we use dense step-level process feedback to fix GRPO’s zero-gradient and credit-assignment failures, without giving up the reliability of verifier-based rewards?
Verifier-gated process supervision.
We answer this question with
VeriGate
(Verifier-Gated Step-Level GRPO), a verifier-gated extension of GRPO that uses process supervision only when the verifier is uninformative. Concretely,
VeriGate
resolves the three challenges with three corresponding design choices.
(S1) Gate PRM supervision by verifier informativeness.
When verifier rewards induce a meaningful preference among sampled trajectories,
VeriGate
reduces exactly to standard GRPO; PRM supervision is used only when all sampled trajectories receive zero verifier reward and GRPO would otherwise produce zero reward-driven gradients.
(S2) Use future-cumulated rewards for continuation credit.
Instead of collapsing PRM step scores into a single trajectory-level scalar,
VeriGate
converts them into future-cumulated rewards so that each token is credited according to the quality of the continuation it enables.
(S3) Convert PRM feedback into group-normalized token-level advantages.
VeriGate
then transforms these future-cumulated rewards into a dense learning signal that directly replaces the degenerate trajectory-level GRPO update.
This design preserves the strongest property of RLVR while addressing its weakest point. Whenever correctness is distinguishable,
VeriGate
optimizes only the verifier signal. If the verifier assigns zero reward to all sampled responses and thus provides no reward-driven learning signal,
VeriGate
falls back to PRM-based process supervision. Because the PRM enters only through centered, normalized advantages built from future-cumulated rewards,
VeriGate
is invariant to prompt-wise positive affine transformations of those rewards, ruling out a common class of PRM reward hacking. The result is a simple drop-in modification to GRPO that improves exploration, yields more faithful reasoning updates, and substantially reduces the reward-hacking surface relative to PRM-as-outcome baselines.
Our Contributions.
•
Verifier-gated process supervision for GRPO.
We introduce
VeriGate
, a simple extension of GRPO that preserves standard verifier-based updates when they are informative and falls back to PRM-based token-level supervision only for all-zero verifier groups.
•
Continuation-aware token-level credit assignment.
Instead of collapsing PRM step scores into a single trajectory reward,
VeriGate
converts them into future-cumulated rewards and group-normalized token-level advantages, restoring dense learning signals precisely where outcome-only GRPO is silent.
•
Reduced susceptibility to PRM reward hacking.
We show that
VeriGate
is invariant to prompt-wise positive affine transformations of future-cumulated PRM rewards, limiting over-optimization of imperfect PRM signals relative to objectives that optimize aggregated PRM rewards.
•
Strong empirical gains.
Training on MATH and evaluating on six reasoning benchmarks,
VeriGate
improves average accuracy by
20
%
20\%
and
12
%
12\%
for 1.5B and 7B model respectively, substantially reduces zero-gradient failures and reward-hacking behavior, and improves reasoning quality relative to outcome-only GRPO and PRM-as-outcome baselines.

## Method

Our method starts from two observations. Outcome-only GRPO breaks down on the hard prompts where extra guidance is most needed. The most natural fix—replacing verifier rewards with PRM-derived trajectory rewards—introduces a different failure mode by over-optimizing an imperfect learned signal. For background on GRPO and the distinction between outcome and process rewards, see Appendix Section
C
. We make three points.
Table 1
:
Percentage of zero-reward prompts before and after one epoch of GRPO training for the Qwen2.5-Instruct models.
Model
Dataset
Base
1 epoch
1.5B
MATH
45.6
39.9
1.5B
DAPO-MATH
82.9
78.2
7B
MATH
41.7
39.3
7B
DAPO-MATH
79.2
77.5
Outcome-only GRPO suffers from reward degeneracy.
GRPO fails when all sampled trajectories in a group receive the same reward. If
r
1
=
⋯
=
r
G
r_{1}=\dots=r_{G}
for a group of size
G
G
, there is no within-group preference signal, so
A
i
=
0
A_{i}=0
for all
i
i
and the
advantage-driven
part of the GRPO update collapses to zero. This is the core
zero-gradient problem
discussed in prior work
Sun et al. (2025)
. Strictly speaking, the full gradient of the regularized objective need not vanish because the KL term still pushes the policy toward the reference model. Thus, on such degenerate batches, learning from reward disappears while only the KL-driven update remains, which can lead to policy drift or even unlearning on hard prompts.
For binary rewards
r
i
∈
{
0
,
1
}
r_{i}\in\{0,1\}
, the probability that the reward-driven GRPO update is degenerate is
ℙ
⁡
(
A
1
=
⋯
=
A
G
=
0
)
=
p
G
+
(
1
−
p
)
G
,
\mathbb{P}\!\left(A_{1}=\cdots=A_{G}=0\right)=p^{G}+(1-p)^{G},
where
p
=
ℙ
⁡
(
r
=
1
)
p=\mathbb{P}(r=1)
and
G
G
is the group size. This probability is high when
p
p
is close to
0
0
or
1
1
. The
p
≈
1
p\approx 1
regime corresponds to easy prompts and is mostly harmless. The real problem is
p
≈
0
p\approx 0
: on hard prompts, almost all sampled trajectories receive zero reward, updates vanish, and learning stalls exactly where the model most needs signal. Table
1
shows that many prompts remain in this degenerate regime even after one epoch of GRPO training.
Outcome rewards give no step-level credit assignment.
Outcome-only GRPO applies the same trajectory-level advantage to every token in a sampled response. If a trajectory
y
=
(
y
1
,
…
,
y
T
)
y=(y_{1},\dots,y_{T})
receives advantage
A
i
A_{i}
, the policy gradient scales every token log-probability by that same scalar. It therefore cannot separate genuinely useful steps from incidental or spurious ones, which is especially problematic in long mathematical reasoning where only a few intermediate steps determine the final answer. Verifier rewards are thus reliable but poor at local credit assignment: they say whether the answer is correct, not which steps deserve credit or blame. As a result, training can reinforce shortcuts that preserve accuracy without improving the reasoning process.
Naive PRM integration fixes sparsity but creates new risks.
The most direct response to reward sparsity is to aggregate step-level PRM scores into a single trajectory reward and optimize it instead of the verifier reward. Following
Zhang et al. (2025a)
, we call this family of approaches
PRM-as-ORM
, because it treats a process reward model as if it were an outcome reward model. Formally, let a PRM produce reasoning-step scores
r
ϕ
​
(
x
,
y
<
j
,
y
j
)
r_{\phi}(x,y_{<j},y_{j})
. A trajectory reward
R
⁡
(
x
,
y
)
R(x,y)
is then often formed either by the
minimum
,
R
⁡
(
x
,
y
)
=
min
j
=
1
S
​
r
ϕ
​
(
x
,
y
<
j
,
y
j
)
R(x,y)=\min_{j=1}^{S}r_{\phi}(x,y_{<j},y_{j})
, or by the
product
,
R
⁡
(
x
,
y
)
=
∏
j
=
1
S
r
ϕ
​
(
x
,
y
<
j
,
y
j
)
R(x,y)=\prod_{j=1}^{S}r_{\phi}(x,y_{<j},y_{j})
.
PRM-as-ORM is attractive because it replaces sparse verifier rewards with a dense learned signal. But it is risky for two reasons. First, any systematic PRM bias is lifted directly to the trajectory level. Second, because the objective is an
absolute
PRM-derived scalar, the policy can improve reward by exploiting generic patterns the PRM prefers even when they do not improve correctness. This is exactly the setting where reward hacking becomes likely
(
Agrawal et al., 2025
)
.
Figure
2
illustrates this risk. Even strong PRMs are much better calibrated on easier benchmarks than on harder ones. On MATH-500, PRM product scores align reasonably well with correctness. On OlympiadBench, and especially on DAPO-MATH-17k, the distributions are far more misaligned with ground truth, including many correct trajectories that still receive low PRM scores. Directly optimizing such a reward can therefore amplify PRM-specific biases rather than improve genuine reasoning quality.
Figure 2
:
Distribution of PRM product scores by correctness
on MATH-500
Hendrycks et al. (2021)
, OlympiadBench
He et al. (2024)
, and DAPO-MATH-17k
Yu et al. (2025)
. Ideally, correct traces should receive PRM scores close to 1, while incorrect traces should receive scores close to 0. On MATH-500, PRM scores are reasonably aligned with ground-truth correctness. On the more challenging datasets, especially DAPO-MATH-17k, the distributions become substantially more skewed, indicating a larger mismatch between PRM preference and actual correctness.
These observations motivate our design choice: use PRM supervision only when verifier rewards are uninformative, and keep it as a relative, step-level signal rather than a replacement outcome reward.
