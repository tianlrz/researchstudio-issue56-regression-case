# Rollout-Level Advantage-Prioritized Experience Replay for GRPO

paper_id: arxiv:2606.04560v2
tier: T3
source_used: html_arxiv
warning: none

## Intro

Reinforcement learning from verifiable rewards with Group Relative Policy Optimization
(
Shao et al., 2024
;
Guo et al., 2025
)
is a standard approach for post-training reasoning LLMs.
Producing a group of candidate rollouts per training prompt accounts for most of GRPO’s training cost
(
Baroian and Berger, 2026
;
Zheng et al., 2025b
)
.
Yet each rollout drives only a single gradient update before it is discarded.
This is especially wasteful for rollouts that carry a strong learning signal.
One example is a rare correct rollout in an otherwise-incorrect group.
Experience replay is one option, but it does not transfer directly to GRPO.
Policies drift quickly per gradient step, and stored rollouts become stale within a few updates
(
Fu et al., 2025
;
Zheng et al., 2025a
)
.
Such staleness can destabilize training, so explicit staleness control is required in any GRPO replay design.
We propose a
rollout-level
replay buffer for GRPO, where individual rollouts are stored and sampled.
The buffer bounds staleness via
age eviction
.
Each rollout’s age is the number of training steps elapsed since it was generated.
Any rollout older than
τ
max
\tau_{\max}
steps is removed.
The policy lag of any reused rollout is therefore bounded by
τ
max
\tau_{\max}
steps.
This step-level bound holds independently of buffer size or model scale, unlike a capacity-based rule.
The buffer-entry and eviction policy alone do not specify how the gradient batch is constructed.
A single unified buffer of fresh and stale rollouts can displace the fresh on-policy rollouts at a given step.
This is the standard DQN and PER pattern, and we refer to it as
pool composition
.
We instead adopt the
fresh-anchored composition
used in prior GRPO replay work
(
Zhan et al., 2026
;
Li et al., 2025
)
.
The fresh rollouts are retained in full.
Replay rollouts are drawn separately and then concatenated on top.
Each gradient step then includes an on-policy anchor.
Age eviction and fresh-anchored composition together bound worst-case policy lag.
Within each group, the standard normalization yields a per-rollout group-relative advantage
A
i
A_{i}
.
Rollouts with the largest absolute advantage
|
A
i
|
|A_{i}|
account for most of the learning signal
(
Lin et al., 2025
;
Zhu et al., 2026a
)
.
These are the within-group minority rollouts in skewed groups.
We adopt
|
A
i
|
|A_{i}|
as the replay priority signal and sample individual rollouts directly across the buffer.
This contrasts with prior GRPO replay schemes that operate at the granularity of the query.
Those schemes store and sample the
G
G
rollouts of each prompt together as a single bound unit, a setting we refer to as
query-level
replay
(
Zhan et al., 2026
;
Li et al., 2025
)
.
We train on the DeepScaleR-Preview prompt set
(
Luo et al., 2025b
)
at three Qwen3-Base scales of 0.6B, 1.7B, and 4B.
Our method outperforms GRPO and two naive replay baselines on five math benchmarks.
The 4B model shows the largest improvement of
+
4.35
+4.35
pp on the five-benchmark average.
The AES analysis shows that the efficiency margin over GRPO is also largest at 4B.
The pass@
k
k
analysis indicates a sampling-diversity gain along an axis that standard RLVR has been reported to narrow
(
Yue et al., 2025
)
.
The contributions of our work are as follows.
•
We propose a GRPO replay buffer that combines age eviction, fresh-anchored composition, and rollout-level
|
A
i
|
|A_{i}|
priority.
Our method outperforms GRPO and naive replay baselines at every scale.
Five-benchmark-average gains scale with model size and reach
+
0.38
+0.38
pp at 0.6B,
+
0.83
+0.83
pp at 1.7B, and
+
4.35
+4.35
pp at 4B.
See Section
4
, Section
5.2
, and Table
1
.
•
Per-axis ablations at 1.7B justify each component of the method.
A moderate age cap of
τ
max
=
10
\tau_{\max}=10
performs best and trades off replay volume against staleness.
Fresh-anchored composition is necessary at scale.
Its pool-composition alternative mixes stale rollouts with fresh ones and falls below GRPO at 4B.
Rollout-level
|
A
i
|
|A_{i}|
priority further leads on pass@
k
k
.
See Section
5.3
and Tables
2
,
3
, and
4
.
•
Our method also improves the AES metric over GRPO at every scale, with
+
0.579
+0.579
at 4B.
AES jointly scores accuracy and generation-token budget as a single efficiency value.
A length-by-correctness decomposition further analyzes the gain.
See Section
6
and Tables
5
and
6
.
Figure 1:
RL post-training paradigms for LLMs.
Panel (a) is strictly on-policy GRPO that discards each rollout.
Panel (b) is classical replay that stores whole groups under a capacity bound with unbounded staleness.
Panel (c) is our method, which anchors every update with a fresh batch and replays individual rollouts from an age-gated buffer under
|
A
i
|
|A_{i}|
priority.

## Method

Model
Method
MATH-500
AIME25
AIME26
HMMT-F25
HMMT-F26
avg
avg@8
pass@8
avg@16
pass@16
avg@16
pass@16
avg@16
pass@16
avg@16
pass@16
avg
pass
Qwen3-0.6B
GRPO
52.73
74.20
1.67
16.67
0.42
3.33
0.42
3.33
0.76
9.09
11.20
21.32
uniform
52.23
77.00
2.50
13.33
0.62
6.67
0.00
0.00
0.19
3.03
11.11
20.01
σ
g
\sigma_{g}
52.25
77.40
2.29
13.33
1.04
6.67
0.21
3.33
0.76
12.12
11.31
22.57
Ours
53.23
77.40
1.88
16.67
1.04
6.67
0.42
3.33
1.33
12.12
11.58
23.24
Qwen3-1.7B
GRPO
68.25
85.80
5.00
26.67
2.08
13.33
0.21
3.33
3.22
9.09
15.75
27.64
uniform
67.62
85.40
5.02
24.53
4.71
14.62
0.52
6.29
1.78
9.09
15.93
27.99
σ
g
\sigma_{g}
67.77
86.20
4.58
20.00
5.00
20.00
0.21
3.33
3.03
12.12
16.12
28.33
Ours
69.00
86.60
5.83
33.33
4.58
20.00
0.62
6.67
2.84
15.15
16.58
32.35
Qwen3-4B
GRPO
83.12
93.40
16.04
40.00
16.88
33.33
7.29
16.67
10.23
21.21
26.71
40.92
uniform
83.08
93.00
16.37
37.90
15.80
35.52
7.81
22.15
10.44
26.38
26.70
42.99
σ
g
\sigma_{g}
82.10
92.80
17.08
43.33
15.83
36.67
7.08
30.00
11.36
27.27
26.69
46.01
Ours
85.47
94.60
20.83
43.33
21.46
50.00
11.25
36.67
16.29
30.30
31.06
50.98
Table 1:
Cross-scale main results comparing GRPO, two naive replay baselines, and our fresh-anchored rollout-level
|
A
i
|
|A_{i}|
method.
The two naive baselines are uniform and
σ
g
\sigma_{g}
under pool composition.
All replay variants share
r
=
0.5
r=0.5
,
τ
max
=
10
\tau_{\max}=10
, and
α
=
0.5
\alpha=0.5
.
MATH-500 uses
k
=
8
k=8
, and AIME and HMMT use
k
=
16
k=16
.
avg is the unweighted five-bench mean, and
bold
marks the best per column within each scale.
Applying experience replay to GRPO raises two issues.
First, replayed rollouts are stale relative to the current policy.
Second, the group structure of GRPO aggregates per-rollout learning signals into a single query-level value.
We address the first issue with age eviction and fresh-anchored composition, which together bound policy lag.
Section
4.1
describes this design.
We address the second issue with rollout-level buffer entries and advantage-magnitude priority.
This selects the high-signal rollouts that query-level replay does not isolate, as described in Section
4.2
.
Figure
1
contrasts our method with standard on-policy GRPO and classical replay.
The full procedure is given in Algorithm
1
.
4.1
Age Eviction and Fresh-Anchored Composition
Age Eviction
To bound per-rollout staleness, each stored rollout carries a birth step
t
b
t_{b}
that records the training step at which it was generated.
Its age at the current step
t
t
is
t
−
t
b
t-t_{b}
.
We impose age eviction and remove any rollout whose age exceeds
τ
max
\tau_{\max}
, so no update reuses a rollout beyond a fixed age.
Bounding by age rather than buffer capacity keeps the limit invariant to model scale and data difficulty.
Zero-variance filtering removes a scale-dependent fraction of generated groups, so the effective batch
B
fresh
′
B_{\text{fresh}}^{\prime}
varies with model scale.
Appendix
B
reports the per-scale values.
Any fixed capacity therefore induces different steady-state ages per setting.
In contrast,
τ
max
\tau_{\max}
matches the per-step drift of LLM post-training
(
Fu et al., 2025
;
Zheng et al., 2025a
)
without per-configuration tuning.
A FIFO capacity can only approximate this because
B
fresh
′
B_{\text{fresh}}^{\prime}
shifts both across settings and during a single run as the solve-rate distribution of the policy changes.
2
2
2
A capacity cap of
30,000
30{,}000
is retained as a backstop.
At the default
τ
max
=
10
\tau_{\max}=10
, age eviction is the binding constraint at all scales.
The steady-state buffer size
τ
max
⋅
B
fresh
′
\tau_{\max}\cdot B_{\text{fresh}}^{\prime}
stays at most
1,250
1{,}250
even at 4B.
A brief warmup with replay disabled at the start of training allows the buffer to populate and the model to acquire basic instruction-following before replay activates.
The warmup length is given in Section
5.1
.
Fresh-Anchored Composition
Age eviction caps the staleness of each individual rollout, but it does not specify how fresh and replay rollouts combine into the gradient batch.
At each training step we have fresh on-policy rollouts sampled from the current policy
π
t
\pi_{t}
and the age-bounded buffer of past rollouts.
We adopt fresh-anchored composition, following recent GRPO replay schemes that pair fresh on-policy rollouts with separately drawn replay rollouts.
The contrasting mode merges fresh and stale rollouts into a single pool, which is the standard DQN and PER pattern.
We call this pool composition and include it as a naive baseline in Section
5.2
, then ablate it against fresh-anchored composition in Section
5.3.1
.
Our formulation parameterizes the mix by an explicit replay ratio
r
r
.
The fresh rollouts are retained in full.
A replay portion of size
r
⋅
B
fresh
′
r\cdot B_{\text{fresh}}^{\prime}
is drawn separately from the buffer and concatenated on top, where
B
fresh
′
B_{\text{fresh}}^{\prime}
is the post-filter fresh rollout count.
Each gradient step then retains a fresh on-policy anchor that bounds policy lag independently of the replay portion.
The pool-composition baseline uses the same total batch size
(
1
+
r
)
⋅
B
fresh
′
(1+r)\cdot B_{\text{fresh}}^{\prime}
but draws the entire batch from a unified pool of fresh and stale rollouts.
Any difference between the two modes in Section
5.3.1
is therefore attributable to composition mode rather than to replay budget.
4.2
Rollout-Level
|
A
i
|
|A_{i}|
Priority
|
A
i
|
|A_{i}|
Priority
Even with age eviction bounding policy lag (Section
4.1
), each replayed rollout is by construction at least slightly off-policy.
The priority signal must therefore focus the replay budget on rollouts whose gradient signal still justifies the off-policy cost.
We expect a useful priority to favor rollouts with (i) a large birth-step gradient coefficient and (ii) low representation in fresh batches.
The per-rollout advantage magnitude
|
A
i
|
|A_{i}|
satisfies both.
It is the per-rollout coefficient in the GRPO objective (Equation
2
), the same role TD-error plays in value-based PER.
High-
|
A
i
|
|A_{i}|
rollouts are also the within-group minority of skewed groups (Appendix
E
) that fresh batches see sparsely, because such groups arise from prompts the policy rarely solves cleanly.
In contrast,
σ
g
\sigma_{g}
would emphasize balanced groups that fresh batches already cover densely.
Recent GRPO work uses
|
A
|
|A|
similarly
(
Lin et al., 2025
;
Zhu et al., 2026a
;
Xu et al., 2025
)
.
Rollout-Level Buffer Entries
|
A
i
|
|A_{i}|
priority requires a buffer-entry decision.
Conventional GRPO replay schemes
(
Zhan et al., 2026
;
Ma et al., 2026
)
bind the
G
G
rollouts of a query into one buffer entry, so all
G
G
rollouts share a single priority.
This forces the priority signal to be query-level, such as uniform or a group-aggregate like
σ
g
\sigma_{g}
.
A query-level signal cannot resolve the within-group minority that holds the
|
A
i
|
|A_{i}|
signal.
Combined with pool composition (Section
4.1
), this configuration is the naive baseline in Table
1
.
We therefore deviate from this convention and store individual rollouts.
Each rollout carries its own birth-step
|
A
i
|
|A_{i}|
and is sampled directly by Equation
3
.
Section
5.3.2
confirms that the gain comes from
|
A
i
|
|A_{i}|
’s within-group variation, not from the buffer-entry shift.
