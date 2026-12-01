# Reason, Reward, Refine: Step-Level Errors Corrections with Structured Feedback for Physics Reasoning in Small Language Models

paper_id: arxiv:2607.05199v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Physics reasoning is inherently sequential: each solution step
depends on the correctness of all preceding steps, and an error
at any point invalidates every inference that
follows
Jaiswal et al. (2024)
;
Anand et al. (2024)
;
Ding et al. (2023)
. Language models have made substantial progress on reasoning
tasks
Wei et al. (2022)
;
Fu et al. (2023)
;
Zhang et al. (2022)
,
yet physics reasoning remains an open challenge for small language
models (SLMs)
Srivastava and others (2025)
;
Boye and Myrberg (2025)
. Larger models benefit from knowledge compression
across broad training distributions; smaller models do not, and
the reasoning failures that emerge are structurally distinct from
those observed at scale
Zhang et al. (2024)
;
Srivastava and others (2025)
.
Table 1:
Our Framework Achieves the Highest Average Accuracy
Across All Conditions.
Per-model average (%) across five benchmarks;
Cell shading indicates per-row rank across conditions. Discussed in §
5
.
Model
CoT
RAG
SFT
DPO
Ours
Qwen 2.5 1.5B
46.1
53.3
41.0
40.7
58.5
LLaMA 3.2 1B
32.5
41.1
37.5
37.5
53.9
LLaMA 3.2 3B
44.8
51.2
44.0
44.1
64.4
Phi 3.5 Mini 3.8B
50.5
54.3
51.0
52.1
61.5
Prior work has progressively improved physics reasoning in
language models, with each approach addressing a distinct
limitation
Ding et al. (2023)
;
Pang et al. (2024)
;
Anand et al. (2024)
. Chain-of-Thought prompting
Wei et al. (2022)
improves reasoning
transparency by externalizing intermediate steps, though
step-level error propagation across dependent steps remains
unaddressed. Retrieval-Augmented
Generation
Lewis et al. (2020)
provides access to relevant
domain knowledge at inference time, though correct retrieval does
not guarantee correct application of retrieved
content
Anand et al. (2024)
. Supervised fine-tuning on
expert reasoning trajectories
Ho et al. (2022)
;
Luo et al. (2023)
improves structural response quality, though models trained under
token prediction objectives have been shown to reproduce surface
reasoning patterns without internalizing the underlying
logic
Lobo et al. (2024)
;
McCloskey and Cohen (1989)
. Direct
Preference Optimization
Rafailov et al. (2023)
introduces
comparative signal between correct and incorrect solution pairs,
though preference is computed over complete responses and does not
identify which reasoning step produced the incorrect
outcome
Lai et al. (2024b)
;
Chen et al. (2024)
.
Table 2:
Comparison with Prior Work.
Prior work covers at most three of the five dimensions;
this work is the first to address all five jointly
Work
Physics
Domain
Step-Level
Localization
Structured
Feedback
No Preference
Data
Position
Reward
Step-DPO
Lai et al. (2024b)
✗
✓
✗
✗
✗
Full-Step-DPO
Xu et al. (2025)
✗
✓
✗
✓
✓
SVPO
Chen et al. (2024)
✗
✓
✗
✓
✓
Step-KTO
Lin et al. (2025)
✗
✓
✗
✓
✗
Self-Refine
Madaan et al. (2024)
✗
✓
✓
✓
✗
This Work
✓
✓
✓
✓
✓
Step-level preference optimization
Xu et al. (2025)
;
Lai et al. (2024b)
assigns rewards at individual reasoning steps, but depends on
externally annotated step-level data and a reliable verifier.
In scientific domains, both are prohibitively
costly, and small language models have
been shown to be unreliable self-verifiers
Li et al. (2024)
;
Zhang et al. (2024)
.
Our contributions are as follows:
•
Step-Level Reward Mechanism:
We propose
r
=
e
first
/
(
n
+
1
)
r=e_{\text{first}}/(n+1)
, penalizing
earlier reasoning failures more heavily and enabling
correction at the precise point of failure rather than
over the complete response, without requiring annotated
step-level preference data.
(§
3.2
)
•
Error-Type Reduction via Structured Feedback:
Error-type-conditioned feedback at training time reduces
Calculation errors from 56.9% to 23.5%, Problem
Miscomprehension from 22.3% to 12.0%, and Conceptual
Misapplication from 89.7% to 68.7% in the best
observed case per error type; Conceptual Misapplication
persists across all conditions.
(§
3.3
, Table
7
)
•
Empirical Gains Across Models and Benchmarks:
Our framework delivers accuracy gains of 17–20% over
CoT prompting and 10–16% over all evaluated baselines
across four open-source language models and five physics
benchmarks, with a peak gain of 27.1% on JEEBench for
LLaMA 3.2 3B.
(Table
3
,
Table
4
)

## Method

We propose a step-level reward training framework for physics
reasoning in small language models, illustrated in
Figure
1
. The framework operates in three
stages. Stage 1 (§
3.1
) initializes the policy
π
θ
\pi_{\theta}
through supervised fine-tuning on numbered
step-by-step chain-of-thought solutions. Stage 2
(§
3.2
) enters an iterative training loop: the
model generates an initial solution
y
1
y_{1}
, an external verifier
(GPT-4o) identifies the first reasoning error against ground
truth
y
∗
y^{*}
and computes a step-level reward
r
=
e
first
/
(
n
+
1
)
r=e_{\text{first}}/(n+1)
. Stage 3 (§
3.3
)
generates error-conditioned feedback
p
1
p_{1}
; the model produces
a revised solution
y
2
y_{2}
from which the policy is updated via
policy gradient with KL regularization
(§
3.4
). The model is never exposed to
correct solutions as generation targets — it receives only
structured feedback identifying the first error step and its
type.
3.1
Stage 1: Supervised Fine-Tuning Warm-up
The fine-tuning corpus comprises 2,494 physics problems sourced
from JEE preparation
materials
Pandey (2020)
;
Tipler (1999)
;
Pinsky (1989)
;
Halliday et al. (2014)
,
distinct from all evaluation benchmarks. Each problem is paired
with a numbered chain-of-thought solution across five domains:
Mechanics, Electromagnetism, Thermodynamics, Waves & Optics,
and Modern Physics.
Figure 2:
Targeted Feedback at the First Error Step Enables the Model to Reason Toward a Correct Solution.
Each column shows one Baseline responses on the same problem;
red annotations mark the first error step and type, green checkmarks in
<final_answer>
indicate correct quantities. Structured feedback on the identified error step progressively corrects reasoning across revision passes. Discussed in §
5.3
& §
6.1
The policy
π
θ
\pi_{\theta}
is initialized via LoRA
adapters
Hu et al. (2022)
on this corpus. This stage
internalizes the step-indexed format required for the verifier
to reliably identify individual reasoning steps; without it,
reward computation lacks the structural consistency it depends
on. Upon completion, the adapter weights are frozen as the
reference policy
π
ref
\pi_{\text{ref}}
, serving as the KL
regularization anchor throughout Stage 2, and
π
θ
\pi_{\theta}
is
reinitialized from these same weights as the starting point
for reward-guided training. Hyperparameter details are in
Appendix
A
.
3.2
Stage 2: Step-Level Reward Mechanism
Physics reasoning failures exhibit three recurring
patterns
Jaiswal et al. (2024)
:
Problem Miscomprehension (MC), misidentified
objective or misread quantities; Conceptual
Misapplication (CM), wrong governing law or principle
applied outside validity conditions; and Calculation
Error (CE), correct setup but arithmetic or algebraic
error in execution. Each error type is interdependent; classification follows
MC, CM, CE priority order to route feedback accordingly
(§
3.3
).
Verifier.
Let
x
x
denote a physics problem and
y
∗
y^{*}
its ground truth
solution. An external verifier receives a model-generated
solution
y
1
y_{1}
and identifies the first step at which reasoning
deviates from
y
∗
y^{*}
, returning a structured error tuple
(
e
1
,
c
1
,
expl
1
)
(e_{1},c_{1},\text{expl}_{1})
: the index of the first error step
e
1
e_{1}
, the error category
c
1
∈
{
MC
,
CM
,
CE
}
c_{1}\in\{\text{MC},\text{CM},\text{CE}\}
, and a natural language explanation
expl
1
\text{expl}_{1}
. The verifier is GPT-4o, queried via the
OpenAI API. The verifier operates exclusively at training
time; no external model is queried at inference.
Reward.
The step-level reward is defined as:
r
=
e
first
n
+
1
r=\frac{e_{\text{first}}}{n+1}
(1)
where
e
first
e_{\text{first}}
is the step index of the first
reasoning error and
n
n
is the total number of reasoning steps.
This assigns higher reward to solutions that sustain correct
reasoning further into the chain, penalizing earlier failures
more heavily regardless of error type. If the verifier returns
no error (
e
1
=
0
e_{1}=0
), reward is set to 1.0 and the sample is
skipped in the training loop.
3.3
Stage 3: Feedback Generation
The feedback generator
ℱ
\mathcal{F}
receives the error tuple
(
e
1
,
c
1
,
expl
1
)
(e_{1},c_{1},\text{expl}_{1})
and produces structured feedback
p
1
p_{1}
conditioned on error type
c
1
c_{1}
via one of three
channels, all implemented using GPT-4o; feedback is generated
only when
r
1
≤
τ
r_{1}\leq\tau
, skipping solutions that already
meet the reward threshold. For Problem Miscomprehension
errors, a structured prompt instructs the model to re-read
the problem statement and correct its understanding of the
given conditions before regenerating. For Conceptual
Misapplication errors, a retrieval query is issued against a
vector store built from a physics formula
corpus
National Testing Agency (2023)
using sentence-transformer
embeddings
Reimers and Gurevych (2019)
to supply
grounded governing principles and formulas rather than
relying on GPT-4o generation alone; the retrieved content
is combined with the error explanation into feedback
identifying the correct physical law. For Calculation errors,
Python code is generated to correctly perform the computation
at the identified error step; the execution output is
incorporated into feedback clarifying the correct calculation
and the original arithmetic error.
3.4
Policy Update
The policy
π
θ
\pi_{\theta}
generates a revised solution
y
2
∼
π
θ
(
⋅
∣
x
,
y
1
,
p
1
)
y_{2}\sim\pi_{\theta}(\cdot\mid x,y_{1},p_{1})
, conditioned
on the original problem
x
x
, the first attempt
y
1
y_{1}
, and
structured feedback
p
1
p_{1}
. The revised solution is evaluated
by the verifier to produce a second error tuple
(
e
2
,
c
2
,
expl
2
)
(e_{2},c_{2},\text{expl}_{2})
and reward
r
2
=
e
2
/
(
n
+
1
)
r_{2}=e_{2}/(n+1)
,
where
e
2
e_{2}
is the first error step index in
y
2
y_{2}
evaluated
against the ground truth solution
y
∗
y^{*}
; if the verifier
returns no error,
r
2
=
1.0
r_{2}=1.0
.
The policy is updated via a policy gradient objective with
KL regularization against the frozen reference policy
π
ref
\pi_{\text{ref}}
— the Stage 1 SFT checkpoint:
ℒ
(
θ
)
=
−
[
(
log
⁡
π
θ
​
(
y
2
∣
x
,
y
1
,
p
1
)
−
log
⁡
π
θ
​
(
y
1
∣
x
)
)
⋅
r
2
−
β
D
KL
(
π
θ
(
⋅
∣
x
)
∥
π
ref
(
⋅
∣
x
)
)
]
\begin{split}\mathcal{L}(\theta)=-\Bigl[&\bigl(\log\pi_{\theta}(y_{2}\mid x,y_{1},p_{1})-\log\pi_{\theta}(y_{1}\mid x)\bigr)\cdot r_{2}\\
&-\beta\,D_{\mathrm{KL}}\bigl(\pi_{\theta}(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\bigr)\Bigr]\end{split}
(2)
where
β
=
0.1
\beta=0.1
controls KL regularization
strength and
τ
=
0.9
\tau=0.9
determines early stopping;
full sensitivity analysis is in
Appendix
A
.
Gradients are computed with respect to
y
2
y_{2}
only; the
log-probability of
y
1
y_{1}
serves as a fixed baseline and is
detached from the computation graph. The objective
incentivizes improvement from
y
1
y_{1}
to
y
2
y_{2}
by weighting
the log-probability gain by the step-level reward
r
2
r_{2}
.
The KL term prevents the policy from deviating excessively
from the SFT initialization. The KL term is computed on
π
θ
(
⋅
∣
x
)
\pi_{\theta}(\cdot\mid x)
rather than on the full
conditioning context
(
x
,
y
1
,
p
1
)
(x,y_{1},p_{1})
, anchoring the policy
to the base reasoning distribution established during
warm-up independent of feedback quality. Full hyperparameter
and code details are provided in
Appendix
A
.
Algorithm 1
: Step-Level Reward Training for Physics Reasoning in Small LMs
1:
Training dataset
𝒟
\mathcal{D}
, policy
π
θ
\pi_{\theta}
(warm-started from Stage 1 SFT), reference policy
π
ref
\pi_{\text{ref}}
(Stage 1 checkpoint, frozen),
external verifier
𝒱
\mathcal{V}
(GPT-4o),
feedback generator
ℱ
\mathcal{F}
, threshold
τ
=
0.9
\tau=0.9
2:
for
each
training step
do
3:
Sample
(
x
,
y
∗
)
∼
𝒟
(x,y^{*})\sim\mathcal{D}
4:
Generate
y
1
∼
π
θ
(
⋅
∣
x
)
y_{1}\sim\pi_{\theta}(\cdot\mid x)
5:
(
e
1
,
c
1
,
expl
1
)
←
𝒱
⁡
(
y
1
,
y
∗
)
(e_{1},c_{1},\text{expl}_{1})\leftarrow\mathcal{V}(y_{1},y^{*})
⊳
\triangleright
Verify against ground truth
6:
r
1
←
e
1
/
(
n
+
1
)
r_{1}\leftarrow e_{1}\,/\,(n+1)
⊳
\triangleright
Step-level reward
7:
if
r
1
>
τ
r_{1}>\tau
then
8:
continue
⊳
\triangleright
Initial solution correct; skip
9:
end
if
10:
p
1
←
ℱ
⁡
(
x
,
y
1
,
e
1
,
c
1
,
expl
1
)
p_{1}\leftarrow\mathcal{F}(x,y_{1},e_{1},c_{1},\text{expl}_{1})
⊳
\triangleright
Structured feedback
11:
Generate
y
2
∼
π
θ
(
⋅
∣
x
,
y
1
,
p
1
)
y_{2}\sim\pi_{\theta}(\cdot\mid x,y_{1},p_{1})
⊳
\triangleright
Revised solution
12:
(
e
2
,
c
2
,
expl
2
)
←
𝒱
⁡
(
y
2
,
y
∗
)
(e_{2},c_{2},\text{expl}_{2})\leftarrow\mathcal{V}(y_{2},y^{*})
13:
r
2
←
e
2
/
(
n
+
1
)
r_{2}\leftarrow e_{2}\,/\,(n+1)
14:
Update
θ
\theta
via Eq.
2
⊳
\triangleright
Policy gradient + KL
15:
end
for
Table 3:
Our Framework Leads on Easy Benchmarks;
Knowledge Grounding via RAG Outperforms Fine-Tuning Approaches.
Final answer accuracy (%) confirms RAG improves over CoT across all models while SFT and DPO fail to consistently improve over CoT. Cell shading indicates per-row rank across conditions. Discussed in §
5.2
.
Model
SciEval-Static
MMLU-High
MMLU-College
CoT
RAG
FT
DPO
Ours
CoT
RAG
FT
DPO
Ours
CoT
RAG
FT
DPO
Ours
Qwen 2.5 1.5B
62.73
68.12
57.93
59.32
79.29
47.05
59.41
41.18
46.47
55.03
52.62
62.27
43.22
43.22
53.64
LLaMA 3.2 1B
44.51
57.37
55.49
56.93
68.09
30.58
38.02
42.35
39.41
55.29
33.63
45.82
38.14
36.44
57.89
LLaMA 3.2 3B
62.26
66.87
61.59
57.93
81.52
50.00
55.29
48.29
47.65
67.20
53.63
61.82
45.76
50.85
69.09
Phi 3.5 Mini 3.8B
62.43
61.01
59.17
56.87
65.19
55.17
60.53
55.97
56.12
65.83
65.63
67.27
62.77
64.34
73.12
Table 4:
Our Framework Consistently Outperforms on Hard
Benchmarks Where All Baselines Remain Below 42%.
Final answer accuracy (%) shows CoT falling below 40%, SFT
and DPO failing to surpass CoT, and RAG gains narrowing
relative to Table
3
. Cell shading
indicates per-row rank across conditions. Discussed
in §
5.2
.
Model
JEEBench
PhysicsQA
CoT
RAG
FT
DPO
Ours
CoT
RAG
FT
DPO
Ours
Qwen 2.5 1.5B
37.53
40.00
39.02
30.08
54.86
30.64
36.91
23.51
24.32
49.62
LLaMA 3.2 1B
32.52
35.50
28.46
35.77
49.17
21.35
28.64
23.24
18.92
39.02
LLaMA 3.2 3B
30.21
40.83
36.59
38.21
57.34
27.67
31.21
27.84
25.95
46.73
Phi 3.5 Mini 3.8B
35.90
41.25
38.04
41.65
50.23
33.35
41.59
39.19
41.49
53.22
