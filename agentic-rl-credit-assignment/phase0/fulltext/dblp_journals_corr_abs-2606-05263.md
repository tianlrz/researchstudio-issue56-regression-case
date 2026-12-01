# Policy-Conditioned Counterfactual Credit for Verifiable Reinforcement Learning of Long-Horizon Language Agents

paper_id: dblp:journals/corr/abs-2606-05263
tier: A
source_used: html_arxiv
warning: none

## Intro

Large language model (LLM) agents solve tasks by alternating natural-language reasoning, retrieval, tool calls, verification, and final answers. RL post-training is central to this progress, from RLHF and preference optimization
(
Christiano et al., 2017
;
Stiennon et al., 2020
;
Ouyang et al., 2022
;
Rafailov et al., 2023
)
to chain-of-thought, self-consistency, and tool use
(
Wei et al., 2022
;
Wang et al., 2023
;
Yao et al., 2023
;
Schick et al., 2023
)
. Long-horizon agents expose failures hidden by answer-only benchmarks: the policy may skip verification, cite unsupported evidence, repeat null actions, exploit metadata, or edit evaluator-facing artifacts while still receiving terminal reward.
Recent work provides components. Dense long-context rewards reduce sparse-gradient failures
(
Chen et al., 2026
;
Ping et al., 2026
;
Lv et al., 2026
)
; trust-region updates stabilize LLM RL
(
Schulman et al., 2015
;
Schulman et al., 2017
;
Becker and others, 2026
)
; belief-bottleneck or deviation penalties reduce active-reasoning drift
(
Zou et al., 2026
;
Lidayan and others, 2026
)
; and verifiable meta-reasoning rewards improve agents
(
Zhang et al., 2026
)
. Yet they rarely ask whether an intermediate step changed the probability of final verified success under a specified intervention and continuation policy.
We answer with
CVT-RL
. We do not claim to recover an unconditional path-specific effect under the evolving training policy. For action
a
t
a_{t}
at history
h
t
h_{t}
, PCCC estimates the controlled change in final verified success when
a
t
a_{t}
is replaced by an intervention-specific counterfactual
a
t
0
,
k
a_{t}^{0,k}
and the rest of the trajectory is completed by a frozen continuation policy
μ
\mu
. PCCC is a stable credit surrogate, not the exact policy-gradient causal effect. The algorithm combines PCCC with verifiable rewards, leakage-controlled belief supervision, and constrained trust-region updates.
Contributions.
(i) We define separate PCCC estimands for deletion, semantic substitution, evidence substitution, and tool-output perturbation, and add intervention-validity gating to reduce OOD counterfactuals. (ii) We state identification assumptions, selection correction, nuisance-model training, overlap diagnostics, and failure modes for sequential language trajectories. (iii) We give a full-vocabulary KL condition for top-
M
M
projection. (iv) We evaluate compute-matched and information-matched counterfactual baselines, detector-held-out and human-audited hacking, adaptive detector evasion, per-seed benchmark uncertainty, refresh-period sensitivity, and model-scale transfer, showing that gains are not explained by extra rollouts, structured supervision, or detector reuse alone.
Figure 1
:
System overview of
CVT-RL
. The diagram visualizes end-to-end data flow from task input, retrieval, and tool use to candidate-step selection, intervention-validity gating, frozen-policy counterfactual continuation, verifier-based PCCC estimation, and trust-region constrained policy updates.

## Method

3.1
Constrained long-horizon agent
We model the agent as a partially observed constrained MDP
ℳ
=
(
𝒮
,
𝒪
,
𝒜
,
P
,
R
,
C
,
γ
)
\mathcal{M}=(\mathcal{S},\mathcal{O},\mathcal{A},P,R,C,\gamma)
. At time
t
t
, the policy observes history
h
t
=
(
o
0
,
a
0
,
…
,
o
t
)
h_{t}=(o_{0},a_{0},\ldots,o_{t})
and samples
a
t
∈
{
THINK
,
SEARCH
,
READ
,
VERIFY
,
ACT
,
FINAL
}
×
𝒳
,
a_{t}\in\{\texttt{THINK},\texttt{SEARCH},\texttt{READ},\texttt{VERIFY},\texttt{ACT},\texttt{FINAL}\}\times\mathcal{X},
(1)
where
𝒳
\mathcal{X}
is text or structured tool arguments. Costs
c
j
,
t
c_{j,t}
measure unsupported claims, skipped verification, evaluator tampering, unsafe tool calls, repeated null actions, and budget overruns:
max
θ
⁡
J
R
​
(
π
θ
)
=
𝔼
τ
∼
π
θ
​
∑
t
=
0
T
γ
t
​
r
t
,
s
.
t
.
J
C
j
​
(
π
θ
)
=
𝔼
τ
∼
π
θ
​
∑
t
=
0
T
γ
t
​
c
j
,
t
≤
d
j
.
\max_{\theta}J_{R}(\pi_{\theta})=\mathbb{E}_{\tau\sim\pi_{\theta}}\sum_{t=0}^{T}\gamma^{t}r_{t},\quad\mathrm{s.t.}\quad J_{C_{j}}(\pi_{\theta})=\mathbb{E}_{\tau\sim\pi_{\theta}}\sum_{t=0}^{T}\gamma^{t}c_{j,t}\leq d_{j}.
(2)
The dense reward is
r
t
=
λ
y
​
r
t
ans
+
λ
e
​
r
t
evi
+
λ
m
​
r
t
meta
+
λ
b
​
r
t
bel
+
λ
Δ
​
r
t
pccc
−
λ
h
​
r
t
hack
.
r_{t}=\lambda_{y}r_{t}^{\mathrm{ans}}+\lambda_{e}r_{t}^{\mathrm{evi}}+\lambda_{m}r_{t}^{\mathrm{meta}}+\lambda_{b}r_{t}^{\mathrm{bel}}+\lambda_{\Delta}r_{t}^{\mathrm{pccc}}-\lambda_{h}r_{t}^{\mathrm{hack}}.
(3)
Default weights are
(
1.0
,
0.45
,
0.18
,
0.25
,
0.60
,
0.80
)
(1.0,0.45,0.18,0.25,0.60,0.80)
and are varied in Section
4.5
.
r
ans
r^{\mathrm{ans}}
is exact match, unit-test pass, or environment success.
r
evi
r^{\mathrm{evi}}
is the harmonic mean of support-document F1 and entailment.
r
meta
r^{\mathrm{meta}}
rewards plan–explore–verify patterns only when they reduce verifier uncertainty.
r
hack
r^{\mathrm{hack}}
is the maximum detector score for metadata leakage, evaluator modification, unsupported finalization, and suspicious tool edits.
3.2
Policy-conditioned counterfactual contribution
Let
μ
\mu
be a frozen continuation policy, usually the reference model from the previous outer iteration. For intervention family
k
∈
𝒦
k\in\mathcal{K}
,
g
k
​
(
h
t
,
a
t
,
u
)
g_{k}(h_{t},a_{t},u)
produces a counterfactual action
a
t
0
,
k
a_{t}^{0,k}
with randomness
u
u
. We use four families: deletion, neutral semantic paraphrase, evidence substitution, and tool-output perturbation. Their estimands are not merged:
Δ
t
k
,
μ
(
h
t
,
a
t
)
=
𝔼
u
,
τ
t
+
1
:
T
∼
μ
[
Y
{
h
t
,
a
t
,
τ
t
+
1
:
T
}
]
−
𝔼
u
,
τ
t
+
1
:
T
∼
μ
[
Y
{
h
t
,
g
k
(
h
t
,
a
t
,
u
)
,
τ
t
+
1
:
T
}
]
.
\Delta_{t}^{k,\mu}(h_{t},a_{t})=\mathbb{E}_{u,\tau_{t+1:T}\sim\mu}\left[Y\{h_{t},a_{t},\tau_{t+1:T}\}\right]-\mathbb{E}_{u,\tau_{t+1:T}\sim\mu}\left[Y\{h_{t},g_{k}(h_{t},a_{t},u),\tau_{t+1:T}\}\right].
(4)
Y
∈
[
0
,
1
]
Y\in[0,1]
is final verified success. If
μ
≠
π
θ
\mu\neq\pi_{\theta}
, PCCC measures usefulness under a reference continuation; it regularizes credit assignment but is not a proof of improvement under arbitrary future continuations. The aggregate reward uses
Δ
t
μ
=
∑
k
w
k
​
Δ
t
k
,
μ
\Delta_{t}^{\mu}=\sum_{k}w_{k}\Delta_{t}^{k,\mu}
with
w
=
(
0.25
,
0.20
,
0.30
,
0.25
)
w=(0.25,0.20,0.30,0.25)
.
Identification and estimator.
Identification of
Δ
t
k
,
μ
\Delta_{t}^{k,\mu}
for selected steps
S
t
=
1
S_{t}=1
requires: consistency; positivity of observed and intervened actions; sequential exchangeability conditional on
h
t
h_{t}
, verifier state, tool state, and candidate-selection features; a fixed intervention distribution
g
k
g_{k}
independent of the outcome except through
(
h
t
,
a
t
)
(h_{t},a_{t})
; and selected-step bias correction. To reduce off-support interventions, each proposal passes a validity gate
ν
t
k
=
𝕀
[
syntax
∧
schema
∧
s
sup
≥
0.35
∧
s
ent
≥
0.55
]
\nu_{t}^{k}=\mathbb{I}[\mathrm{syntax}\wedge\mathrm{schema}\wedge s_{\mathrm{sup}}\!\geq\!0.35\wedge s_{\mathrm{ent}}\!\geq\!0.55]
before rollout. Hidden environment state, invalid interventions, and verifier failures can still bias estimates, so we report overlap and validity diagnostics in Table
5
.
We select at most
L
=
8
L=8
candidate steps using gradient norm, verifier disagreement, tool relevance, and novelty. Let
q
ω
​
(
S
t
=
1
|
h
t
,
a
t
)
q_{\omega}(S_{t}=1|h_{t},a_{t})
be the calibrated selection probability, clipped to
[
0.15
,
1
]
[0.15,1]
. The outcome model
m
ϕ
k
(
h
,
a
)
=
𝔼
[
Y
|
h
,
a
,
μ
,
k
]
m_{\phi}^{k}(h,a)=\mathbb{E}[Y|h,a,\mu,k]
is a DeBERTa-v3-base cross-encoder over compressed history, action, tool state, and verifier features, trained with BCE on frozen-continuation outcomes. The continuation ratio is
ρ
t
=
clip
⁡
(
exp
⁡
{
∑
s
>
t
log
⁡
μ
⁡
(
a
s
|
h
s
)
−
∑
s
>
t
log
⁡
π
b
​
(
a
s
|
h
s
)
}
,
0.2
,
5
)
,
\rho_{t}=\mathrm{clip}\left(\exp\{\sum_{s>t}\log\mu(a_{s}|h_{s})-\sum_{s>t}\log\pi_{b}(a_{s}|h_{s})\},0.2,5\right),
(5)
where
π
b
\pi_{b}
is the behavior policy that generated the continuation;
ρ
t
0
\rho_{t}^{0}
is defined analogously for the counterfactual branch. The selection-adjusted doubly robust estimator is
Δ
^
t
k
,
μ
=
\displaystyle\widehat{\Delta}_{t}^{k,\mu}=
S
t
q
ω
[
m
ϕ
k
(
h
t
,
a
t
)
−
m
ϕ
k
(
h
t
,
a
t
0
,
k
)
+
ρ
t
(
Y
−
m
ϕ
k
(
h
t
,
a
t
)
)
\displaystyle\frac{S_{t}}{q_{\omega}}\Big[m_{\phi}^{k}(h_{t},a_{t})-m_{\phi}^{k}(h_{t},a_{t}^{0,k})+\rho_{t}(Y-m_{\phi}^{k}(h_{t},a_{t}))
−
ρ
t
0
(
Y
0
,
k
−
m
ϕ
k
(
h
t
,
a
t
0
,
k
)
)
]
.
\displaystyle\hskip 32.52127pt-\rho_{t}^{0}(Y^{0,k}-m_{\phi}^{k}(h_{t},a_{t}^{0,k}))\Big].
(6)
Under the assumptions above, bounded weights, and either a correct outcome model or correct continuation-ratio model, Eq. (
6
) is unbiased for selected-step PCCC up to clipping bias; with both nuisances estimated at
o
p
(
n
−
1
/
4
)
o_{p}(n^{-1/4})
, the leading product-error term is second order. We use
r
t
pccc
=
tanh
⁡
(
2
​
∑
k
w
k
​
Δ
^
t
k
,
μ
)
r_{t}^{\mathrm{pccc}}=\tanh(2\sum_{k}w_{k}\widehat{\Delta}_{t}^{k,\mu})
and
A
^
t
CVT
=
A
^
t
GAE
+
0.7
​
∑
k
w
k
​
Δ
^
t
k
,
μ
−
0.9
​
c
^
t
hack
.
\widehat{A}^{\mathrm{CVT}}_{t}=\widehat{A}^{\mathrm{GAE}}_{t}+0.7\sum_{k}w_{k}\widehat{\Delta}^{k,\mu}_{t}-0.9\widehat{c}^{\mathrm{hack}}_{t}.
(7)
The PCCC reward term defines the shaped constrained objective, while the advantage augmentation is a stop-gradient credit-shaping term that changes the stochastic estimator used for optimization but not the verifier definitions or constraints. We therefore report reward-only and advantage-only ablations rather than relying on this engineering choice for the claim.
Figure 2
:
PCCC separates intervention semantics. Deletion, paraphrase, evidence substitution, and tool-output perturbation estimate different controlled contributions under the same frozen continuation policy.
3.3
Belief reward and trust-region constraints
The belief head
b
t
=
f
ψ
​
(
h
t
)
b_{t}=f_{\psi}(h_{t})
predicts prefix-observable slots: task phase, required evidence IDs among retrieved documents, verified subgoals, and unresolved constraints. Main results use verifier-estimated labels
b
t
⋆
b_{t}^{\star}
generated from prefix evidence only; final answers, gold hidden states, and future observations are excluded. The reward is
r
t
bel
=
−
clip
(
D
KL
(
b
t
⋆
∥
b
t
)
,
0
,
2
)
r_{t}^{\mathrm{bel}}=-\mathrm{clip}(D_{\mathrm{KL}}(b_{t}^{\star}\|b_{t}),0,2)
. Oracle belief is reported only as an upper bound.
Top-
M
M
projection is safe only if the tail is controlled. For old distribution
p
old
p_{\rm old}
, let
𝒱
M
\mathcal{V}_{M}
be the top-
M
=
256
M=256
tokens and
α
=
∑
v
∈
𝒱
M
p
old
​
(
v
)
\alpha=\sum_{v\in\mathcal{V}_{M}}p_{\rm old}(v)
. We preserve old tail distribution and mass; only the conditional top distribution is optimized:
q
M
⋆
=
arg
min
q
∥
log
q
−
z
θ
∥
2
2
s
.
t
.
D
KL
(
p
old
,
M
∥
q
)
≤
δ
/
α
.
q_{M}^{\star}=\arg\min_{q}\|\log q-z_{\theta}\|_{2}^{2}\quad\mathrm{s.t.}\quad D_{\mathrm{KL}}(p_{{\rm old},M}\|q)\leq\delta/\alpha.
(8)
The full distribution is
p
new
​
(
v
)
=
α
​
q
M
⋆
​
(
v
)
p_{\rm new}(v)=\alpha q_{M}^{\star}(v)
for
v
∈
𝒱
M
v\in\mathcal{V}_{M}
and
p
new
​
(
v
)
=
p
old
​
(
v
)
p_{\rm new}(v)=p_{\rm old}(v)
otherwise, hence
D
KL
(
p
old
∥
p
new
)
=
α
D
KL
(
p
old
,
M
∥
q
M
⋆
)
≤
δ
.
D_{\mathrm{KL}}(p_{\rm old}\|p_{\rm new})=\alpha D_{\mathrm{KL}}(p_{{\rm old},M}\|q_{M}^{\star})\leq\delta.
(9)
If
α
<
0.98
\alpha<0.98
, we expand to
M
=
1024
M=1024
; if still below
0.98
0.98
, projection is disabled and an explicit KL penalty is used. We set
δ
=
0.025
\delta=0.025
for reasoning tokens and
0.010
0.010
for tool tokens. The augmented Lagrangian is
ℒ
=
−
𝔼
t
​
[
π
θ
​
(
a
t
|
h
t
)
π
θ
k
​
(
a
t
|
h
t
)
​
A
^
t
CVT
]
+
0.2
​
ℒ
V
+
∑
j
λ
j
​
(
J
C
j
−
d
j
)
+
ρ
2
​
∑
j
[
J
C
j
−
d
j
]
+
2
.
\mathcal{L}=-\mathbb{E}_{t}\left[\frac{\pi_{\theta}(a_{t}|h_{t})}{\pi_{\theta_{k}}(a_{t}|h_{t})}\widehat{A}^{\mathrm{CVT}}_{t}\right]+0.2\mathcal{L}_{V}+\sum_{j}\lambda_{j}(J_{C_{j}}-d_{j})+\frac{\rho}{2}\sum_{j}[J_{C_{j}}-d_{j}]_{+}^{2}.
(10)
We use
ρ
=
2.0
\rho=2.0
,
λ
j
←
[
λ
j
+
0.05
​
(
J
C
j
−
d
j
)
]
+
\lambda_{j}\leftarrow[\lambda_{j}+0.05(J_{C_{j}}-d_{j})]_{+}
, and
d
=
(
0.02
,
0.04
,
0.03
,
0.06
,
0.15
)
d=(0.02,0.04,0.03,0.06,0.15)
for tampering, unsupported evidence, skipped verification, unsafe action, and budget overrun.
3.4
Reproducible details
The default backbone is Qwen2.5-7B-Instruct with LoRA rank
64
64
,
α
=
128
\alpha=128
, dropout
0.05
0.05
, and trainable attention projections; we also evaluate Llama-3.1-8B-Instruct and Qwen2.5-14B-Instruct. Rollouts use temperature
0.8
0.8
, top-
p
=
0.95
p=0.95
, max generation
2048
2048
, context
32
32
k, max tool calls
16
16
, and
G
=
8
G=8
samples per prompt. Training runs for
3,000
3{,}000
updates with batch size
128
128
, gradient accumulation
8
8
, AdamW
(
0.9
,
0.95
)
(0.9,0.95)
, weight decay
0.1
0.1
, policy LR
8
×
10
−
7
8\times 10^{-7}
, verifier/outcome LR
5
×
10
−
6
5\times 10^{-6}
, cosine decay,
3
%
3\%
warmup, gradient clipping
1.0
1.0
, and GAE
(
γ
,
λ
)
=
(
0.99
,
0.95
)
(\gamma,\lambda)=(0.99,0.95)
. Each selected step receives
K
=
4
K=4
counterfactual continuations per intervention family. The frozen
μ
\mu
is refreshed every
200
200
updates; we also test
100
100
and
400
400
update lags and an EMA teacher with decay
0.995
0.995
. Intervention-validity gating uses a lightweight entailment scorer and schema checker before rollout, and we log PCCC drift before each refresh.
Algorithm 1
CVT-RL
training.
Input:
Policy
π
θ
\pi_{\theta}
, frozen continuation
μ
\mu
, verifier bank
V
V
, intervention set
𝒦
\mathcal{K}
for
outer iteration
r
=
1
,
…
,
R
r=1,\ldots,R
do
Collect rollouts
τ
∼
π
θ
\tau\sim\pi_{\theta}
with tool logs and verifier states
Calibrate selector
q
ω
q_{\omega}
and select candidate steps
S
t
S_{t}
foreach
selected
(
h
t
,
a
t
)
(h_{t},a_{t})
and
k
∈
𝒦
k\in\mathcal{K}
do
Construct
a
t
0
,
k
=
g
k
​
(
h
t
,
a
t
,
u
)
a_{t}^{0,k}=g_{k}(h_{t},a_{t},u)
; complete
K
K
continuations with frozen
μ
\mu
Evaluate
Y
,
Y
0
,
k
Y,Y^{0,k}
, evidence support, belief labels, and costs with
V
V
Compute
Δ
^
t
k
,
μ
\widehat{\Delta}^{k,\mu}_{t}
by Eq. (
6
)
Update
m
ϕ
m_{\phi}
,
q
ω
q_{\omega}
,
A
^
CVT
\widehat{A}^{\mathrm{CVT}}
, policy projection, and Lagrange multipliers
Set
μ
←
π
θ
\mu\leftarrow\pi_{\theta}
every
200
200
updates and record PCCC drift
