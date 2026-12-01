# VICT: Verifier-Instrumented Credit Tracing for Long-Horizon LLM Agent Reinforcement Learning

paper_id: arxiv:2608.28128
tier: A
source_used: html_arxiv
warning: none

## Intro

Large language models (LLMs) are increasingly trained as agents that interact with external environments over multiple turns, where success depends on making a sequence of decisions rather than producing a single response
(
Yao et al., 2023
;
Schick et al., 2023
;
Shridhar et al., 2021
;
Yao et al., 2022
)
. Reinforcement learning (RL) is a natural fit for such agents because many tasks expose verifiable outcome rewards, and group-based methods such as RLOO and GRPO make this setting practical by estimating advantages from rollout groups without a learned critic
(
Ahmadian et al., 2024
;
Shao et al., 2024
)
. Yet in long-horizon interaction, a sparse terminal reward is usually assigned to every action in the trajectory, even though only a few decisions may determine success or failure.
The central challenge is therefore not only that rewards are sparse, but that terminal outcomes erase the reason why a trajectory succeeded or failed
(
Zhang et al., 2026a
;
Zhang et al., 2026b
)
. To recover finer credit, recent methods construct comparison units from repeated states, trajectory graphs, semantic proximity, hindsight or process-level feedback, and dynamic branches
(
Feng et al., 2025
;
Li et al., 2026
;
Fang et al., 2026
;
Tan et al., 2026
;
Lightman et al., 2024
;
Xi et al., 2025
;
Ji et al., 2026
;
Dong et al., 2025
;
Wu et al., 2026
)
. These methods improve over uniform trajectory-level credit, but they typically recover credit from rollout-side proxy signals rather than from the verifier that defined the terminal outcome. State or trajectory similarity can miss verifier-relevant history or merge states with different task-critical facts; hindsight or process feedback can depend on auxiliary judgments; and branching buys information with extra sampling cost. In all cases, the actual rule that judged the task remains mostly outside the credit assignment mechanism.
Figure 1:
Overview of verifier-instrumented credit tracing. A long-horizon flight-booking trajectory is checked by verifier atoms such as booking completion, budget satisfaction, and route correctness;
VICT
traces evidence from concrete actions to these atoms and assigns sparse verifier-backed credit only to supported steps.
This limitation suggests a different source of credit: instead of reconstructing action importance from the scalar outcome, we can inspect how the outcome was produced. In many verifiable agent tasks, the terminal reward is computed by a programmatic verifier that checks concrete facts, such as required state changes, forbidden operations, observed evidence, and final commitments. Prior work on reward shaping, reward machines, and reward decomposition shows that reward structure can provide useful learning signal
(
Ng et al., 1999
;
Icarte et al., 2018
;
Juozapaitis et al., 2019
)
; here, the structure already exists inside the terminal verifier. Standard RL interfaces discard these checks and expose only the final number. This motivates our central question: can the terminal verifier be used not merely as an outcome oracle, but as a training-time credit tracer?
We propose
VICT
, Verifier-Instrumented Credit Tracing, which turns instrumentable terminal verifiers into sparse, auditable action-level credit.
VICT
instruments a programmatic verifier into executable or evidence-backed atoms, links these atoms to observable trajectory evidence, and redistributes group-relative advantage only through verified action-to-atom proof edges. In this paper, verifier-backed credit means an eligibility guarantee rather than a causal proof: a correction is emitted only when the verifier interface conforms, a dependency-valid core identifies the relevant atom, and a fixed witness relation links that atom to an action. The method keeps the original terminal reward as the outcome anchor, changes only the training-time advantage tensor, and abstains when no reliable verifier proof exists. It does not assume automatic decompilation of arbitrary black-box judges; the verifier interface is an explicit engineering object whose conformance and cost must be audited.
This framing shifts the problem from inventing intermediate rewards to exposing the structure of existing verifiers. We evaluate
VICT
on long-horizon verifiable agent benchmarks against outcome-only and fine-grained RL baselines. On ALFWorld and WebShop,
VICT
improves substantially over GRPO and remains competitive with recent fine-grained methods, while
τ
\tau
-bench provides suggestive service-agent validation under a different backbone and protocol. We also audit the verifier interface through reconstruction, mutation conformance, eligibility, coverage, sparsity, abstention, core-size, and cost diagnostics
(
Sun et al., 2026
)
. Our contributions are:
•
We formulate verifier instrumentation as a training-time credit interface for programmatically verifiable LLM agent RL.
•
We introduce dependency-core attribution and proof-edge-constrained advantage correction with an explicit eligibility invariant.
•
We provide experiments, ablations, and interface diagnostics showing when verifier-backed credit improves over outcome-only training and recent credit-assignment baselines.

## Method

3.1
Problem Setup and Design Goal
We consider long-horizon interactive RL where a language-agent policy
π
θ
\pi_{\theta}
solves a task instance
x
x
through observations and actions. A rollout is
τ
i
=
(
h
i
,
0
,
a
i
,
0
,
h
i
,
1
,
a
i
,
1
,
…
,
h
i
,
T
i
)
\tau_{i}=(h_{i,0},a_{i,0},h_{i,1},a_{i,1},\ldots,h_{i,T_{i}})
(1)
where
h
i
,
t
h_{i,t}
is the history before action
a
i
,
t
a_{i,t}
, and the environment returns a terminal verifier score
R
i
=
V
x
​
(
τ
i
)
R_{i}=V_{x}(\tau_{i})
. Standard group-based optimization yields a task-level base advantage
A
i
base
A_{i}^{\mathrm{base}}
and usually broadcasts it to all actions, so it cannot distinguish state-changing, evidence-revealing, violating, or merely co-occurring actions.
VICT
keeps the outcome signal but changes the verifier-optimizer interface. It treats
V
x
V_{x}
as an instrumentable audit interface: verifier atoms expose checked facts, dependencies expose valid combinations, and trajectory witnesses decide which actions may receive additional credit. Rollout collection and inference-time policy behavior are unchanged.
The central object is a verifier-derived credit trace:
Γ
i
=
(
𝐳
i
,
G
i
,
C
i
⋆
,
𝒫
i
)
,
𝐳
i
=
(
z
i
,
j
,
t
)
j
,
t
\Gamma_{i}=(\mathbf{z}_{i},G_{i},C_{i}^{\star},\mathcal{P}_{i}),\quad\mathbf{z}_{i}=(z_{i,j,t})_{j,t}
(2)
Here
𝐳
i
\mathbf{z}_{i}
is the temporal atom trace,
G
i
G_{i}
is an action-to-atom proof graph,
C
i
⋆
C_{i}^{\star}
is a dependency-closed verifier core, and
𝒫
i
\mathcal{P}_{i}
stores proof records. The trace supports verifier faithfulness, proof-edge eligibility, and clipped advantage correction anchored by the original outcome.
Figure 2:
VICT
pipeline. The verifier is first exposed as atoms, dependencies, evidence extractors, and commit predicates; trajectories are then converted into proof graphs that link actions to verifier atoms. Dependency cores estimate which atoms matter to success or failure, and the final step redistributes normalized credit only to proof-supported actions.
3.2
Verifier-Instrumented Interface
For each task instance,
VICT
represents the verifier with executable atoms, an atom-to-score aggregator, dependency rules, state or evidence bindings, evidence extractors, and commit predicates. Each atom has a typed status
z
i
,
j
,
t
∈
{
sat
,
unsat
,
unk
,
viol
}
z_{i,j,t}\in\{\mathrm{sat},\mathrm{unsat},\mathrm{unk},\mathrm{viol}\}
. The aggregator
F
x
F_{x}
maps terminal atom assignments to the verifier score,
D
x
D_{x}
encodes dependency validity,
M
x
M_{x}
links atoms to state or evidence variables,
Φ
x
\Phi_{x}
extracts observable evidence for write and reveal witnesses, and
C
x
C_{x}
identifies commit actions. We require the dependency closure
cl
D
x
\mathrm{cl}_{D_{x}}
to be deterministic; otherwise the affected atoms are not used for credit.
The interface is accepted only if it passes verifier conformance. Let
𝐳
¯
​
(
τ
)
\bar{\mathbf{z}}(\tau)
be the terminal atom assignment and
𝒮
x
=
𝒯
x
∪
𝔐
x
​
(
𝒯
x
)
\mathcal{S}_{x}=\mathcal{T}_{x}\cup\mathfrak{M}_{x}(\mathcal{T}_{x})
include validation rollouts and verifier-relevant mutations. Define
ϵ
x
conf
=
max
τ
~
∈
𝒮
x
⁡
|
F
x
​
(
𝐳
¯
​
(
τ
~
)
)
−
V
x
​
(
τ
~
)
|
\epsilon_{x}^{\mathrm{conf}}=\max_{\tilde{\tau}\in\mathcal{S}_{x}}\left|F_{x}(\bar{\mathbf{z}}(\tilde{\tau}))-V_{x}(\tilde{\tau})\right|
(3)
The interface is accepted when
ϵ
x
conf
≤
η
x
\epsilon_{x}^{\mathrm{conf}}\leq\eta_{x}
. For exact verifiers
η
x
=
0
\eta_{x}=0
; for graded verifiers the tolerance is fixed before training. When conformance fails for a task or atom,
VICT
abstains from using that atom. The adapter may reveal atoms from final-state differences, verifier branches, rule predicates, or evidence extractors, but it cannot introduce policy-visible subgoals or new preferences.
Concrete domain instantiations and a WebShop proof trace are provided in Appendices
C
and
F
.
3.3
Credit Trace and Core Attribution
Given a trajectory and a conforming interface,
VICT
evaluates
{
z
i
,
j
,
t
}
j
,
t
\{z_{i,j,t}\}_{j,t}
and constructs
G
i
=
(
A
i
,
Z
i
,
E
i
)
G_{i}=(A_{i},Z_{i},E_{i})
. Edges are created only when a witness predicate certifies that an action wrote, revealed, committed, or violated an atom. Let
Δ
i
,
t
​
(
v
)
\Delta_{i,t}(v)
denote a change in extracted evidence,
Φ
x
​
(
h
i
,
t
+
1
)
​
[
v
]
≠
Φ
x
​
(
h
i
,
t
)
​
[
v
]
\Phi_{x}(h_{i,t+1})[v]\neq\Phi_{x}(h_{i,t})[v]
. Two primitive witnesses are
W
write
\displaystyle W_{\mathrm{write}}
=
𝟏
​
{
∃
v
∈
M
x
​
(
z
j
)
:
Δ
i
,
t
​
(
v
)
=
1
}
\displaystyle=\mathbf{1}\{\exists v\in M_{x}(z_{j}):\Delta_{i,t}(v)=1\}
(4)
W
commit
\displaystyle W_{\mathrm{commit}}
=
𝟏
​
{
a
i
,
t
∈
C
x
,
j
∈
scope
x
​
(
a
i
,
t
)
}
\displaystyle=\mathbf{1}\{a_{i,t}\in C_{x},\ j\in\mathrm{scope}_{x}(a_{i,t})\}
The commit scope includes the verifier atoms finalized by the action. Other witnesses use the same pattern: they must be computed from logged history, extracted evidence, and verifier metadata, rather than from a learned relevance model. The proof graph contains each action-atom-relation triple whose witness predicate is true, and
𝒫
i
,
t
,
j
\mathcal{P}_{i,t,j}
stores the matched relations together with core and conformance tags.
Terminal-only atoms with no reliable writer or commit action create no edge; unsupported attribution is treated as missing information.
The proof graph determines where credit may go, but not how much an atom matters to the terminal verifier. Let
𝐳
¯
i
=
(
z
i
,
1
,
T
i
,
…
,
z
i
,
m
,
T
i
)
\bar{\mathbf{z}}_{i}=(z_{i,1,T_{i}},\ldots,z_{i,m,T_{i}})
and let
ϵ
q
\epsilon_{q}
be the pre-specified tie margin in base-advantage units. Rather than introducing a separate success/failure heuristic,
VICT
uses the sign of the same group-normalized base advantage used by the underlying optimizer:
q
i
=
{
+
1
,
A
i
base
>
ϵ
q
,
−
1
,
A
i
base
<
−
ϵ
q
,
0
,
|
A
i
base
|
≤
ϵ
q
.
q_{i}=\begin{cases}+1,&A_{i}^{\mathrm{base}}>\epsilon_{q},\\
-1,&A_{i}^{\mathrm{base}}<-\epsilon_{q},\\
0,&|A_{i}^{\mathrm{base}}|\leq\epsilon_{q}.\end{cases}
(5)
When
q
i
=
0
q_{i}=0
, the verifier correction abstains. Positive-sign rollouts search for success cores whose removal would lower the verifier score, while negative-sign rollouts search for correction cores whose repair would raise it. This uses the optimizer’s own preference signal rather than a separate median heuristic. The functional form of
ρ
i
\rho_{i}
is fixed before training, while its value is computed from the current rollout group’s base preference magnitude (Appendix
D
). Counterfactuals are verifier-assignment edits, not new environment rollouts, and ambiguous dependency projections trigger abstention. For readability, write
Δ
x
​
(
C
)
=
Δ
x
​
(
C
,
𝐳
¯
i
,
q
i
)
\Delta_{x}(C)=\Delta_{x}(C;\bar{\mathbf{z}}_{i},q_{i})
. The verifier displacement is
Δ
x
​
(
C
)
=
q
i
​
[
F
x
​
(
𝐳
¯
i
)
−
F
x
​
(
cf
D
x
q
i
​
(
𝐳
¯
i
,
C
)
)
]
\Delta_{x}(C)=q_{i}\!\left[F_{x}(\bar{\mathbf{z}}_{i})-F_{x}\!\left(\mathrm{cf}^{q_{i}}_{D_{x}}(\bar{\mathbf{z}}_{i},C)\right)\right]
(6)
The core
C
i
⋆
C_{i}^{\star}
is a compact dependency-closed set returned by budgeted greedy search such that
Δ
x
​
(
C
i
⋆
)
≥
ρ
i
\Delta_{x}(C_{i}^{\star})\geq\rho_{i}
under budget
B
B
; details and local-minimality scope are in Appendix
D
. If no valid core reaches
ρ
i
\rho_{i}
, the budget is exhausted, or the displacement lies inside the conformance uncertainty band,
VICT
abstains. Core atoms receive leave-one-out marginals, while atoms outside the core receive zero marginal.
3.4
Proof-Edge-Constrained Advantage Optimization
Core marginals are normalized within the same-task rollout group
𝒢
x
\mathcal{G}_{x}
used by the base group optimizer; historical rollouts are not mixed into the statistics. We use a robust group scale defined in Appendix
D
. If the scale is zero or the group has too few supported rollouts, the normalized value is set to zero. The normalized signal is used only if the atom has both core membership and proof support. If conformance, core search, or proof support fails, the corresponding eligibility mask is zero, so
VICT
falls back to
A
i
base
A_{i}^{\mathrm{base}}
. Let
Z
i
,
j
Z_{i,j}
denote the total witness weight for atom
j
j
plus smoothing. The eligible core signal is redistributed through the proof graph:
A
i
,
t
VICT
=
∑
j
∈
C
i
⋆
δ
^
i
,
j
​
ω
i
,
t
,
j
/
Z
i
,
j
A^{\mathrm{VICT}}_{i,t}=\sum_{j\in C_{i}^{\star}}\hat{\delta}_{i,j}\omega_{i,t,j}/Z_{i,j}
(7)
Here
ω
i
,
t
,
j
=
∑
r
:
(
t
,
j
,
r
)
∈
E
i
β
r
\omega_{i,t,j}=\sum_{r:(t,j,r)\in E_{i}}\beta_{r}
, where
β
r
\beta_{r}
is a fixed nonnegative relation weight set before training; the default uses
β
r
=
1
\beta_{r}=1
for direct verifier witnesses and splits evidence-path credit uniformly over the support path. Thus
ω
i
,
t
,
j
=
0
\omega_{i,t,j}=0
when no witness edge links
(
t
,
j
)
(t,j)
, and the denominator bounds each atom’s total contribution.
The correction is eligible by construction in the following verifier-backed sense:
A
i
,
t
VICT
≠
0
⇒
∃
j
,
r
:
Gate
i
,
t
,
j
,
r
=
1
.
A^{\mathrm{VICT}}_{i,t}\neq 0\Rightarrow\exists j,r:\ \mathrm{Gate}_{i,t,j,r}=1.
(8)
Proposition 1 (Eligibility soundness).
For any task instance
x
x
, rollout
τ
i
\tau_{i}
, and action
a
i
,
t
a_{i,t}
, if
A
i
,
t
VICT
≠
0
A^{\mathrm{VICT}}_{i,t}\neq 0
, then there exists at least one atom
j
j
and witness relation
r
r
such that: (i) the verifier interface reconstructs the terminal verifier within tolerance; (ii)
j
j
belongs to a dependency-valid core
C
i
⋆
C_{i}^{\star}
; (iii)
(
t
,
j
,
r
)
(t,j,r)
is an observed proof edge; (iv) the atom marginal is non-zero; and (v) the proof record satisfies the dependency constraints in
D
x
D_{x}
.
This proposition does not claim causal necessity or optimality of the action; it guarantees only verifier-backed eligibility. Appendix
D
gives the proof sketch.
The final action advantage keeps the outcome signal as the anchor and adds only a clipped verifier-derived correction:
A
i
,
t
final
=
A
i
base
+
λ
​
clip
​
(
A
i
,
t
VICT
,
−
c
,
c
)
A_{i,t}^{\mathrm{final}}=A_{i}^{\mathrm{base}}+\lambda\,\mathrm{clip}(A^{\mathrm{VICT}}_{i,t},-c,c)
(9)
The same interface composes with a rollout-side method
M
M
when it exposes an action-aligned advantage
A
i
,
t
M
A^{M}_{i,t}
and a separate rollout-level outcome component
A
i
out
A_{i}^{\mathrm{out}}
. We set
q
i
=
sign
ϵ
⁡
(
A
i
out
)
q_{i}=\operatorname{sign}_{\epsilon}(A_{i}^{\mathrm{out}})
and use
A
i
,
t
M
+
VICT
=
A
i
,
t
M
+
λ
M
​
clip
​
(
A
i
,
t
VICT
,
−
c
M
,
c
M
)
,
A_{i,t}^{M+\mathrm{VICT}}=A^{M}_{i,t}+\lambda_{M}\,\mathrm{clip}(A^{\mathrm{VICT}}_{i,t},-c_{M},c_{M}),
(10)
where
λ
M
\lambda_{M}
and
c
M
c_{M}
are calibrated from
A
M
A^{M}
before adding
VICT
. This calibrates numerical scale without assuming that the two credit signals are statistically independent.
This advantage is plugged into the standard clipped policy-gradient objective with KL regularization.
VICT
changes only the advantage tensor: it trains no critic, requires no process labels, adds no branch rollouts, and exposes no verifier atoms at inference time.
Every non-zero correction is logged with its action, atom, witness, evidence source, core marginal, witness weight, and assigned correction. The reward-shaping scope is discussed in Appendix
D
.
