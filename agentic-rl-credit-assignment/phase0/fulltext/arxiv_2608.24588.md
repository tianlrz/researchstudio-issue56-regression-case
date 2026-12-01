# IAPO: Influence-Aware Policy Optimization for Credit Assignment in Multi-Turn Service Agents

paper_id: arxiv:2608.24588
tier: A
source_used: html_arxiv
warning: none

## Intro

Large Language Models (LLMs)
(
OpenAI et al., 2024
;
Team et al., 2023
;
Yang et al., 2025
;
DeepSeek-AI et al., 2025
)
have moved from single-turn responders to interactive agents that plan, call tools, and act over multi-turn interactions with users and environments
(
Yao et al., 2022b
;
Schick et al., 2023
;
Liu et al., 2024
)
. In particular, multi-turn service agents often solve tasks whose relevant information is not available at the initial prompt. Instead, users may reveal preferences or revise goals over successive turns, while tool calls expose operational states that determine which actions are valid or useful. For example, in an after-sales service task (Figure
1
), before issuing the refund, the agent may need to clarify whether the user wants the money returned to the original card or converted into store balance, and then retrieve the order record needed to execute that choice. Thus, the contribution of an early action may become identifiable only after a later user clarification or tool response reveals how its information is used. We refer to this setting as
evolving-state credit assignment
: task goals, constraints, and operational states are progressively instantiated through interaction rather than fully specified at the outset.
Figure 1:
Per-action advantage allocation for a successful (left, positive-advantage) and a failed (right, negative-advantage) refund rollout. Refunding to the original card or store balance is
correct
only if it matches the user’s clarified intent
, so an early clarifying turn decides whether later actions are right. GRPO applies the same advantage to every action, whereas IAPO routes credit according to realized support use and error propagation.
Group-based RL algorithms such as GRPO
(
Shao et al., 2024
)
and its variants
(
Yu et al., 2026
;
Zheng et al., 2025
)
apply the same group-relative advantage to every trainable token of a sampled rollout. However, this trajectory-level signal does not distinguish how different intermediate actions contribute to the final outcome (Figure
1
, GRPO columns). This limitation motivates finer-grained credit assignment for evolving-state interactions.
Existing approaches obtain finer-grained credit by supplementing the final outcome with additional evidence. One line compares recurring or matched states and resampled continuations across sampled trajectories
(
Feng et al., 2026
;
Ji et al., 2025
;
Samanta et al., 2026
)
. Another line constructs separate step-level signals through additional evaluation, using masked-context policy scoring, a teacher model, or a learned critic on training-time information
(
Kong et al., 2026
;
Xie et al., 2026
;
Zhou et al., 2025
;
Tan et al., 2026
)
.
However, obtaining this finer credit adds a requirement that the final outcome does not. 1) Cross-rollout methods need comparable structure across sampled trajectories. GiGPO
(
Feng et al., 2026
)
relies on environment states that recur across rollouts, and branch- or reset-based methods
(
Ji et al., 2025
;
Samanta et al., 2026
)
rely on a forkable or resettable environment with additional continuation samples. Free-form user and tool dialogue rarely provides either, because distinct user turns and tool returns leave few comparable state groups and a live user cannot be faithfully reset or branched. 2) Separately-scored methods add a scoring channel outside the reward, such as masked-context policy scoring
(
Kong et al., 2026
)
, a teacher model
(
Xie et al., 2026
)
, or a learned critic on privileged information
(
Zhou et al., 2025
)
. The resulting step signal is computed apart from task completion and can drift from it. No existing method redistributes outcome credit using only the dependency structure already realized within a single completed interaction.
In this work, we observe that a completed user–tool rollout already records more structure than its outcome reward exposes: a later action may consume information elicited or supplied by an earlier one, or reuse an earlier invalid output and fall back because of an observable error. Therefore, we propose
IAPO
, which represents each completed rollout as a typed influence-dependency graph over trainable agent actions and routes the original trajectory-level advantage according to observed support-use and failed-use dependencies, using user and tool observations as evidence without assigning them policy-gradient credit. Since this dependency structure is already realized in the transcript and tool log, it can redistribute the same trajectory-level advantage without changing the reward, rollout process, group normalization, or clipped-loss implementation. IAPO keeps the critic-free, group-based update intact while introducing finer, action-level credit. The change lies in which action tokens carry the feedback, not in the value of the final task outcome.
Contributions.
•
We identify realized downstream information use as a credit object for evolving-state service interactions.
•
We introduce IAPO, which extracts typed within-rollout dependencies and routes the trajectory-level advantage through support-use and failed-use structure.
•
We prove mass conservation, sign preservation, and uniform fallback, and show that IAPO leads on the three service-agent benchmarks across two Qwen3 scales and maintains competitive out-of-distribution retention on BFCL-v4 Multi-Turn.
Figure 2:
Overview of IAPO. (A) Multiple rollouts are sampled per task and scored by the outcome reward. (B) A frozen annotator extracts signed influence edges among trainable actions, using user and tool observations as evidence. (C) The resulting graph features are normalized into bounded per-action weights that replace GRPO’s uniform advantage with sign-conditioned routing.

## Method

We consider a multi-turn service episode in which user messages and tool returns progressively expose task state. Policy
π
θ
\pi_{\theta}
controls assistant replies and tool calls; user messages, tool returns, and rule feedback are observations used for provenance but receive no policy-gradient credit.
A trajectory alternates between observations and assistant actions:
τ
=
(
o
1
,
a
1
,
o
2
,
a
2
,
…
,
o
T
,
a
T
)
,
\tau=(o_{1},a_{1},o_{2},a_{2},\ldots,o_{T},a_{T}),
(1)
where
o
t
o_{t}
is an observation,
a
t
a_{t}
is an assistant action,
L
i
L_{i}
is the token length of action
i
i
, and
L
=
∑
i
L
i
L=\sum_{i}L_{i}
. The environment returns terminal reward
R
τ
R_{\tau}
. GRPO samples
𝒢
=
{
τ
k
}
k
=
1
K
\mathcal{G}=\{\tau_{k}\}_{k=1}^{K}
for the same task and computes
A
^
τ
=
R
τ
−
μ
𝒢
σ
𝒢
+
ε
,
\hat{A}_{\tau}\;=\;\frac{R_{\tau}-\mu_{\mathcal{G}}}{\sigma_{\mathcal{G}}+\varepsilon},
(2)
then broadcasts
A
^
τ
\hat{A}_{\tau}
to every action token.
Evolving-state credit assignment.
IAPO redistributes this scalar using only dependency evidence in the completed rollout:
A
i
,
ℓ
=
A
^
τ
​
w
i
A_{i,\ell}=\hat{A}_{\tau}w_{i}
, with
w
i
>
0
w_{i}>0
,
∑
i
L
i
​
w
i
=
L
\sum_{i}L_{i}w_{i}=L
, and
w
i
=
1
w_{i}=1
for an uninformative graph. The annotator extracts dependency labels but neither scores success nor creates an additional reward.
