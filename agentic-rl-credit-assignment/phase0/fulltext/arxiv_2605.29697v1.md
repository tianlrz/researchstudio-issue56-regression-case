# Beyond Trajectory Rewards: Step-level Credit Assignment for Agentic Search via Graph Modeling

paper_id: arxiv:2605.29697v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Figure 1:
(a) Comparison between our proposed SAPO and other RL methods, where steps indicated with different colors have different advantage values.
GRPO neglects the differences in the contribution of each step, whereas Tree Sampling-based step-level policy optimization incurs substantial computational overhead in estimating step contributions.
(b) Our method is based on the prior that the more a retrieved entity advances the search agent toward the answer node in the latent task graph, the greater its contribution to obtaining a correct solution.
In recent years, LLM-based agents have made tremendous progress
Yao et al. (2022)
;
Wei et al. (2022)
;
Shinn et al. (2023)
.
Based on this, Agentic Search has garnered significant attention from both academia and industry, with LLM-based agents being applied to tackling complex Information Seeking (IS) tasks.
Unlike traditional retrieval methods, search agents iteratively interact with external knowledge bases and update their thoughts based on retrieved results
Moonshot AI (2025)
;
OpenAI (2025b)
. This enables them to solve knowledge-intensive problems beyond single-turn inference.
Recent studies further leverage RL
Li et al. (2025c)
;
Jin et al. (2025)
;
Zheng et al. (2025c)
to improve agents’ search capabilities.
Currently, mainstream RL methods typically employ trajectory-level rewards, with Group Relative Policy Optimization (GRPO) and its variants occupying a dominant position
Shao et al. (2024)
;
Yu et al. (2025)
;
Zheng et al. (2025a)
. These methods determine rewards based on the correctness of the final answer and uniformly assign the signal across all steps in the trajectory.
In Agentic Search
Li et al. (2025c)
;
Song et al. (2025)
;
Team et al. (2025c)
, although trajectory-level rewards have achieved significant success, they overlook the fact that different steps in a multi-turn search process contribute differently to the final success.
As a result, they fail to accurately measure the quality of individual steps, making it difficult to optimize critical retrieval and citation behaviors in a targeted manner.
Therefore, this paper aims to introduce step-level rewards into the policy optimization framework.
Existing step-level policy optimization methods typically rely on sampling-based approaches to assign rewards to each step
Dong et al. (2025b)
;
Dong et al. (2025a)
;
Ji et al. (2025)
;
Yang et al. (2025b)
;
Hou et al. (2025)
. They usually employ tree sampling to explore multiple continuations and back-propagate final rewards from leaf nodes to intermediate steps.
However, for complex IS tasks, agent trajectories often extend to dozens of steps, and a large branching factor is required to avoid missing critical decision points.
This leads to excessive computational overhead and severely limits training efficiency.
This naturally raises a key question: can we obtain effective step-level credit assignment without relying on expensive tree sampling?
To answer this question, we propose an intuitive answer-grounded prior:
world knowledge can be viewed as a large latent world graph, and each IS task corresponds to a latent task graph that connects query-conditioned entities to the answer node.
Agentic Search can then be viewed as gradually exploring this latent task graph, where an effective step should make graph progress toward the answer node.
As shown in Figure
1
(b), for the question “In which city was the director of the movie Inception born?”, retrieving “Christopher Nolan” bridges the query entity “Inception” and the answer “London”, and thus deserves a high reward. In contrast, retrieving “Science Fiction”, though semantically related to the movie, is logically distant from the answer and contributes little.
Based on this prior, we construct a training-time Entity-Relation (ER) graph for each Question-Answering (QA) pair as a proxy for the latent task graph, where nodes represent entities and edges represent semantic relationships.
We estimate the contribution of a graph-linked entity using its shortest-path distance to the answer node, and define one component of the step-level reward as the sum of the graph-distance contribution scores of newly-retrieved entities.
Furthermore, our analysis in Figure
4
reveals that some retrieved entities, despite being answer-relevant, may not be explicitly cited in later thoughts and thus fail to contribute to the final answer.
To address this issue, we further incorporate the graph-distance contribution scores of newly-cited entities in the current thought.
Similar to newly-retrieved entities, newly-cited entities closer to the answer node are more likely to move the search path toward the answer and therefore should receive higher reward scores.
Consequently, we propose the
Graph-Distance Contribution Reward (GDCR)
, which encourages agents to retrieve and cite entities closer to the answer node for more effective search.
Building on GDCR, we propose
Step Advantage Policy Optimization (SAPO)
. SAPO first normalizes and bounds GDCR signals within each trajectory, and then combines trajectory-level rewards with GDCR-based step-level rewards to formulate the advantage.
The trajectory-level reward preserves the final-answer objective, while the step-level reward reinforces critical behaviors and suppresses redundant ones.
As shown in Figure
1
(a), SAPO alleviates reward sparsity in long-horizon IS tasks and avoids the prohibitive overhead of sampling-based step-level reward estimation.
Experiments on four challenging benchmarks, together with targeted analyses, validate the effectiveness and efficiency of SAPO.
Notably, SAPO outperforms ARPO, a representative tree-sampling step-level reward method, in both training efficiency and performance.
The main contributions of this paper can be summarized as follows:
•
We propose the answer-grounded graph-progress prior for Agentic Search, which views each IS task as exploration over a latent task graph within a latent world graph, and we use a training-time Entity-Relation (ER) graph as a proxy for the latent task graph to derive step-level credit from graph-distance progress toward the answer node.
•
We propose
Graph-Distance Contribution Reward (GDCR)
, which assigns step-level credit to both newly-retrieved entities and newly-cited entities, encouraging the agent to retrieve and cite entities that make stronger graph progress toward the answer node.
•
We propose
Step Advantage Policy Optimization (SAPO)
, which combines trajectory-level rewards with GDCR-based step-level rewards and achieves strong performance on multiple datasets.

## Method

Figure 2:
Illustration of GDCR computation at step
t
t
. In the thought stage, GDCR first identifies newly-cited entities
Δ
​
C
t
\Delta C_{t}
, namely entities that have appeared in previous observations but are explicitly cited for the first time in the current thought. Panels (a) and (b) show two such newly-cited entities: the entity in (a) has a smaller shortest-path distance to the answer node and therefore receives a larger graph-distance contribution score
c
q
​
(
v
)
c_{q}(v)
than the entity in (b). In the observation stage, GDCR identifies newly-retrieved entities
Δ
​
O
t
\Delta O_{t}
from the current search results. Panels (c) and (d) show two newly-retrieved entities, where the entity in (c) is closer to the answer node and receives a larger contribution score than the entity in (d).
We first define the training-time Entity-Relation (ER) graph, then introduce Graph-Distance Contribution Reward (GDCR) and Step Advantage Policy Optimization (SAPO).
3.1
Training-Time ER Graph Construction
As discussed in Section
2
, the latent world graph
𝒢
world
\mathcal{G}^{\mathrm{world}}
is unobservable, and the latent task graph
𝒢
q
\mathcal{G}_{q}
for each query is therefore not directly available. During training, we construct a training-time ER graph
𝒢
^
q
=
(
𝒱
^
q
,
ℰ
^
q
)
\hat{\mathcal{G}}_{q}=(\hat{\mathcal{V}}_{q},\hat{\mathcal{E}}_{q})
for each query-answer pair, where nodes denote task-relevant entities, edges denote evidential relations, and the answer entity is annotated as the answer node
v
q
∗
v_{q}^{\ast}
. Conceptually, the training-time ER graph
𝒢
^
q
\hat{\mathcal{G}}_{q}
serves as an observable proxy for the latent task graph.
𝒢
^
q
\hat{\mathcal{G}}_{q}
helps the model learn to reason over entity relations and use search tools to find answer-relevant entities. The resulting
𝒢
^
q
\hat{\mathcal{G}}_{q}
serves as the graph basis for GDCR, which assigns step-level rewards according to progress toward the answer node. We apply structural checks and LLM-based verification during data synthesis; more details can be found in Appendix
B
.
3.2
Graph-Distance Contribution Score
Given the training-time ER graph
𝒢
^
q
\hat{\mathcal{G}}_{q}
and its answer node
v
q
∗
v_{q}^{\ast}
, we estimate the contribution of each graph-linked entity by its shortest-path distance to the answer node. The intuition is that entities closer to the answer node indicate stronger progress toward the answer, and therefore provide a stronger step-level contribution signal.
Formally, for any entity node
v
∈
𝒱
^
q
v\in\hat{\mathcal{V}}_{q}
, let
𝒫
^
​
(
v
,
v
q
∗
)
\hat{\mathcal{P}}(v,v_{q}^{\ast})
denote the set of reachable paths from
v
v
to the answer node
v
q
∗
v_{q}^{\ast}
in
𝒢
^
q
\hat{\mathcal{G}}_{q}
. We define the shortest-path graph distance as:
d
q
​
(
v
,
v
q
∗
)
=
min
p
∈
𝒫
^
​
(
v
,
v
q
∗
)
⁡
|
p
|
,
d_{q}(v,v_{q}^{\ast})=\min_{p\in\hat{\mathcal{P}}(v,v_{q}^{\ast})}|p|,
(4)
where
|
p
|
|p|
is the number of edges in path
p
p
. Based on this distance, the graph-distance contribution score of node
v
v
is defined as:
c
q
​
(
v
)
=
k
−
d
q
​
(
v
,
v
q
∗
)
,
c_{q}(v)=k^{-d_{q}(v,v_{q}^{\ast})},
(5)
where
k
k
is a decay factor. In our experiments, we set
k
=
2
k=2
.
3.3
Graph-Distance Contribution Reward
Having established the training-time ER graph
𝒢
^
q
\hat{\mathcal{G}}_{q}
and the graph-distance contribution score
c
q
​
(
v
)
c_{q}(v)
for each node, we define Graph-Distance Contribution Reward (GDCR) to quantify the extent to which a search agent discovers and explicitly cites relevant entities during a single step.
Let
ℋ
T
\mathcal{H}_{T}
, as denoted in Eq. (
3
), be a trajectory generated by the agent. We first define the following subsets of nodes:
T
t
⊆
𝒱
^
q
,
O
t
⊆
𝒱
^
q
,
T_{t}\subseteq\hat{\mathcal{V}}_{q},\quad O_{t}\subseteq\hat{\mathcal{V}}_{q},
(6)
where
T
t
T_{t}
represents the cumulative set of nodes explicitly cited in the thoughts up to step
t
t
after they have appeared in observations;
O
t
O_{t}
denotes the cumulative set of nodes appearing in the external observations up to step
t
t
. All sets are initialized as empty sets:
T
0
=
O
0
=
∅
.
T_{0}=O_{0}=\emptyset.
(7)
Following the step structure in Section
2
, GDCR computes rewards in two stages: it first scores newly-cited entities in the current thought, and then scores newly-retrieved entities in the current observation.
Reward for Newly-Cited Entities.
In the thought stage, the agent may explicitly cite entities that appeared in previous observations. To keep the reward step-level, we only count entities that are newly cited in the current thought:
Δ
​
C
t
=
T
t
∖
T
t
−
1
.
\Delta C_{t}=T_{t}\setminus T_{t-1}.
(8)
The reward for newly-cited entities of step
t
t
is defined as:
r
t
cite
=
∑
v
∈
Δ
​
C
t
c
q
​
(
v
)
.
r_{t}^{\mathrm{cite}}=\sum_{v\in\Delta C_{t}}c_{q}(v).
(9)
Figures
2
(a) and
2
(b) illustrate how graph distance distinguishes newly-cited entities.
Reward for Newly-Retrieved Entities.
In the observation stage, the action returns external observations that may contain entities not seen in previous observations. Let the newly-retrieved entities at step
t
t
be denoted as:
Δ
​
O
t
=
O
t
∖
O
t
−
1
.
\Delta O_{t}=O_{t}\setminus O_{t-1}.
(10)
The reward for newly-retrieved entities of step
t
t
is then defined as:
r
t
ret
=
∑
v
∈
Δ
​
O
t
c
q
​
(
v
)
.
r_{t}^{\mathrm{ret}}=\sum_{v\in\Delta O_{t}}c_{q}(v).
(11)
Figures
2
(c) and
2
(d) illustrate the same graph-distance comparison for newly-retrieved entities.
Finally, GDCR for step
t
t
is calculated as the sum of the reward for newly-cited entities and newly-retrieved entities:
r
t
,
g
=
r
t
cite
+
r
t
ret
.
r_{t,g}=r_{t}^{\mathrm{cite}}+r_{t}^{\mathrm{ret}}.
(12)
3.4
Step Advantage Policy Optimization
Step Advantage Policy Optimization (SAPO) is a general optimization method that converts process rewards into step-level advantages and combines them with trajectory-level outcome advantages. In this work, SAPO operationalizes the step-level credit derived from GDCR for Agentic Search training. For each query
q
q
, we sample a group of trajectories
{
ℋ
(
i
)
}
i
=
1
G
\{\mathcal{H}^{(i)}\}_{i=1}^{G}
. Each trajectory receives a trajectory-level outcome reward according to final-answer correctness and format validity, which is then group-normalized to obtain the outcome advantage
A
^
o
(
i
)
\hat{A}^{(i)}_{o}
. This term anchors optimization to the final answer objective.
To introduce step-level credit assignment, SAPO uses the GDCR sequence
𝐫
g
(
i
)
=
(
r
1
,
g
(
i
)
,
…
,
r
T
i
,
g
(
i
)
)
\mathbf{r}^{(i)}_{g}=(r^{(i)}_{1,g},\ldots,r^{(i)}_{T_{i},g})
computed along trajectory
ℋ
(
i
)
\mathcal{H}^{(i)}
. Since raw GDCR scales vary across tasks and training-time ER graphs, we normalize the GDCR rewards within each trajectory and clip the resulting step-level signal:
A
t
,
g
(
i
)
=
clip
⁡
(
r
t
,
g
(
i
)
−
mean
t
=
1
T
i
​
(
r
t
,
g
(
i
)
)
std
t
=
1
T
i
​
(
r
t
,
g
(
i
)
)
+
ε
,
−
1
,
1
)
.
A^{(i)}_{t,g}=\mathrm{clip}\left(\frac{r^{(i)}_{t,g}-\mathrm{mean}_{t=1}^{T_{i}}(r^{(i)}_{t,g})}{\mathrm{std}_{t=1}^{T_{i}}(r^{(i)}_{t,g})+\varepsilon},-1,1\right).
(13)
The final advantage assigned to all tokens in step
t
t
combines the outcome advantage and the GDCR-based step advantage:
A
t
(
i
)
=
A
^
o
(
i
)
+
λ
|
A
^
o
(
i
)
|
A
t
,
g
(
i
)
,
t
=
1
,
…
,
T
i
,
A^{(i)}_{t}=\hat{A}^{(i)}_{o}+\lambda|\hat{A}^{(i)}_{o}|A^{(i)}_{t,g},\quad t=1,\ldots,T_{i},
(14)
where
λ
\lambda
controls the strength of the step-level signal. Thus, SAPO preserves the trajectory-level correctness objective while assigning different advantages to different steps according to GDCR.
Finally, the policy is optimized with the GRPO-style objective:
J
⁡
(
θ
)
=
\displaystyle J(\theta)=
𝔼
(
q
,
y
)
∼
𝒟
,
ℬ
q
[
1
G
∑
i
=
1
G
1
|
ℋ
(
i
)
|
∑
j
=
1
|
ℋ
(
i
)
|
\displaystyle\mathbb{E}_{(q,y)\sim\mathcal{D},\,\mathcal{B}_{q}}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|\mathcal{H}^{(i)}|}\sum_{j=1}^{|\mathcal{H}^{(i)}|}
(15)
min
(
ρ
i
,
j
(
θ
)
A
i
,
j
,
\displaystyle\min\!\Big(\rho_{i,j}(\theta)A_{i,j},
clip
(
ρ
i
,
j
(
θ
)
,
1
−
ϵ
l
,
1
+
ϵ
h
)
A
i
,
j
)
]
,
\displaystyle\mathrm{clip}(\rho_{i,j}(\theta),1-\epsilon_{l},1+\epsilon_{h})A_{i,j}\Big)\Bigg],
where
ℬ
q
=
{
ℋ
(
i
)
}
i
=
1
G
\mathcal{B}_{q}=\{\mathcal{H}^{(i)}\}_{i=1}^{G}
denotes the trajectory group,
ρ
i
,
j
​
(
θ
)
\rho_{i,j}(\theta)
is the token-level importance ratio,
A
i
,
j
A_{i,j}
is the advantage of the step to which token
j
j
belongs, and
ϵ
l
,
ϵ
h
\epsilon_{l},\epsilon_{h}
are clipping bounds.
