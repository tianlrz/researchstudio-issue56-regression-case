# SLEA-RL: Step-Level Experience Augmented Reinforcement Learning for Multi-Turn Agentic Training

paper_id: arxiv:2603.18079v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Figure 1:
Validation success rate on WebShop (Qwen2.5-1.5B-Instruct).
SLEA
-RL achieves faster convergence and higher asymptotic performance compared to GiGPO and GRPO. Training curves are included in Appendix
E
.
Large language model (LLM) agents
(
Yao et al., 2022b
;
Shinn et al., 2023
)
have demonstrated remarkable capabilities across complex tasks such as web navigation
(
Yao et al., 2022a
)
, embodied planning
(
Shridhar et al., 2021
)
, and tool-integrated reasoning
(
Jin et al., 2025
)
. Reinforcement learning (RL) has become a key paradigm for training these agents, with group-based algorithms such as GRPO
(
Guo et al., 2025
)
and Dr. GRPO
(
Liu et al., 2025
)
proving especially effective. Despite these advances, each task execution remains largely episodic: current LLM agents operate in isolation, unable to learn from past successes or failures across episodes, which significantly hinders their evolution.
Multi-turn tool-use tasks—such as ALFWorld
(
Shridhar et al., 2021
)
, WebShop
(
Yao et al., 2022a
)
, and interactive web search—present a fundamentally different challenge than single-turn reasoning
(
Achiam et al., 2023
;
Hui et al., 2024
;
Team et al., 2023
;
Liu et al., 2024
)
. Unlike static settings where the context remains fixed throughout generation, multi-turn environments change at every step: each action reveals a new room configuration, each click surfaces new listings. The agent must continuously adapt its reasoning to an ever-changing world state across dozens of sequential decisions.
Standard RL approaches
(
Schulman et al., 2017
;
Ahmadian et al., 2024
;
Guo et al., 2025
;
Zheng et al., 2025a
;
Feng et al., 2025
)
face three compounding challenges in this setting. First, each training rollout acts in isolation: episodes begin from scratch with no memory of prior interactions, causing the agent to repeat mistakes and discard successful strategies across thousands of rollouts. Second, most multi-turn environments provide only
sparse, outcome-level rewards
, leaving dozens of intermediate steps without learning signal and making credit assignment difficult. Third, RL training proceeds purely through
weight updates
, discarding the structured, interpretable knowledge that accumulates across episodes in a form that could directly guide future behavior.
Recent work on experience-augmented agents
(
Xia et al., 2026
;
Zhang et al., 2026
;
Cai et al., 2025b
)
addresses the first limitation by organizing successful trajectories into retrievable libraries. However, these methods perform
task-level
retrieval: a fixed set of experiences is fetched once based on the initial task description and held constant for the entire episode. In multi-turn settings, this provides increasingly stale context as the environment state diverges from the original task prompt. Hence, these limitations raise a core question:
Can LLM agents learn to leverage step-specific accumulated experience throughout an episode, matching retrieved strategies to the current observation at every decision point?
The key insight is that relevant accumulated experience is
state-dependent
: the strategies useful when a WebShop agent first navigates to a product category differ fundamentally from those needed when comparing two specific items at checkout twenty steps later. This state-dependence connects naturally to step-level credit assignment:
How does agent determine which intermediate actions causally contributed to the final outcome particularly when episodes span dozens of steps?
Just as not all intermediate actions deserve equal credit for the episode outcome, not all steps benefit equally from the same retrieved experiences. Step-level retrieval addresses both dimensions simultaneously: by conditioning retrieved experiences on the current observation, agents receive targeted support at exactly the steps where it matters, improving the quality of the exploratory actions that receive fine-grained credit.
To this end, we propose
SLEA
-RL
(Step-Level Experience-Augmented Reinforcement Learning)
, a multi-turn RL framework that integrates step-level experience retrieval directly into the training loop. At each decision step,
SLEA
-RL retrieves relevant experiences from a structured experience library conditioned on the current observation, injecting them via format-preserving augmentation. To enable efficient retrieval at scale,
SLEA
-RL clusters structurally equivalent observations into equivalence classes, so that experiences proven effective at one state immediately benefit all similar states across trajectories. The experience library self-evolves through quality-controlled semantic analysis of the best and worst trajectories each epoch, with score-based admission and rate-limited extraction maintaining quality under continuous update pressure. Crucially, experiences are used during both training and inference, ensuring that the policy learns to effectively leverage retrieved experiences rather than treating them as a test-time artifact.
Our main contributions are:
•
Step-level experience retrieval with observation clustering.
Unlike existing methods that retrieve experiences once per task,
SLEA
-RL retrieves at each decision step conditioned on the current observation, and clusters structurally similar observations for efficient retrieval and automatic cross-trajectory generalization.
•
Quality-controlled self-evolving experience library.
We introduce score-based admission with rate-limited extraction that prevents degradation under continuous update pressure, enabling the experience library to co-evolve with the policy through semantic analysis rather than gradient updates.
•
Empirical validation on long-horizon benchmarks.
SLEA
-RL achieves strong results on ALFWorld, WebShop, and seven search-augmented QA tasks, outperforming many standard RL and experience-augmented baselines.

## Method

We propose
SLEA
-RL, a multi-turn reinforcement learning framework that integrates step-level experience retrieval into agent training. The framework contains three interleaved components:
(i) Self-evolving experience library, which distills reusable strategies and warnings from successful and failed trajectories through quality-controlled semantic analysis.
(ii) Step-level observation clustering with cluster-indexed retrieval, enabling efficient retrieval of relevant past experiences.
(iii) Experience-augmented rollouts with policy optimization, where retrieved experiences are incorporated into the agent context during training to guide decision-making.
3.1
Experience Library
The experience library
E
=
E
+
∪
E
−
E=E^{+}\cup E^{-}
is a structured repository of textual experiences accumulated during training. Each entry
e
∈
E
e\in E
is represented as a tuple
e
=
(
s
e
,
l
e
,
z
e
)
e=(s_{e},l_{e},z_{e})
, where
s
e
s_{e}
is a natural-language description of a strategy or warning,
l
e
∈
{
principle
,
pattern
,
example
}
l_{e}\in\{\text{principle},\text{pattern},\text{example}\}
denotes its abstraction level, and
z
e
∈
ℝ
z_{e}\in\mathbb{R}
is a quality score derived from the reward of the trajectory from which the experience is extracted.
The library is divided into two zones: a
strategy zone
E
+
E^{+}
, which stores successful strategies organized hierarchically into principles, reasoning patterns, and concrete examples; and a
warning zone
E
−
E^{-}
, which records failure knowledge such as common mistakes and recurring failure patterns. To control growth, the library capacity is limited to
C
C
entries per level in each zone.
We use
ε
t
⊂
E
\varepsilon_{t}\subset E
to denote the subset of experiences retrieved at step
t
t
for a given observation. The library evolves through semantic analysis rather than gradient updates (Section
3.4
), providing interpretable knowledge structures that can be inspected and transferred across agents.
3.2
Step-level Observation Clustering
Next, we introduce the observation clustering mechanism to enable efficient experience retrieval and consistent step-level credit assignment. In multi-turn environments, many observations are semantically similar; clustering allows such states to share both advantages and retrieved experiences. Prior work groups similar observations for advantage normalization
(
Feng et al., 2025
)
.
SLEA
-RL extends this idea by using the same structure to index reusable experiences.
We maintain a cluster index
𝒞
=
{
c
1
,
…
,
c
M
}
\mathcal{C}=\{c_{1},\ldots,c_{M}\}
, where each cluster
c
i
c_{i}
is represented by a prototype observation
rep
⁡
(
c
i
)
\mathrm{rep}(c_{i})
and stores associated experience pools
E
c
i
+
⊆
E
+
E^{+}_{c_{i}}\subseteq E^{+}
and
E
c
i
−
⊆
E
−
E^{-}_{c_{i}}\subseteq E^{-}
. Given a new observation
o
t
o_{t}
, we assign it to an existing cluster or create a new one:
c
(
o
t
)
=
{
c
i
if
​
∃
c
i
:
sim
⁡
(
o
t
,
rep
⁡
(
c
i
)
)
≥
δ
new cluster
otherwise.
\displaystyle c(o_{t})=\begin{cases}c_{i}&\text{if }\exists\,c_{i}:\ \mathrm{sim}(o_{t},\mathrm{rep}(c_{i}))\geq\delta\\
\text{new cluster}&\text{otherwise.}\end{cases}
where
sim
​
(
⋅
,
⋅
)
\text{sim}(\cdot,\cdot)
is a sequence similarity function and
δ
\delta
is the similarity threshold.
If the assigned cluster already contains experiences, retrieval is performed directly from its pools:
ε
t
=
TopK
⁡
(
E
c
⁡
(
o
t
)
+
,
k
+
)
∪
TopK
⁡
(
E
c
⁡
(
o
t
)
−
,
k
−
)
,
\varepsilon_{t}=\mathrm{TopK}\!\left(E^{+}_{c(o_{t})},k^{+}\right)\cup\mathrm{TopK}\!\left(E^{-}_{c(o_{t})},k^{-}\right),
(1)
where
k
+
k^{+}
and
k
−
k^{-}
control the number of retrieved strategies and warnings. This cluster-indexed retrieval avoids scanning the full library while ensuring both positive and cautionary guidance.
If the cluster has no associated experiences, the method falls back to library-wide semantic retrieval:
ε
t
=
TopK
⁡
(
{
e
∈
E
:
sim
⁡
(
o
t
,
e
)
>
δ
}
,
k
)
,
\varepsilon_{t}=\mathrm{TopK}\!\left(\{e\in E:\mathrm{sim}(o_{t},e)>\delta\},k\right),
(2)
and the retrieved experiences are linked to the cluster for future reuse.
As training progresses, most observations match existing clusters, making retrieval increasingly efficient and targeted. During library evolution (Section
3.4
), newly admitted experiences are associated with relevant clusters, while score-based admission replaces lower-quality entries, allowing cluster pools to improve alongside the policy.
3.3
Experience-Augmented Rollout
Building the observation clustering,
SLEA
-RL performs
step-level experience retrieval
during rollout. At step
t
t
in a trajectory, the agent observes
o
t
o_{t}
and retrieves relevant experiences
ε
t
\varepsilon_{t}
using the cluster-indexed mechanism (Eq.
1
–
2
). To avoid injecting low-quality experiences early in training, retrieval is activated only after a warmup of
W
W
epochs and when the library size exceeds
|
E
|
>
C
min
|E|>C_{\min}
.
When retrieval is enabled, the policy conditions on both the current observation and retrieved experiences:
a
t
∼
π
θ
(
⋅
∣
augment
(
o
t
,
ε
t
)
)
,
a_{t}\sim\pi_{\theta}(\cdot\mid\text{augment}(o_{t},\varepsilon_{t})),
(3)
where experiences are inserted into the prompt via format-preserving augmentation (Appendix
A
).
The key distinction from prior work
(
Zhang et al., 2025
;
Cai et al., 2025b
)
is that experience retrieval occurs
at every step
based on the current observation, rather than once from the initial task description. This design allows experience guidance to adapt to evolving agent states and ensures that the model learns to utilize retrieved experiences during training under the same conditions used at inference.
3.4
Self-Evolving Experience Library
The experience library evolves through
quality-controlled semantic analysis
rather than gradient updates. Naively extracting experiences from all trajectories would generate hundreds of candidates per step, causing eviction churn and unstable retrieval.
SLEA
-RL addresses this with three controls: outcome partitioning, selective extraction, and score-based admission.
Outcome partitioning.
After rollout, trajectories are split by reward. Let
r
j
=
R
⁡
(
τ
j
)
r_{j}=R(\tau_{j})
denote the reward of trajectory
τ
j
\tau_{j}
. Using a threshold
η
\eta
(typically the batch median), we form
𝒯
+
=
{
τ
j
:
r
j
>
η
}
,
𝒯
−
=
{
τ
j
:
r
j
≤
η
}
,
\displaystyle\mathcal{T}^{+}=\{\tau_{j}:r_{j}>\eta\},\quad\mathcal{T}^{-}=\{\tau_{j}:r_{j}\leq\eta\},
where successes provide strategy signals and failures reveal pitfalls.
Selective extraction.
Only the top-
K
traj
K_{\text{traj}}
trajectories from
𝒯
+
\mathcal{T}^{+}
and bottom-
K
traj
K_{\text{traj}}
from
𝒯
−
\mathcal{T}^{-}
are analyzed for experience extraction. An auxiliary LLM summarizes reusable strategies (from successes) or warnings (from failures). Each extracted experience inherits the episode reward of its source trajectory as its quality score
z
e
=
R
⁡
(
τ
)
z_{e}=R(\tau)
. To limit growth, each evolution step generates at most
K
strat
K_{\text{strat}}
strategies and
K
warn
K_{\text{warn}}
warnings.
Score-based admission.
Each library zone has capacity
C
C
. A candidate experience is admitted only if its quality score
z
e
z_{e}
exceeds the lowest-scoring entry in that zone; otherwise it is discarded. As the policy improves, higher-reward trajectories yield higher-quality experiences that replace older ones, keeping the library aligned with the agent’s evolving capabilities. Accepted experiences are inserted into
E
+
E^{+}
or
E
−
E^{-}
and associated with relevant observation clusters.
3.5
Policy Optimization
SLEA
-RL combines episode-level and step-level credit assignment. For each task, we sample
G
G
trajectories with experience-augmented rollout and compute episode-level advantages following GRPO.
To provide fine-grained credit, we introduce
step-level advantages
based on observation clusters (Section
3.2
). For each cluster, we group steps with similar observations across trajectories and normalize their discounted returns within the group. This assigns different credit to actions taken under similar states but leading to different outcomes.
The final advantage is a weighted combination:
A
^
=
A
episode
+
w
⋅
A
step
,
\hat{A}=A_{\text{episode}}+w\cdot A_{\text{step}},
(4)
where
w
w
controls the contribution of step-level credit. The policy is then optimized using the standard clipped GRPO objective with
A
^
\hat{A}
.
Importantly,
SLEA
-RL requires no additional loss terms or auxiliary passes: experience-guided learning arises directly from rollout, where retrieved experiences influence actions and are reinforced through their impact on returns.
Step-level advantages provide fine-grained credit at individual decision points. For each timestep
t
t
across all
G
G
trajectories, we assign the observation
o
t
(
i
)
o_{t}^{(i)}
to its nearest cluster in the embedding space (Section
3.2
). Steps from different trajectories that map to the
same
cluster
c
c
form a step-level group: these are decisions made under similar states but potentially leading to different outcomes. Formally, we collect all (action, discounted return) pairs from steps assigned to
c
c
into
𝒮
⁡
(
c
)
=
{
(
a
t
(
i
)
,
R
^
t
(
i
)
)
∣
c
⁡
(
o
t
(
i
)
)
=
c
}
\mathcal{S}(c)=\{(a_{t}^{(i)},\hat{R}_{t}^{(i)})\mid c(o_{t}^{(i)})=c\}
, where
R
^
t
(
i
)
=
∑
k
=
t
T
γ
k
−
t
​
r
k
(
i
)
\hat{R}_{t}^{(i)}=\sum_{k=t}^{T}\gamma^{k-t}r_{k}^{(i)}
is the discounted return from step
t
t
, computed from per-step environment rewards
r
k
(
i
)
r_{k}^{(i)}
(distinct from the episode-level reward
R
(
i
)
=
R
⁡
(
τ
(
i
)
)
R^{(i)}=R(\tau^{(i)})
). Within each such group, we normalize the discounted returns to obtain per-step advantages:
A
step
​
(
a
t
(
i
)
)
=
R
^
t
(
i
)
−
mean
​
(
{
R
^
t
(
j
)
∣
(
a
t
(
j
)
,
R
^
t
(
j
)
)
∈
𝒮
⁡
(
c
)
}
)
std
​
(
{
R
^
t
(
j
)
∣
(
a
t
(
j
)
,
R
^
t
(
j
)
)
∈
𝒮
⁡
(
c
)
}
)
\displaystyle A_{\text{step}}(a_{t}^{(i)})=\frac{\hat{R}_{t}^{(i)}-\text{mean}\!\left(\{\hat{R}_{t}^{(j)}\mid(a_{t}^{(j)},\hat{R}_{t}^{(j)})\in\mathcal{S}(c)\}\right)}{\text{std}\!\left(\{\hat{R}_{t}^{(j)}\mid(a_{t}^{(j)},\hat{R}_{t}^{(j)})\in\mathcal{S}(c)\}\right)}
(5)
Actions taken at the same observation cluster but leading to different outcomes receive different credit, enabling the policy to distinguish effective from ineffective decisions at each state. The combined advantage for each action
a
t
(
i
)
a_{t}^{(i)}
is:
A
^
​
(
a
t
(
i
)
)
=
A
episode
​
(
τ
(
i
)
)
+
w
⋅
A
step
​
(
a
t
(
i
)
)
\hat{A}(a_{t}^{(i)})=A_{\text{episode}}(\tau^{(i)})+w\cdot A_{\text{step}}(a_{t}^{(i)})
(6)
where
w
w
controls the relative weight of step-level credit assignment. The policy is updated using the clipped surrogate objective extended with the multi-level advantage:
𝒥
⁡
(
θ
)
\displaystyle\mathcal{J}(\theta)
=
𝔼
d
,
{
τ
(
i
)
}
[
1
G
∑
i
=
1
G
1
T
i
∑
t
=
1
T
i
\displaystyle=\mathbb{E}_{d,\{\tau^{(i)}\}}\bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_{i}}\sum_{t=1}^{T_{i}}
min
⁡
(
ρ
t
(
i
)
​
A
^
t
(
i
)
,
clip
​
(
ρ
t
(
i
)
,
−
ϵ
,
+
ϵ
)
​
A
^
t
(
i
)
)
\displaystyle\;\;\min\!\Big(\rho_{t}^{(i)}\hat{A}_{t}^{(i)},\,\text{clip}(\rho_{t}^{(i)},1\!-\!\epsilon,1\!+\!\epsilon)\,\hat{A}_{t}^{(i)}\Big)
−
β
D
KL
(
π
θ
∥
π
ref
)
]
,
\displaystyle\;\;-\beta\,D_{\text{KL}}(\pi_{\theta}\|\pi_{\text{ref}})\bigg],
(7)
where
ρ
t
(
i
)
=
π
θ
​
(
a
t
(
i
)
|
o
≤
t
(
i
)
,
d
,
ε
t
)
π
old
​
(
a
t
(
i
)
|
o
≤
t
(
i
)
,
d
,
ε
t
)
\rho_{t}^{(i)}=\frac{\pi_{\theta}(a_{t}^{(i)}|o_{\leq t}^{(i)},d,\varepsilon_{t})}{\pi_{\text{old}}(a_{t}^{(i)}|o_{\leq t}^{(i)},d,\varepsilon_{t})}
is the per-step importance ratio conditioned on the experience-augmented context.
