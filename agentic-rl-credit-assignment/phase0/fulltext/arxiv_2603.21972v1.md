# Demystifying Reinforcement Learning for Long-Horizon Tool-Using Agents: A Comprehensive Recipe

paper_id: arxiv:2603.21972v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Large Language Models (LLMs) have evolved from static text generators into general-purpose autonomous agents capable of reasoning, acting, and interacting with dynamic environments
[
51
,
28
]
. This paradigm shift has enabled diverse applications, ranging from information-seeking agents navigating open-ended web environments
[
12
,
15
]
to GUI agents manipulating complex user interfaces
[
47
]
and software engineering agents modifying and debugging real-world codebases
[
10
,
49
,
48
]
. Across these scenarios, agents must engage in long-horizon planning: decomposing high-level goals into manageable sub-tasks, orchestrating tool usage, and satisfying multifaceted constraints to ensure the successful completion of tasks
[
43
,
46
]
.
Training agents capable of long-horizon tool use remains an open challenge, establishing Reinforcement Learning (RL) as a primary paradigm for optimizing these capabilities through exploration and feedback
[
1
,
16
]
. However, existing insights into agentic RL stem predominantly from short-horizon tasks involving single-step reasoning
[
52
]
or few-turn interactions
[
11
,
55
]
. In contrast, real-world agentic workflows require long-horizon planning, characterized by dozens of tool invocations and extensive trajectories. While recent efforts have introduced targeted algorithms to tackle this complexity, such as modifying exploration strategies
[
9
,
6
]
or synthesizing adaptive environments
[
19
,
42
]
, these works typically explore a limited subset of the RL design space. Crucially, they lack a holistic view of how factors ranging from reward shaping and data composition to model scaling and environmental stability jointly shape performance. Therefore, the community still lacks a comprehensive and practical recipe for scaling RL in complex, long-horizon agentic scenarios.
To fully explore this design space and bridge the aforementioned gap, we require an environment that is both complex yet computationally tractable. We adopt
TravelPlanner
[
46
]
as our primary testbed, which perfectly exemplifies the challenges of long-horizon agents. It requires
orchestrating diverse tools
(e.g., transport and accommodation search) to satisfy
multifaceted constraints
(e.g., budget, personal preferences, and hallucination avoidance), presenting a challenge where even top-tier models such as Kimi-K2.5
[
35
]
achieve success rates below 15%. Unlike tasks relying on costly and high-latency external APIs, TravelPlanner operates within a local sandbox, providing the zero-cost, high-throughput simulation essential for scaling RL exploration. Leveraging this efficient testbed, we implement
STAR
(
S
ynthesis,
T
raining,
A
nd
R
einforcement), a unified post-training pipeline designed to systematically instill and refine long-horizon planning capabilities. Furthermore, moving beyond intra-task evaluation, we assess our trained policies on both in-domain planning tasks and out-of-domain (OOD) knowledge-intensive QA benchmarks to evaluate their broader generalization.
Utilizing the STAR framework, we conduct a large-scale empirical study to decompose the long-horizon RL design space along 5 critical axes:
reward shaping
(dense
vs
. sparse, with or without curriculum-style staging),
model scaling
(1.5B, 3B, and 7B variants),
data composition
(sample quantity and difficulty),
algorithm selection
(standard GRPO
vs
. exploration-heavy variants), and
environmental stability
(injecting random tool failures). By rigorously isolating each factor, we distill the following key takeaways: (1)
Reward and algorithm choices are scale-dependent:
smaller models benefit most from staged curriculum rewards and exploration-heavy algorithms, whereas larger models favor simpler dense rewards and standard GRPO for both accuracy and efficiency; (2)
Data exhibits a sweet spot:
approximately 1K training samples with a balanced difficulty mixture provide the optimal trade-off between in-domain performance and OOD generalization; and (3)
Environmental stability is critical:
environmental noise can noticeably degrade the performance of long-horizon agents. Finally, following the optimal strategies identified across these factors, our STAR-trained 1.5B-7B models achieve state-of-the-art (SOTA) performance on the TravelPlanner test set, significantly outperforming the strongest commercial LLMs as shown in Figure
1
.
In summary, our contributions are as follows:
•
A Holistic Post-training Pipeline:
We leverage TravelPlanner as a scalable testbed for long-horizon agents and develop STAR, a unified pipeline encompassing data synthesis, supervised fine-tuning (SFT), and RL, validated across both in-domain and OOD tasks.
•
A Large-scale Empirical Study:
We systematically dissect the RL design space, providing empirical insights into how reward shaping, model scaling, data composition, algorithm selection, and environmental stability jointly determine policy optimization.
•
Actionable Recipe & SOTA Performance:
We derive a practical, scale-aware recipe for training long-horizon agents. Applying this recipe, our open-weight models achieve SOTA performance on TravelPlanner, surpassing leading proprietary LLMs and providing a foundation for future agentic RL research.

## Method

We introduce the
STAR
pipeline, a unified post-training framework designed for long-horizon agents on TravelPlanner. As illustrated in Figure
3
, the pipeline comprises three sequential stages: data synthesis to construct queries with controllable difficulty, SFT to obtain task-aware initial policies, and RL to further strengthen long-horizon planning behaviors.
Data Synthesis:
Addressing the scarcity of training data, we develop a synthesis procedure to generate additional TravelPlanner-style queries. We first sample atomic travel elements (e.g., origin, destination, and dates) and validate their feasibility within the sandbox to ensure the existence of ground-truth solutions. Using these validated constraints and dynamically estimated budgets, we employ open-sourced models
[
5
,
23
]
to generate natural language queries via back-translation. To obtain queries with controllable difficulty, we follow the original TravelPlanner design, categorizing them into specific difficulty levels (i.e., easy, medium, and hard) by varying the number and types of constraints. Detailed definitions and concrete examples of difficulty levels are provided in
Appendix Table
6
.
SFT:
To mitigate the cold-start issue and equip the policy with basic task understanding, we apply SFT prior to RL. We follow a rejection-sampling style procedure: first selecting a strong teacher model to perform ReAct inference on the synthesized queries, retaining only trajectories that achieve
Success
under the evaluation protocol. The resulting high-quality trajectories serve as gold supervision for SFT, yielding task-specialized initial checkpoints for all model sizes.
RL:
The core of our framework is the RL stage, where the agent optimizes long-horizon planning via environmental feedback. We utilize
rLLM
[
33
]
, a popular framework for post-training language agents. Aligned with the evaluation protocol, we implement a spectrum of reward signals ranging from dense to sparse:
•
Sum:
A dense reward aggregating all sub-metrics, defined as
r
sum
=
s
cs
micro
+
s
cs
macro
+
s
hard
micro
+
s
hard
macro
+
s
success
r^{\text{sum}}=s_{\text{cs}}^{\text{micro}}+s_{\text{cs}}^{\text{macro}}+s_{\text{hard}}^{\text{micro}}+s_{\text{hard}}^{\text{macro}}+s^{\text{success}}
.
•
Macro:
A semi-sparse reward focusing on macro-level constraint satisfaction, defined as
r
macro
=
s
cs
macro
+
s
hard
macro
+
s
success
r^{\text{macro}}=s_{\text{cs}}^{\text{macro}}+s_{\text{hard}}^{\text{macro}}+s^{\text{success}}
.
•
Success:
A purely sparse binary reward, defined as
r
success
=
s
success
r^{\text{success}}=s^{\text{success}}
.
•
Curriculum:
Following
Zhu et al. [61]
, we implement a staged curriculum where the reward function transitions from
r
sum
r^{\text{sum}}
to
r
success
r^{\text{success}}
during training to guide exploration.
We employ GRPO
[
31
]
as the primary optimization algorithm. For a query
q
q
, we sample a group of
G
G
trajectories
{
ℋ
(
1
)
,
…
,
ℋ
(
G
)
}
\{\mathcal{H}^{(1)},\ldots,\mathcal{H}^{(G)}\}
from the old policy
π
θ
old
\pi_{\theta_{\text{old}}}
. The objective maximizes the surrogate advantage as follows:
𝒥
GRPO
​
(
θ
)
=
\displaystyle\mathcal{J}_{\text{GRPO}}(\theta)=
𝔼
q
∼
𝒟
,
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
∼
π
θ
old
\displaystyle\mathbb{E}_{q\sim\mathcal{D},\{\mathcal{H}^{(i)}\}_{i=1}^{G}\sim\pi_{\theta_{\text{old}}}}
[
1
∑
i
=
1
G
|
ℋ
(
i
)
|
​
∑
i
=
1
G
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
min
⁡
(
ρ
j
(
i
)
​
A
^
(
i
)
,
clip
​
(
ρ
j
(
i
)
,
1
−
ϵ
low
,
1
+
ϵ
high
)
​
A
^
(
i
)
)
]
,
\displaystyle\Bigg[\frac{1}{\sum_{i=1}^{G}|\mathcal{H}^{(i)}|}\sum_{i=1}^{G}\sum_{j=1}^{|\mathcal{H}^{(i)}|}\min\Big(\rho_{j}^{(i)}\hat{A}^{(i)},\text{clip}(\rho_{j}^{(i)},1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})\hat{A}^{(i)}\Big)\Bigg],
where
ρ
j
(
i
)
\rho_{j}^{(i)}
is the importance sampling ratio,
ϵ
low
\epsilon_{\text{low}}
and
ϵ
high
\epsilon_{\text{high}}
denote the asymmetric clipping bounds, and
A
^
(
i
)
\hat{A}^{(i)}
is the advantage computed by normalizing rewards within the sampled group. Finally, to systematically explore the RL design space, we extend
rLLM
into a modular setup that flexibly varies data, rewards, algorithms, and environmental dynamics, facilitating subsequent empirical study.
Table 1
:
In-domain performance (%) across reward designs on the TravelPlanner test set.
Best results for each model scale are in
bold
. Smaller models benefit most from the progressive
Curriculum
reward, while the stronger 7B model favors the dense
Sum
reward.
Commonsense
Hard Constraint
Scale
Method
Micro
Macro
Micro
Macro
Success
1.5B
Base
30.1
0.0
0.0
0.0
0.0
SFT
65.9
15.4
17.2
12.1
6.9
Sum
95.1
71.6
51.4
33.4
33.1
Macro
93.4
68.4
47.9
31.6
30.1
Success
93.9
68.2
51.0
34.7
33.8
Curriculum
93.9
70.2
51.0
35.4
34.9
3B
Base
46.5
0.0
0.0
0.0
0.0
SFT
70.4
24.6
28.6
20.0
12.2
Sum
97.6
82.5
64.8
47.6
47.0
Macro
95.1
79.6
68.8
52.3
48.2
Success
90.6
76.1
62.6
47.7
46.6
Curriculum
95.3
83.0
67.6
51.0
49.9
7B
Base
55.8
0.1
0.7
0.7
0.1
SFT
77.1
33.1
40.6
31.3
19.7
Sum
96.9
87.4
78.7
66.5
62.8
Macro
97.0
89.8
77.3
60.0
58.9
Success
91.4
78.3
73.4
64.0
60.9
Curriculum
96.1
85.1
76.6
60.4
57.0
