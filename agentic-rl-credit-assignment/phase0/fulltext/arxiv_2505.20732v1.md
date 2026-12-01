# SPA-RL: Reinforcing LLM Agents via Stepwise Progress Attribution

paper_id: arxiv:2505.20732v1
tier: H
source_used: html_arxiv
warning: none

## Intro

Recent advances in large language models (LLMs) have demonstrated their impressive capability to serve as intelligent agents, yielding a wide range of application domains such as web agents
(
1
,
2
)
, search agents
(
3
,
4
,
5
)
, code agents
(
6
,
7
)
, and embodied agents
(
8
,
9
,
10
)
.
LLM-based agents often perform multi-step planning and interact with external environments to complete specific tasks.
In such goal-reaching scenarios, reinforcement learning (RL)
(
11
)
is widely used, as it optimizes sequential decision-making and naturally endows agents with “explore-and-exploit” capabilities to maximize task performance in dynamic and interactive environments.
However, a significant challenge still remains for RL training in LLM agents: agentic tasks are often long-horizon with
sparse and delayed rewards
, where a reward indicating the task completion is provided only at the end of the trajectory. This nature of sparsity and delay makes it difficult to propagate the final reward signal back to the intermediate actions taken in earlier steps of the trajectory. Without such intermediate feedback, agents often struggle to distinguish which specific actions contribute positively or negatively to the final outcome.
While recent studies have increasingly adopted process supervision to address the challenges posed by delayed rewards
(
12
,
13
)
, these approaches primarily emphasize local optimization (as summarized in Table
1
). That is, they tend to greedily optimize for actions that appear optimal in the short term, often overlooking their alignment with long-term goal achievement.
This limitation is critical, as short-sighted decisions can ultimately lead to globally suboptimal outcomes.
To train effective LLM agents for long-horizon tasks, it is therefore essential to assign intermediate rewards that not only guide stepwise behavior but also provide guarantees of global optimality.
Table 1
:
Comparison among different RL-based training methods in the ALFWorld environment.
Method
Primary Optimization Objective
Process Rewarding
Success (%)
Policy Gradient
(
11
)
Global (Maximize final reward)
✗
72.4
RLOO
(
14
)
Global (Maximize final reward)
✗
71.6
GRPO
(
15
)
Global (Maximize final reward)
✗
70.9
StepAgent
(
12
)
Local (Optimize per-step action greedily)
Imitation Reward
75.4
PRM4A
(
13
)
Local (Optimize per-step action greedily)
Stepwise Value
73.9
SPA (Ours)
Global
(Maximize task completion)
Stepwise Progress
79.1
In this work, we introduce
S
tepwise
P
rogress
A
ttribution (
SPA
), a general reward redistribution framework that effectively reinforces LLM agents by offering goal-oriented intermediate rewards.
SPA is based on the observation that completing an agentic task requires accumulated progress from individual steps, with each step contributing toward the final goal.
This
stepwise progress
serves as the basis for intermediate rewards.
To achieve this, we train a progress estimator to assign a contribution score for each step. The sum of per-step scores represents the agent’s estimated task completion.
The estimator is optimized to minimize the difference between the cumulative score and the actual task completion, i.e., the observed outcome reward.
As the estimator becomes sufficiently accurate in predicting the task completion, its estimated per-step contribution becomes a valid indicator of incremental progress.
At the same time, the summation form of stepwise contributions consistently aligns the intermediate attribution objective with the ultimate task completion goal
(see Appendix
A
for theoretical analysis).
During agent policy training, we combine the predicted stepwise progress with a
grounding signal
indicating whether each step is able to be executed in the environment as the final intermediate reward, to further enhance the learning effectiveness in RL.
Extensive experiments on three common agentic benchmarks (WebShop
(
16
)
, ALFWorld
(
17
)
, and VirtualHome
(
18
)
) demonstrate that our SPA consistently outperforms previous approaches.
On average, SPA achieves a 2.5% improvement in success rate and a 1.9% improvement in grounding accuracy compared to the state-of-the-art method.
These results highlight the effectiveness of our method in both generating executable actions and completing tasks.
Further analyses confirm that our method yields suitable intermediate rewards more effectively for developing LLM agents.
In summary, our key contributions are as follows:
•
We propose Stepwise Progress Attribution (SPA), a novel framework that attributes incremental progress to each step within a multi-step trajectory.
By decomposing delayed rewards into stepwise contributions, SPA enables effective reward redistribution and ensures a cohesive alignment between intermediate progress and final task completion.
•
We seamlessly integrate SPA into reinforcement learning by leveraging its predicted stepwise progress as dense intermediate rewards. Combined with grounding signals for executable actions, this approach significantly enhances the training of LLM-based agents on complex agentic tasks.
•
Our method achieves state-of-the-art performance across several widely used agent benchmarks (including Webshop, ALFWorld, and VirtualHome), consistently outperforming existing methods in success rate and grounding accuracy.
Extensive analyses substantiate that SPA provides superior intermediate rewards, yielding more effective RL training outcomes.

## Method

Figure 1
:
Overview of our proposed Stepwise Progress Attribution (SPA) framework for training LLM agents with RL.
This section presents our proposed method, with the overview shown in Figure
1
. First, we endow LLM agents with the basic task planning capability via behavior cloning (Section
3.1
). Then, we construct a progress estimator to attribute the final reward to stepwise intermediate rewards (Section
3.2
). Finally, we leverage these rewards for reinforcement learning of LLM agents (Section
3.3
).
3.1
Behavior Cloning
To achieve basic task planning, we ask LLM agents to perform behavior cloning (BC) via supervised fine-tuning (SFT) on successful expert trajectories. Following previous studies
(
21
,
10
)
, We adopt the ReAct-style
(
22
)
trajectory format, where a Chain-of-Thought (CoT) rationale
(
23
)
is provided prior to each action.
Since each rationale and its corresponding action are generated together, we denote the combined thought–action pair as a single unit
a
t
a_{t}
for simplicity.
Concretely, given an expert trajectory dataset
𝒟
=
{
(
u
,
e
)
(
i
)
}
i
=
1
|
𝒟
|
\mathcal{D}=\bigl\{(u,e)^{(i)}\bigr\}_{i=1}^{|\mathcal{D}|}
, we train the policy model by minimizing the negative log-likelihood of the expert thought-action pairs, excluding observations from the loss computation.
After SFT, the LLM agent acquires fundamental task-planning capabilities, therefore resulting in a base agent
π
b
​
a
​
s
​
e
\pi_{base}
. This process significantly accelerates downstream policy optimization and reduces the sample complexity in the following RL training.
3.2
Reward Redistribution via Stepwise Progress Attribution
Trajectory Collection.
Accurately estimating each action’s contribution to task completion requires observing that action across a wide range of interaction histories. To this end, we employ the base agent
π
b
​
a
​
s
​
e
\pi_{base}
to perform large-scale exploration in the environment, thereby broadly covering the space of possible state–action sequences.
Instead of relying on manually designed complicated exploration schemes
(
24
,
25
,
10
,
26
)
, which constrain the action space and limit exploratory diversity, we adopt a simpler approach.
Specifically, we employ our base agent
π
base
\pi_{\mathrm{base}}
to conduct
M
M
rollouts for each task in the expert trajectory dataset
𝒟
\mathcal{D}
without any demonstrations
. We then aggregates the resulting trajectories to obtain the exploration dataset
𝒟
explore
=
{
{
(
u
i
,
τ
^
i
,
j
,
R
i
,
j
)
}
j
=
1
M
}
i
=
1
|
𝒟
|
\mathcal{D}_{\mathrm{explore}}=\bigl\{\bigl\{(u_{i},\,\hat{\tau}_{i,j},\,R_{i,j})\bigr\}_{j=1}^{M}\bigr\}_{i=1}^{|\mathcal{D}|}
, where
τ
^
i
,
j
\hat{\tau}_{i,j}
represents
j
j
-th trajectory of
i
i
-th task,
R
i
,
j
R_{i,j}
denotes its corresponding final reward.
Progress Estimator Training.
Unlike previous work that evaluates step-level rewards locally, we aim to construct stepwise rewards from a global task completion perspective. Specifically, we aim to measure the contribution of per-step action to the overall task completion, which we term
stepwise progress
.
We treat the delayed reward as an indicator of the final task completion, then leverage the powerful reasoning capability of LLMs to construct a
progress estimator
ℰ
γ
\mathcal{E}_{\gamma}
. It systematically decomposes the delayed reward into stepwise contributions, capturing how each action incrementally advances the agent towards task completion.
Specifically, we append a lightweight multilayer perceptron (MLP)
(
27
)
to the last hidden layer of a pre-trained LLM
π
γ
\pi_{\gamma}
, enabling it to output a scalar contribution score for each state–action pair:
c
^
t
=
MLP
⁡
(
h
t
)
,
h
t
=
f
π
γ
​
(
s
t
,
a
t
)
,
\hat{c}_{t}=\mathrm{MLP}\bigl(h_{t}\bigr)\,,\quad h_{t}=f_{\pi_{\gamma}}(s_{t},a_{t})\,,
(5)
where
s
t
s_{t}
represents the observed trajectory state
(
u
,
a
^
1
,
o
^
1
,
…
,
a
^
t
−
1
,
o
^
t
−
1
)
(u,\hat{a}_{1},\hat{o}_{1},...,\hat{a}_{t-1},\hat{o}_{t-1})
at step
t
t
,
f
π
γ
f_{\pi_{\gamma}}
denotes the encoding operation of
π
γ
\pi_{\gamma}
, and
c
^
t
\hat{c}_{t}
quantifies the estimated contribution of action
a
t
a_{t}
at
t
t
-th step toward the overall task completion.
To achieve progress estimation, we assign a scalar contribution score to each action in the trajectory and constrain that the sum of these contributions matches the ground truth task completion. Concretely, we define the predicted task completion for a trajectory
τ
\tau
as:
R
^
=
∑
t
=
1
N
c
^
t
,
\hat{R}=\sum_{t=1}^{N}\hat{c}_{t}\,,
(6)
where
c
^
t
\hat{c}_{t}
and
N
N
denote the predicted
t
t
-th step contribution and the total number of steps in the trajectory
τ
\tau
, respectively.
To train the progress estimator
ℰ
γ
\mathcal{E}_{\gamma}
, we minimize the Mean Squared Error (MSE) loss between predictions and observations as follows:
ℒ
PE
=
1
|
𝒟
|
∗
M
​
∑
i
=
1
|
𝒟
|
∑
j
=
1
M
(
R
^
i
,
j
−
R
i
,
j
)
2
,
\mathcal{L}_{\text{PE}}=\frac{1}{|\mathcal{D}|*\,M}\sum_{i=1}^{|\mathcal{D}|}\sum_{j=1}^{M}\bigl(\hat{R}_{i,j}-R_{i,j}\bigr)^{2},
(7)
where
R
^
i
,
j
\hat{R}_{i,j}
and
R
i
,
j
∈
[
0
,
1
]
R_{i,j}\in[0,1]
denote the predicted task completion score and the observed final reward in the
j
j
-th rollout of the
i
i
-th task, respectively.
This objective encourages the model to learn to redistribute the final reward across each step in proportion to its actual contribution to task completion.
Stepwise Progress Prediction.
Once the progress estimator is trained, we apply it to a given state–action pair
(
s
t
,
a
t
)
(s_{t},a_{t})
in each trajectory
τ
∈
𝒟
explore
\tau\in\mathcal{D}_{\mathrm{explore}}
, yielding per-step contribution scores
{
c
t
}
t
=
1
n
\{c_{t}\}_{t=1}^{n}
.
Each
c
t
c_{t}
quantifies how much action
a
t
a_{t}
contributes to the eventual task completion. Crucially, since
∑
t
=
1
n
c
t
=
R
^
≈
R
\sum_{t=1}^{n}c_{t}=\hat{R}\;\approx\;R
, the sum of per-step contributions is expected to recover the delayed reward
R
R
, ensuring that the redistributed rewards preserve the overall outcome while providing dense, fine-grained feedback. More detailed discussions are provided in Appendix
A
.
3.3
Reinforcement Learning with Intermediate Rewards
While obtaining the per-step contribution score
c
t
c_{t}
from the progress estimator
ℰ
γ
\mathcal{E}_{\gamma}
, we note that this term only captures the contribution of a step action toward eventual task completion—it does not guarantee that the action can be successfully executed in the environment. To ensure that each intermediate reward also reflects action executability, we introduce a
grounding signal
g
t
g_{t}
that takes the value 1 if
a
t
a_{t}
can be successfully executed in the environment and 0 otherwise. Finally, we define the fused immediate reward as:
r
t
fused
=
α
​
c
t
+
β
​
g
t
,
r_{t}^{\text{fused}}=\alpha\,c_{t}\;+\;\beta\,g_{t},
(8)
where
α
,
β
>
0
\alpha,\beta>0
are the hyperparameters to balance contribution versus grounding. Injecting
r
t
fused
r_{t}^{\mathrm{fused}}
into the RL training objective yields both task-success and environment-grounded learning signals.
Building on the intermediate fused reward
r
t
fused
r_{t}^{\mathrm{fused}}
, we adapt the standard PPO
(
19
)
algorithm to effectively leverage our dense, progress-driven, and environment-grounded feedback. Concretely, we replace the sparse terminal reward
r
t
r_{t}
by
r
t
fuse
r_{t}^{\mathrm{fuse}}
throughout the policy optimization and advantage estimation. The modified expected return is formulated as:
J
fuse
​
(
θ
)
=
𝔼
τ
∼
π
θ
​
[
∑
t
=
1
n
γ
t
−
1
​
r
t
fused
]
,
J_{\mathrm{fuse}}(\theta)=\mathbb{E}_{\tau\sim\pi_{\theta}}\Bigl[\sum_{t=1}^{n}\gamma^{\,t-1}\,r_{t}^{\mathrm{fused}}\Bigr],
(9)
and the clipped surrogate objective is unchanged in form:
ℒ
fused
CLIP
​
(
θ
)
=
𝔼
t
​
[
min
⁡
(
π
θ
​
(
a
t
∣
s
t
)
π
θ
old
​
(
a
t
∣
s
t
)
,
A
^
t
fused
,
clip
⁡
(
π
θ
​
(
a
t
∣
s
t
)
π
θ
old
​
(
a
t
∣
s
t
)
,
1
−
ϵ
,
1
+
ϵ
)
​
A
^
t
fused
)
]
,
\mathcal{L}_{\mathrm{fused}}^{\mathrm{CLIP}}(\theta)=\mathbb{E}_{t}\Bigl[\min\bigl(\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\mathrm{old}}}(a_{t}\mid s_{t})},\hat{A}_{t}^{\mathrm{fused}},\;\mathrm{clip}(\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\mathrm{old}}}(a_{t}\mid s_{t})},1-\epsilon,1+\epsilon)\,\hat{A}_{t}^{\mathrm{fused}}\bigr)\Bigr],
(10)
where the advantages
A
^
t
fused
\hat{A}_{t}^{\mathrm{fused}}
is computed via GAE using temporal-difference errors
δ
t
fused
=
r
t
fused
+
γ
​
V
ϕ
​
(
s
t
+
1
)
−
V
ϕ
​
(
s
t
)
\delta_{t}^{\mathrm{fused}}=r_{t}^{\mathrm{fused}}+\gamma\,V_{\phi}(s_{t+1})-V_{\phi}(s_{t})
, following Eq. (
3
).
By injecting
r
t
fused
r_{t}^{\mathrm{fused}}
instead of the sparse
r
t
r_{t}
, we obtain a dense reward stream that both respects stepwise progress and action executability. This integration enhances credit assignment and policy optimization, distinguishing our approach from vanilla PPO, which relies solely on sparse end-of-episode feedback.
