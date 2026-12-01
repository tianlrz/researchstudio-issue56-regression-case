# Tree Search for LLM Agent Reinforcement Learning

paper_id: arxiv:2509.21240v3
tier: H
source_used: html_arxiv
warning: none

## Intro

Reinforcement Learning (RL) has emerged as a pivotal post-training paradigm for Large Language Models (LLMs), catalyzing the development of several frontier models
(
DeepSeek-AI Team, 2025
;
Yang et al., 2025a
;
OpenAI, 2024
)
.
RL-tuned LLMs trained only with outcome rewards acquire complex reasoning abilities and achieve remarkable gains in single-turn tasks, such as mathematical proof and code generation
(
Team et al., 2025b
;
Yu et al., 2025
;
Chu et al., 2025a
;
Shao et al., 2024
;
Xin et al., 2024
;
Dai et al., 2026
)
.
This suggests that LLMs can learn not only through static imitation, but also by actively interacting with dynamic environments.
Guided by this prospect, recent works have extended this RL paradigm to more complex agent settings involving dynamic, multi-turn interactions
(
Feng et al., 2025b
;
Singh et al., 2025
;
Ji et al., 2026
;
Qian et al., 2025
;
Feng et al., 2025a
)
.
It is believed that such agentic intelligence through long-horizon interaction in open-ended environments is essential for next-generation foundation models
(
Team et al., 2025a
)
.
The agentic RL manifests in two key challenges:
i) Heavy budget taken in LLM rollouts.
Agent settings require LLMs to interact with the environment over multi-turns and complete tasks through sequential decision-making, which consequently leads to agent trajectories with thousands or more tokens alongside multiple tool-calls
(
Dong et al., 2025b
;
Feng et al., 2025b
)
.
Existing group-based RL methods sample multiple independent trajectories for each task in a chain-based rollout scheme, with considerable redundancy in the sampling process.
This is reflected in practical agentic RL by the fact that the rollout phase dominates overall training time and tool-calls can incur substantial costs (e.g., high-priced search APIs).
ii) Sparse supervision in long-horizon, multi-turn trajectories.
Although agent trajectories grow with the number of turns, current agent RL approaches are still primarily driven by outcome rewards.
Such trajectory-level sparse signals make it difficult to identify which specific steps or actions in a multi-turn, interdependent sequence contributed to success or failure.
This means that even with a substantial increase in rollout budget, the sampled agent trajectories are still supervised by the same limited amount of training signal, resulting in a highly imbalanced learning process and even the training collapse
(
Wang et al., 2025c
;
Wang et al., 2025b
;
Jin et al., 2025b
)
.
These two challenges raise a question:
Can we construct more fine-grained supervision signals for agent RL under a limited rollout budget while still solely based on outcome rewards?
In this paper, we propose Tree-based Group Relative Policy Optimization (Tree-GRPO) with an online rollout strategy based on tree search.
Unlike current RL approaches that independently sample complete trajectory rollouts (Figure
2
left), we replace the chain-based sampling logic with a tree-search process, which yields interleaved trajectories with shared prefix segments.
Existing tree-based RL methods
(
Hou et al., 2025
;
Li et al., 2025f
;
Wan et al., 2024
;
Guo et al., 2025
;
Kazemnejad et al., 2024
)
often use token/sentence-level units as tree nodes (Figure
2
mid).
For the agent tasks that have a clear step structure, it is natural to treat a complete Thought-Action-Observation step as the tree node unit (Figure
2
right).
This design with clear contextual segmentation proves more suitable for agent RL (Appendix
B.3
) and explicitly constrains the rollout budget in both tokens and tool-calls.
Under the same budget, our tree-search method can obtain around
1.5
×
1.5\times
samples (depending on the tree structure) compared to the chain-based method, which is highly significant for multi-turn agentic RL training where rollout costs are substantial.
Furthermore, to address the challenge of sparse supervision, we construct more fine-grained process supervision signals by estimating relative advantages based on the tree structure.
Specifically, at every branching point of the tree, we back-propagate outcome rewards from the respective subtree leaves.
The differences across sibling branches serve as a preference-learning objective, providing process-level supervision signals between subtrees, where the subtree depth determines the granularity of the process signal.
Since our tree search strategy uses a random expansion, it inherently yields process signals of varying granularity, enabling the model to learn intermediate decision making.
This meticulous design leverages the tree structure to transform trajectory-level signals into process-level supervision.
Its reliance solely on outcome rewards without additional supervision highlights its scalability and plug-and-play nature.
Figure 2:
Comparison between chain-based and tree-based rollout at different levels.
Left
: Chain-based rollout.
Mid
: Tree search with nodes corresponding to tokens/sentence.
Right
(Ours): Tree search with nodes corresponding to complete agent step.
In our experiments, we evaluate Tree-GRPO on 11 datasets across single-hop and multi-hop knowledge-intensive tasks, along with hard web-agent tasks.
Compared to chain-based methods, our proposed tree-based method demonstrates consistent improvements across models of varying series and scales.
It is noteworthy that Tree-GRPO can successfully enable a base model to adopt a pre-defined multi-turn agent interaction paradigm without any supervised fine-tuning (SFT), despite operating under an extremely limited rollout budget (tokens/tool calls).
Based on Qwen2.5-3b, our Tree-GRPO achieves superior performance over the chain-based method while using only a quarter of the rollout budget.
Our contributions are summarized as follows:
•
We introduce a tree-based rollout strategy with nodes anchored at the agent step level in place of independent chain-based approaches for multi-turn agentic RL.
•
We propose group-relative advantage estimation in both intra-tree and inter-tree level, incorporating an implicit step-level preference learning objective with a relatively stable baseline estimate.
•
We provide theoretical and empirical evidence that Tree-GRPO outperforms chain-based methods in agentic RL, attaining higher performance under less rollout budgets.

## Method

Figure 3:
The overview of the Tree-GRPO training pipeline.
The rollout is conducted in a tree-search manner, where each node corresponds to a complete thought-action-observation step.
The group relative advantages are estimated at both intra-tree and inter-tree levels.
Tree-GRPO constructs step-level process supervision signals through a tree structure with a less rollout budget.
To achieve a more effective allocation of the rollout budget and address the sparse supervision challenges in multi-turn agentic RL, we propose employing tree-search-based sampling.
By sharing partial prefixes between rollouts, tree search method could obtain more rollouts under the same token/tool-call budget.
Based on the tree structure, we can further derive step-level process signals purely from outcome rewards, introducing an implicit step-level preference learning target into online RL.
Figure
3
presents an overview of our proposed Tree-GRPO.
In the following section, we will detail the implementation of agent tree search (§
3.1
), the construction of tree-structured group relative advantages (§
3.2
), and the analysis of step-level process signals (§
3.3
).
3.1
Tree Search for Agent Rollout
Tree-search methods such as Monte Carlo Tree Search (MCTS) have proven effective for constructing offline DPO datasets
(
Xie et al., 2024
;
Lai et al., 2024
)
and for test-time scaling
(
Yao et al., 2023
;
Xin et al., 2025a
)
, yet they are seldom used in online RL training.
The main obstacle is its reliance on multi-turn sequential rollouts, which are poorly suited for parallelized LLM inference engines.
This mismatch bottlenecks rollout throughput and severely limits online RL efficiency.
To address this, we adopt an initialize-then-expand approach, in which multiple chains are first initialized in parallel and nodes are then iteratively sampled for expansion.
Furthermore, the clear structured agent step-level process allows us to replace the token-level nodes with agent step-level nodes, meaning that each node in the tree represents a corresponding
(
τ
,
α
,
o
)
(\tau,\alpha,o)
tuple.
More formally, the overall tree-search sampling process is as follows:
1.
Initialization.
For each prompt
x
i
x_{i}
, we first generate
M
M
independent chain-based trajectories
Y
=
{
ℋ
i
∼
π
θ
(
⋅
|
x
i
)
}
M
Y=\{\mathcal{H}^{i}\sim\pi_{\theta}(\cdot|x_{i})\}^{M}
by policy model
π
θ
\pi_{\theta}
as the initialization for
M
M
trees
𝒯
\mathcal{T}
.
2.
Sampling.
Then we randomly sample
N
N
nodes
P
i
=
{
p
i
,
j
∈
𝒯
i
}
N
P_{i}=\{p_{i,j}\in\mathcal{T}_{i}\}^{N}
except the leaf node (agent answer) from each tree
𝒯
i
\mathcal{T}_{i}
for expansion.
3.
Expansion.
For each selected node
p
i
,
j
p_{i,j}
, we take the entire context from the root to that node
ℋ
<
t
i
=
{
p
i
,
j
root
,
…
,
p
i
,
j
father
,
p
i
,
j
}
\mathcal{H}_{<t}^{i}=\{p^{\text{root}}_{i,j},...,p^{\text{father}}_{i,j},p_{i,j}\}
and the original prompt
x
i
x_{i}
as the input, continue generating the remaining part of the response by
Y
new
=
{
ℋ
≥
t
i
∼
π
θ
(
⋅
|
x
i
,
ℋ
<
t
i
)
}
N
Y_{\text{new}}=\{\mathcal{H}_{\geq t}^{i}\sim\pi_{\theta}(\cdot|x_{i},\mathcal{H}_{<t}^{i})\}^{N}
, then insert it into the source tree as a new branch by
𝒯
i
←
𝒯
i
∪
Y
new
\mathcal{T}_{i}\leftarrow\mathcal{T}_{i}\cup Y_{\text{new}}
.
By iteratively repeating steps
2
and
3
L
L
times, this tree search process results in a total of
M
×
(
L
×
N
+
1
)
M\times(L\times N+1)
rollouts as final group size
G
G
for a single prompt.
These rollouts are evenly distributed across the
M
M
trees.
Let the expectation rollout budget (both in tokens and tool-calls) of a single agent trajectory be
B
B
.
For each single random tree expansion, the expected depth of the selected node is half of the maximum depth, and the corresponding expected cost is
B
2
\frac{B}{2}
.
This means we can obtain a larger number of agent rollouts for training using tree search under the same token/tool-call budget.
Specifically, the total expected budget for tree-search sampling is determined by:
𝔼
⁡
[
B
tree
]
=
M
⋅
B
+
L
⋅
N
⋅
B
/
2
.
\mathbb{E}[B_{\text{tree}}]=M\cdot B+L\cdot N\cdot B/2.
(4)
Under a fixed sampling budget, decreasing tree number
M
M
while increasing expansion number
N
,
L
N,L
can raise the number of rollouts, but it also narrows the exploration scope, as more trajectories share the same prefix.
In our experiments, different tree configurations exhibit varying effects.
3.2
Tree-based Group Relative Advantages
Beyond enabling more rollouts under the fixed budget, a more significant potential advantage of tree search lies in the process supervision signals naturally embedded within the tree structure.
Given a group of complete trajectory rollouts
{
ℋ
i
}
G
\{\mathcal{H}^{i}\}^{G}
based on each prompt, a naive way to apply group-based policy optimization for agent RL is to organize the rollouts into trajectory-level groups.
For each rollout, the reward
R
⁡
(
⋅
)
R(\cdot)
is only computed at the outcome, and thus the advantage estimation is also at the trajectory level.
This means that the entire multi-turn agent trajectory including multi-steps is assigned an identical credit as:
A
⁡
(
ℋ
)
=
A
⁡
(
{
(
τ
0
,
α
0
,
o
0
)
,
…
,
(
τ
T
,
α
T
,
o
T
)
}
)
=
A
⁡
(
{
τ
0
,
α
0
,
o
0
}
)
=
…
=
A
⁡
(
{
τ
T
,
α
T
,
o
T
}
)
.
A(\mathcal{H})=A(\{(\tau_{0},\alpha_{0},o_{0}),...,(\tau_{T},\alpha_{T},o_{T})\})=A(\{\tau_{0},\alpha_{0},o_{0}\})=...=A(\{\tau_{T},\alpha_{T},o_{T}\}).
(5)
Due to the coarse credit assignment, such sparse rewards severely affect the stability of RL training for long-horizon multi-turn agents.
Figure 4:
Comparison between chain-based and tree-based rollouts.
Tree-based credit.
Unlike independent chain-based rollouts, tree-structured rollouts with shared prefixes naturally embed process credit signals.
As shown in Figure
4
, at every branching point of the tree, the difference between the back-propagated outcome rewards from respective leaves naturally constitutes a preference-learning objective for the different subtrees.
Such a form of preference learning results in process signals of varying granularity modulated by subtree depth.
To achieve this form of tree-based credit assignment, we perform grouped advantage estimation within each tree
G
intra-tree
​
(
𝒯
i
)
G_{\text{intra-tree}}(\mathcal{T}_{i})
, serving as:
A
^
Intra/Inter-tree
​
(
ℋ
i
)
=
[
R
⁡
(
ℋ
i
)
−
mean
​
(
{
R
⁡
(
ℋ
j
)
}
j
G
Intra/Inter-tree
​
(
𝒯
i
)
)
]
/
std
​
(
{
R
⁡
(
ℋ
j
)
}
j
G
Intra/Inter-tree
​
(
𝒯
i
)
)
.
\hat{A}_{\text{Intra/Inter-tree}}(\mathcal{H}^{i})=\bigl[R(\mathcal{H}^{i})-\text{mean}(\{R(\mathcal{H}^{j})\}_{j}^{G_{\text{Intra/Inter-tree}}(\mathcal{T}_{i})})\bigr]/\text{std}(\{R(\mathcal{H}^{j})\}_{j}^{G_{\text{Intra/Inter-tree}}(\mathcal{T}_{i})}).
(6)
Although the intra-tree group relative advantage incorporates explicit preference objectives, the limited number of rollouts within each tree may lead to unreliable baseline estimation.
To better stabilize the RL training, we also group rollouts across inter-trees (rollouts from all trees) and combine the intra-tree and inter-tree group relative advantages to obtain the final advantage estimate as:
A
^
tree
​
(
ℋ
i
)
=
A
^
Intra-tree
​
(
ℋ
i
)
+
A
^
Inter-tree
​
(
ℋ
i
)
.
\hat{A}_{\text{tree}}(\mathcal{H}^{i})=\hat{A}_{\text{Intra-tree}}(\mathcal{H}^{i})+\hat{A}_{\text{Inter-tree}}(\mathcal{H}^{i}).
(7)
The final tree-based group relative policy optimization object is:
J
Tree-GRPO
​
(
θ
)
\displaystyle J_{\text{Tree-GRPO}}(\theta)
=
𝔼
x
∼
𝒟
,
ℋ
∼
tree-search
π
old
(
⋅
|
x
)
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
i
|
∑
t
=
1
|
ℋ
i
|
min
(
r
i
,
t
(
θ
)
A
^
tree
(
ℋ
i
)
,
\displaystyle=\mathbb{E}_{x\sim\mathcal{D},\mathcal{H}\stackrel{{\scriptstyle\text{tree-search}}}{{\sim}}\pi_{\text{old}}(\cdot|x)}\Biggl[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|\mathcal{H}^{i}|}\sum_{t=1}^{|\mathcal{H}^{i}|}\min\Bigl(r_{i,t}(\theta)\hat{A}_{\text{tree}}(\mathcal{H}^{i}),
(8)
clip
(
r
i
,
t
(
θ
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
A
^
tree
(
ℋ
i
)
)
−
β
𝔻
KL
(
π
θ
(
ℋ
|
x
)
∥
π
ref
(
ℋ
|
x
)
)
]
\displaystyle\operatorname{clip}(r_{i,t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{\text{tree}}(\mathcal{H}^{i})\Bigr)-\beta\mathbb{D}_{\text{KL}}\bigl(\pi_{\theta}(\mathcal{H}|x)\,\|\,\pi_{\text{ref}}(\mathcal{H}|x)\bigr)\Biggr]
where
π
ref
\pi_{\text{ref}}
and
π
old
\pi_{\text{old}}
represent the reference LLM and previous LLM, and
𝔻
KL
\mathbb{D}_{\text{KL}}
denotes the KL divergence.
The importance sampling ratio
r
i
,
t
​
(
θ
)
r_{i,t}(\theta)
is defined at the token level
t
t
.
The complete Tree-GRPO workflow is Algorithm
1
.
3.3
Implicit Step-level preference Learning
Leaving aside cost and scalability, a potential way to address the granularity of sparse supervision is to explicitly construct step-level DPO data with positive and negative pairs, thereby enabling preference optimization at each step.
In this section, to better understand Tree-GRPO in agentic RL, we establish that intra-tree GRPO admits the same gradient structure as step-level DPO, with the only difference at the weight term.
Assumption 3.1
(Binary Preference Setting)
For each intermediate tree node
(
x
,
ℋ
<
t
)
(x,\mathcal{H}_{<t})
, the subsequent trajectory in terms of reward falls into two categories, denoted as
ℋ
≥
t
win
\mathcal{H}^{\text{win}}_{\geq t}
and
ℋ
≥
t
loss
\mathcal{H}^{\text{loss}}_{\geq t}
, with associated rewards
{
1,0
}
.
The trajectory probabilities are defined as
p
θ
​
(
ℋ
≥
t
win
)
=
1
−
p
θ
​
(
ℋ
≥
t
loss
)
=
∏
τ
=
t
T
π
θ
​
(
ℋ
τ
win
|
x
,
ℋ
<
τ
)
.
p_{\theta}(\mathcal{H}^{\text{win}}_{\geq t})=1-p_{\theta}(\mathcal{H}^{\text{loss}}_{\geq t})=\prod_{\tau=t}^{T}\pi_{\theta}(\mathcal{H}_{\tau}^{\text{win}}|x,\mathcal{H}_{<\tau}).
(9)
Under this assumption, the step-level DPO objective can be expressed as optimizing the Bradley-Terry likelihood between the winning and losing outcomes by:
∇
θ
J
step-DPO
(
θ
)
=
𝔼
(
x
,
ℋ
<
t
,
ℋ
≥
t
win
,
ℋ
≥
t
loss
)
∼
𝒟
[
σ
\displaystyle\nabla_{\theta}J_{\text{step-DPO}}(\theta)\;=\;\mathbb{E}_{(x,\mathcal{H}_{<t},\mathcal{H}^{\text{win}}_{\geq t},\mathcal{H}^{\text{loss}}_{\geq t})\sim\mathcal{D}}\bigg[\sigma
(
β
​
log
⁡
p
θ
​
(
ℋ
≥
t
loss
)
−
β
​
log
⁡
p
θ
​
(
ℋ
≥
t
win
)
)
\displaystyle\left(\beta\log p_{\theta}\left(\mathcal{H}^{\text{loss}}_{\geq t}\right)-\beta\log p_{\theta}\left(\mathcal{H}^{\text{win}}_{\geq t}\right)\right)
(10)
⋅
(
∇
θ
log
p
θ
(
ℋ
win
≥
t
)
−
∇
θ
log
p
θ
(
ℋ
loss
≥
t
)
)
]
.
\displaystyle\cdot\left(\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{win}}_{\geq t}\right)-\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{loss}}_{\geq t}\right)\right)\bigg].
Correspondingly, the gradient of intra-tree GRPO can be derived into a combined form consisting of
ℋ
≥
t
win
\mathcal{H}^{\text{win}}_{\geq t}
and
ℋ
≥
t
loss
\mathcal{H}^{\text{loss}}_{\geq t}
as:
∇
θ
J
Intra-tree
​
(
θ
)
=
p
θ
​
(
ℋ
≥
t
win
)
⋅
p
θ
​
(
ℋ
≥
t
loss
)
⋅
[
∇
θ
​
log
​
p
θ
​
(
ℋ
≥
t
win
)
−
∇
θ
​
log
​
p
θ
​
(
ℋ
≥
t
loss
)
]
\nabla_{\theta}J_{\text{Intra-tree}}(\theta)\;=\;p_{\theta}(\mathcal{H}^{\text{win}}_{\geq t})\cdot p_{\theta}(\mathcal{H}^{\text{loss}}_{\geq t})\cdot[\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{win}}_{\geq t}\right)-\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{loss}}_{\geq t}\right)]
(11)
Proposition 3.1
(Structural Equivalence of Step-level DPO and Intra-tree GRPO)
Under Assumption
C.1
, both step-level DPO and intra-tree GRPO admit gradient estimators of the form
∇
θ
J
unified
​
(
θ
)
=
w
⏟
Weight
⋅
(
∇
θ
​
log
​
p
θ
​
(
ℋ
≥
t
win
)
−
∇
θ
​
log
​
p
θ
​
(
ℋ
≥
t
loss
)
)
⏟
Preference Advantage Gradient
,
\nabla_{\theta}J_{\text{unified}}(\theta)\;=\;\underbrace{w}_{\text{Weight}}\cdot\underbrace{\left(\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{win}}_{\geq t}\right)-\nabla_{\theta}\log p_{\theta}\left(\mathcal{H}^{\text{loss}}_{\geq t}\right)\right)}_{\text{Preference Advantage Gradient}},
(12)
where the only difference lies in the choice of the weight term
w
w
.
Proposition
C.1
indicates that intra-tree GRPO can be interpreted as implicitly performing step-level preference optimization, thereby inheriting the key property of step-level DPO while operating in an online rollout setting.
Detailed derivations are put in Appendix
C
.
