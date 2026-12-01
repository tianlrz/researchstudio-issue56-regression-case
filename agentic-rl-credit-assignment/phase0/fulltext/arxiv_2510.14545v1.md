# Agentic Entropy-Balanced Policy Optimization

paper_id: arxiv:2510.14545v1
tier: H
source_used: html_arxiv
warning: none

## Intro

The emergence of large language models (LLMs) have profoundly revolutionized a wide range of natural language reasoning tasks
(
OpenAI, 2024
;
Guo et al., 2025b
;
Team et al., 2025b
;
Yang et al., 2025b
;
Chen et al., 2025c
;
Zeng et al., 2025
;
Team et al., 2025a
;
Team et al., 2025c
)
. Despite their impressive capabilities, the static nature of their internal knowledge often leads LLMs to experience hallucinations and information staleness in knowledge-intensive scenarios
(
Zhang et al., 2023
)
. Retrieval-augmented generation (RAG) addresses these limitations by empowering LLMs to reason with retrieved relevant knowledge, thereby improving the reliability of generated answers
(
Guu et al., 2020
;
Lewis et al., 2020b
;
Tan et al., 2024a
;
Dong et al., 2024b
;
Li et al., 2024b
;
Jin et al., 2024
;
Dong et al., 2025c
)
. However, with the explosive growth of web information, the static RAG workflow limits effective interaction between LLMs and search engines, resulting in significant bottlenecks in open-domain web exploration. To overcome these challenges, a series of LLM-based web agents have emerged
(
Li et al., 2025a
;
Li et al., 2025d
;
Fang et al., 2025c
)
. These agents perform on-demand web searches during reasoning and strategically interact with external tool environments, achieving reliable, in-depth web information seeking
(
Jin et al., 2025b
;
Song et al., 2025b
;
Chen et al., 2025d
;
Li et al., 2025g
;
Guo et al., 2025a
;
Dong et al., 2024a
;
Zhou et al., 2025a
)
.
Figure 1
.
Performance overview of AEPO algorithm.
Figure 2
.
Two high-entropy challenges in agentic RL.
(1) High-Entropy Rollout Collapse
: Over-branching at high-entropy steps along specific paths, limiting exploration of other potential correct branches;
(2) High-Entropy Token Gradient Clipping:
Consistent clipping of high-entropy token gradients during policy updates hinders learning effective exploration behaviors.
To strive for efficient training of web agents, early implementations focus on distill tool-use trajectories from stronger models and guide weaker models through supervised fine-tuning (SFT)
(
Gou et al., 2024
;
Li et al., 2024a
;
Yu et al., 2024
;
Fang et al., 2025b
)
. However, relying solely on SFT struggles to discover autonomous and generalizable tool-use capability
(
Chu et al., 2025
)
. As large-scale reinforcement learning with verifiable rewards (RLVR) demonstrates the potential to unlock frontier LLM capabilities
(
Guo et al., 2025b
;
Team, 2024a
;
Team et al., 2025a
)
, several web-search agents adopt trajectory-level RL
(
Shao et al., 2024
;
Yu et al., 2025b
;
Zheng et al., 2025a
)
combined with carefully designed reward functions to elicit agentic reasoning in LLMs
(
Wu et al., 2025a
;
Dong et al., 2025a
)
. While effective to some extent, this line of work consistently overlooks the multi-turn interactive nature between LLMs and tool environments
(
Zhang et al., 2025a
)
, making it difficult to discover step-level tool-use behaviors during RL training.
To mitigate this limitation, recent efforts in agentic RL have shown that web agents often display high entropy in their output tokens due to uncertainty about the external tool-call results
(
Dong et al., 2025b
)
. Drawing on this finding, they introduce a tree-structured rollout method that adaptively branches at high-entropy tool-call steps, effectively broadening sampling diversity and coverage
(
Feng et al., 2025b
;
Ji et al., 2025
;
Liu et al., 2025a
;
Li et al., 2025b
)
.
Although these entropy-driven agentic RL algorithms stimulate exploration of latent tool-use behaviors, such high-entropy signals further pose two extra challenges for web agent training:
(1)
High-entropy Rollput Collapse:
During the rollout phase, high-entropy tool-call steps often occur consecutively, leading the LLM to over-branch along a single trajectory under high-entropy guidance. This situation depletes the branching budget for other trajectories at high-entropy steps, ultimately limiting the diversity and scope of rollout sampling (see Figure
2
(left)).
(2)
High-entropy Token Gradient Clipping:
The tree-structured rollout strategy encourages LLMs to explore step-level tool-use behaviors, thus preserving valuable high-entropy tokens. However, vanilla RL algorithms aggressively clip high-entropy token’s gradient during policy update phase, leading to the premature termination of the LLM’s exploration (see Figure
2
(right)).
Consequently, efficiently balancing entropy in agentic RL remains a fundamental challenge in the pursuit of generalized agent training.
To address these challenges, we propose
Agentic Entropy-Balanced Policy Optimization (AEPO)
, an entropy-balanced agentic RL algorithm designed for training multi-turn web agents. Unlike traditional entropy-driven RL approaches
(
Li et al., 2025c
;
Dong et al., 2025b
)
, AEPO focuses on balancing and rationalizing rollout branching and policy updates under the guidance of high-entropy tool calls, thereby achieving more stable RL training. Specifically, we pioneer the quantification of two inherent entropy-driven challenges on agentic RL.
Building on these insights, AEPO introduces two key algorithmic optimizations:
(1) Dynamic Entropy-balanced Rollout Mechanism:
To mitigate
“High-entropy Rollout Collapse”
issue, AEPO initially proposes the entropy pre-monitoring to adaptively allocate global and branch sampling budget, ensuring balanced exploration across the tree-structured rollout. Moreover, it incorporates a branch penalty strategy for consecutive high-entropy tool-call steps to effectively address over-branching issues in specific chains.
(2) Entropy-Balanced Policy Optimization:
Draw inspiration from recent clipping-optimized works
(
Su et al., 2025a
;
Chen et al., 2025c
)
, we intuitively integrate a
stop-gradient
operation into the high-entropy clipping term during policy updates to tackle the
“High-Entropy Token Gradient Clipping”
. This preserves and properly rescales gradients of high-entropy tokens during backpropagation while leaving the forward pass unchanged. Furthermore, AEPO proposes entropy-aware advantage estimation, integrating entropy advantage into vanilla advantage estimation, enabling the model to prioritize learning on high-uncertainty tokens.
We conduct comprehensive evaluations across 14 datasets covering deep information seeking, knowledge-intensive reasoning, and computational reasoning. As shown in Figure
1
, the results show that AEPO consistently outperforms mainstream RL algorithms in generalized reasoning tasks. Remarkably, with only
1
​
k
1k
RL training samples, Qwen3-14B with AEPO achieves impressive results:
47.6% on GAIA, 11.2% on HLE and 43.0% on WebWalkerQA for Pass@1; and 65.0% on GAIA, 26.0% on Humanity’s Last Exam and 70.0% on WebWalkerQA for Pass@5.
Further analysis confirms that AEPO effectively broadens sampling diversity during rollouts while maintaining high and stable policy entropy throughout RL training, providing a promising solution for developing general web agents.
In summary, the key contributions are as follows:
•
We systematically reveal two entropy-driven issues inherent to agentic RL:
“High-Entropy Rollout Collapse”
and
“High-Entropy Token Gradient Clipping”
. Through preliminary experiments, we quantify their impact on multi-turn web-agent training, offering empirical evidence for further research into entropy balancing.
•
We propose a
Dynamic Entropy-Balanced Rollout mechanism
, which adaptively allocates rollout sampling budgets via entropy pre-monitoring, while imposing a branch penalty on consecutive high-entropy steps to prevent over-branching issues.
•
We introduce
Entropy-Balanced Policy Optimization
, which intuitively integrates a
stop-gradient
operation into the high-entropy clipping term to preserve and rescale gradients on high-entropy tokens, while incorporating entropy-aware advantage estimation to prioritize learning on high-uncertainty tokens.
•
Experiments on 14 challenging benchmarks demonstrate that AEPO consistently outperforms mainstream RL algorithms in web agent training. Quantitative analyses across dimensions such as
Pass@k sampling
,
rollout diversity
,
tool-call efficiency
and
entropy dynamics
verify AEPO’s strong scalability and stability, offering valuable insights for developing general web agents.
Figure 3
.
Quantitative statistics of two entropy-based challenges in web agent RL training.

## Method

This section introduces Agentic Entropy-Balanced Policy Optimization (AEPO), an agentic RL algorithm proposed to balance entropy during both the rollout and policy update phases. As shown in Figure
4
, AEPO comprises two core components:
(1)
Dynamic Entropy-Balanced Rollout:
To mitigate the
“High-Entropy Rollout Collapse”
identified in pilot experiments (§
2.2
), we adaptively allocate the sampling budget between global and branch sampling via entropy pre-monitoring (§
3.1.1
), and penalize consecutive high-entropy tool-call steps during rollout to avoid over-branching (§
3.1.2
).
(2)
Entropy-Balanced Policy Optimization:
To further address
“High-Entropy Token Gradient Clipping”
, we insert a stop-gradient operation into the clipping term to preserve and properly rescale gradients on high-entropy tokens (§
3.2.1
), while incorporating entropy-aware advantage estimation to prioritize learning on high-uncertainty tokens (§
3.2.2
).
Below, we will we delve into the specifics of our approach.
3.1.
Dynamic Entropy-Balanced Rollout
In this section, we address the
“High-Entropy Rollout Collapse”
by naturally breaking it down into two sub-goals: (1) Providing more reasonable resource allocation for global and branch sampling; (2) Penalizing continuous high-entropy branch sampling within single trajectories. Consequently, we propose the following two algorithmic solutions.
3.1.1.
Entropy Pre-Monitoring.
Traditional tree-based rollout empirically allocate resources for global and branch exploration without theoretical support
(
Li et al., 2025c
;
Dong et al., 2025b
;
Yang et al., 2025a
;
Ji et al., 2025
)
. Inspired by information bottleneck theory
(
Tishby et al., 2000
)
, we advocate the allocation of global and partial branching exploration resources from the perspective of maximizing information gain. Specifically, given a total rollout sampling budget of
k
k
, which includes
m
m
global samples and
k
−
m
k-m
high-entropy partial branch samples, we simply model the sampling information gain
I
Gain
I_{\text{Gain}}
per rollout step as:
(3)
I
Gain
=
m
⋅
I
root
⏟
Gloabal
+
(
k
−
m
)
⋅
⏟
Partial
​
I
tool
.
\small I_{\text{Gain}}\ =\ \underbrace{m\cdot I_{\text{root}}}_{\text{Gloabal}}+\underbrace{(k-m)\cdot}_{\text{Partial}}I_{\text{tool}}.
Here,
I
root
I_{\text{root}}
and
I
tool
I_{\text{tool}}
represent the information gain from the input question and external tool-call result. In the autoregressive decoding process of a language model, the information gain of the question is typically measured by the token entropy decoded by the model, with informative questions generally leading to greater uncertainty
(
Zhu et al., 2024
;
Chen et al., 2025b
)
. Therefore, we derive the following positive correlation:
(4)
I
Gain
∝
m
⋅
H
root
⏟
Gloabal
+
(
k
−
m
)
⋅
H
tool
avg
⏟
Partial
,
where
​
H
tool
avg
=
1
N
​
∑
i
=
1
N
H
tool
i
,
\small I_{\text{Gain}}\propto\ \underbrace{m\cdot H_{\text{root}}}_{\text{Gloabal}}+\underbrace{(k-m)\cdot H_{\text{tool}}^{\text{avg}}}_{\text{Partial}},\ \text{ where }H_{\text{tool}}^{\text{avg}}=\frac{1}{N}\sum_{i=1}^{N}H_{\text{tool}}^{i},
where
H
root
H_{\text{root}}
and
H
tool
i
H_{\text{tool}}^{i}
represent the entropy of the question and the entropy introduced by the
i
i
-th tool call, respectively. Based on the formula, we reveal that:
(1)
When
H
root
−
H
tool
a
​
v
​
g
>
0
H_{\text{root}}-H_{\text{tool}}^{avg}>0
, the uncertainty from the initial question surpasses that from the subsequent tools. In this case, we should increase
m
m
to enhance global exploration, thereby boosting the information gain
I
Gain
I_{\text{Gain}}
.
(2)
Conversely, when
H
root
−
H
tool
a
​
v
​
g
<
0
H_{\text{root}}-H_{\text{tool}}^{avg}<0
,
m
m
should be decreased to allocate more budget to branch exploration via tool calls.
Based on the above theoretical analysis, we propose the entropy pre-monitoring phase. As shown in Figure
4
(a), we first allow the LLM to generate a complete tool-integrated trajectory for the input
q
q
. Following ARPO’s entropy calculation
(
Dong et al., 2025b
)
, we compute the question and tool average entropies for each trajectory according to Equation (
4
), forming the entropy matrices
H
root
H_{\text{root}}
and
H
tool
a
​
v
​
g
∈
ℝ
1
×
k
H_{\text{tool}}^{avg}\in\mathbb{R}^{1\times k}
. Subsequently, by comparing the
H
root
H_{\text{root}}
and
H
tool
H_{\text{tool}}
, we dynamically determine the global sampling count
m
m
as:
(5)
m
=
k
⋅
σ
⁡
(
β
⋅
(
H
root
−
H
tool
a
​
v
​
g
)
)
,
\small m=k\cdot\sigma\left(\beta\cdot(H_{\text{root}}-H_{\text{tool}}^{avg})\right),
where
σ
⁡
(
x
)
\sigma(x)
is the sigmoid function, and
β
\beta
controls sensitivity. The value of
m
m
is positively correlated with the entropy gap between the question and the tools. As a result, AEPO dynamically allocates rollout sampling resources, thereby enabling efficient sampling.
3.1.2.
Entropy-Balanced Adaptive Rollout.
After entropy pre-monitoring, we introduce the main entropy-balanced adaptive rollout phase to penalize consecutive high-entropy branch sampling, which comprises three core steps:
(1)
Entropy Variation Monitoring
: Following resource allocation from the pre-monitoring phase, the LLM generates
m
m
global trajectory-level samples for the query
q
q
, recording the initial entropy matrix
H
root
H_{\text{root}}
for each trajectory. After each tool-call step
t
t
, the real-time entropy of the model’s output is continuously monitored and represented as a step-level entropy matrix
H
t
∈
ℝ
1
×
k
H_{t}\in\mathbb{R}^{1\times k}
. The standardized entropy variation relative to the initial entropy is then computed as
Δ
​
H
t
=
Normalize
​
(
H
t
−
H
root
)
\Delta H_{t}=\text{Normalize}(H_{t}-H_{\text{root}})
, where the normalization involves dividing the sum of all values in
Δ
​
H
\Delta H
by the vocabulary size
V
V
.
(2)
Entropy-Balanced Beaming
: Unlike traditional entropy-guided branch sampling
(
Dong et al., 2025b
;
Zheng et al., 2025c
)
, AEPO promotes adaptive exploration that showcases beneficial entropy changes in tool-call steps while also constraining consecutive high-entropy branch sampling in specific chains. As shown in Figure
4
(b), we introduce a consecutive branch penalty strategy. Given a tool-call step
t
t
, the number of consecutive high-entropy branches
l
l
prior to step
t
t
for each chain is tracked, then defining the branch sampling probability at step
t
t
as follows:
(6)
P
t
=
(
α
+
γ
⋅
Δ
​
H
t
)
​
(
1
−
P
^
​
(
l
)
)
,
\small P_{t}=(\alpha+\gamma\cdot\Delta H_{t})(1-\hat{P}(l)),
where
α
\alpha
is the base sampling probability and
γ
\gamma
is the entropy stabilization factor.
P
^
​
(
l
)
\hat{P}(l)
is a linear function related to
l
l
.
P
t
P_{t}
decreases as the number of consecutive branching steps
l
l
increases, implementing a consecutive branching penalty.
This design makes the tree-structured rollout sampling more diverse, allowing for a more comprehensive coverage of the problem-solving space.
We then define the rollout branching action at step
t
t
as:
(7)
Action
​
(
P
t
)
=
{
Branch
​
(
Z
)
,
if
​
P
t
>
τ
,
Continue
,
otherwise
.
\text{Action}(P_{t})=\begin{cases}\text{Branch}(Z),&\text{if }P_{t}>\tau,\\
\text{Continue},&\text{otherwise}.\end{cases}
When
P
t
P_{t}
exceeds the predetermined threshold
τ
\tau
,
Branch
​
(
Z
)
\text{Branch}(Z)
is initiated, creating
Z
Z
partial braching reasoning paths from the current node; otherwise, the current trajectory continues.
(3)
Termination Conditions:
Finally, our iterative rollout process terminates when one of the following conditions is met: (a) If the total number of branch paths
Z
∗
Z^{*}
reaches the partial sampling budget
k
−
m
k-m
, branching stops and sampling continues until the final answer is generated; (b) If all paths terminate before reaching
k
−
m
k-m
, then
k
−
m
−
Z
∗
k-m-Z^{*}
additional trajectory-level samples are added to satisfy condition (a).
Through the dynamic entropy-balanced rollout, AEPO ensures the diversity of sampling branches while adaptively allocating exploration resources, thus addressing the
"High-entropy Rollout Collapse"
issue. The algorithm of dynamic entropy-balanced rollout is detailed in Algorithm
1
.
3.2.
Entropy-Balanced Policy Optimization
AEPO preserves a considerable number of exploratory tokens via entropy-balanced rollouts, presenting a challenge in effectively updating these tokens’ gradients. This section aims to improve targeted learning for these tokens by implementing the following designs:
3.2.1.
Entropy Clipping-Balanced Mechanism.
Unlike traditional methods that entirely discard gradients outside the clipping range
(
Shao et al., 2024
;
Dong et al., 2025b
)
, AEPO introduces an innovative high-entropy clipping-balanced mechanism. The core idea is to retain high-entropy gradients that exceed the clipping interval, allowing the model to learn valuable exploratory token signals.
Motivated by GPPO
(
Su et al., 2025a
)
, we integrate a
stop-gradient
operation into the high-entropy clipping term of the policy update phrase, decoupling forward and backward propagation. Our mechanism ensures that forward propagation remains unchanged, while protecting the gradient backward of high-entropy tokens from clipping constraints.
For instance, in GRPO
(
Shao et al., 2024
)
, given an input question
x
x
and a policy model
y
y
, GRPO enables the reference policy
π
ref
\pi_{\text{ref}}
to generate a group of
G
G
outputs
{
y
1
,
y
2
,
…
,
y
G
}
\{y_{1},y_{2},\ldots,y_{G}\}
and optimizes the policy by maximizing:
(8)
ℒ
=
𝔼
x
∼
𝒟
​
[
1
∑
j
=
1
G
T
j
​
∑
j
=
1
G
∑
t
=
1
T
j
min
⁡
(
δ
​
A
~
(
t
)
,
clip
⁡
(
δ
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
sg
⁡
(
δ
)
​
δ
)
​
A
~
(
t
)
)
]
,
\small\mathcal{L}=\mathbb{E}_{x\sim\mathcal{D}}\left[\frac{1}{\sum_{j=1}^{G}T_{j}}\sum_{j=1}^{G}\sum_{t=1}^{T_{j}}\min\left(\delta\tilde{A}^{(t)},\operatorname{clip}\left(\delta,1-\epsilon_{l},\frac{1+\epsilon_{h}}{\operatorname{sg}(\delta)}\delta\right)\tilde{A}^{(t)}\right)\right],
where
δ
=
r
t
(
j
)
​
(
θ
)
\delta=r_{t}^{(j)}(\theta)
represents the importance sampling ratio, and
s
​
g
​
(
⋅
)
sg(\cdot)
denotes the
stop-gradient
operation. It is noteworthy that
the value of the term
δ
⋅
s
​
g
​
(
δ
)
\delta\cdot sg(\delta)
always equals 1, ensuring that AEPO’s forward computation remains unchanged
. For the backpropagation, AEPO’s gradient update process is formulated as:
(9)
∇
θ
ℒ
=
𝔼
x
∼
𝒟
​
[
1
∑
j
=
1
G
T
j
​
∑
j
=
1
G
∑
t
=
1
T
j
ℱ
j
,
t
​
(
θ
)
⋅
ϕ
θ
​
(
a
j
,
t
,
s
j
,
t
)
⋅
A
~
(
t
)
]
,
where
​
ℱ
j
,
t
​
(
θ
)
=
{
1
+
ϵ
h
,
if
​
δ
>
1
+
ϵ
h
​
and
​
A
~
(
t
)
>
0
,
0
,
if
​
δ
<
1
−
ϵ
h
​
and
​
A
~
(
t
)
<
0
,
δ
,
otherwise
.
\small\begin{array}[]{c}\nabla_{\theta}\mathcal{L}=\mathbb{E}_{x\sim\mathcal{D}}\left[\frac{1}{\sum_{j=1}^{G}T_{j}}\sum_{j=1}^{G}\sum_{t=1}^{T_{j}}\mathcal{F}_{j,t}(\theta)\cdot\phi_{\theta}\left(a_{j,t},s_{j,t}\right)\cdot\tilde{A}^{(t)}\right],\\
\\
\text{ where }\mathcal{F}_{j,t}(\theta)=\left\{\begin{array}[]{ll}1+\epsilon_{h},&\text{ if }\delta>1+\epsilon_{h}\text{ and }\tilde{A}^{(t)}>0,\\
0,&\text{ if }\delta<1-\epsilon_{h}\text{ and }\tilde{A}^{(t)}<0,\\
\delta,&\text{ otherwise }.\end{array}\right.\end{array}
During backpropagation, the gradient of a high-entropy token is retained and appropriately rescaled to
1
+
ϵ
h
1+\epsilon_{h}
only when
δ
>
1
+
ϵ
h
\delta>1+\epsilon_{h}
and
A
~
(
t
)
>
0
\tilde{A}^{(t)}>0
. In other cases, the gradient update rule aligns with vanilla clipping mechanism of GRPO. This controlled rescaling ensures that the model learns a balanced exploratory behavior without completely ignoring high-entropy tokens. To more clearly articulate the theoretical aspects of AEPO compared to clipping-optimized RL methods
(
Chen et al., 2025c
;
Su et al., 2025b
)
, we discuss their differences in Appendix
B
2
2
2
For detailed proof of the gradient form of AEPO, please refer to Appendix
A
.
Algorithm 1
Dynamic Entropy-Balanced Rollout
0:
Reasoning model
π
θ
\pi_{\theta}
, external tools
T
T
,
total rollout size
k
k
, entropy sensitivity
β
\beta
, branch penalty slope
γ
\gamma
1:
Input:
Dataset
D
D
2:
Initialize reference model:
π
θ
old
←
π
θ
\pi_{\theta}^{\text{old}}\leftarrow\pi_{\theta}
3:
for
i
=
1
i=1
to
𝒞
\mathcal{C}
do
4:
Sample mini-batch
D
b
⊂
D
D_{b}\subset D
5:
for
each query
q
∈
D
b
q\in D_{b}
do
6:
// Entropy Pre-Monitoring
7:
Generate 1 complete trajectory
r
r
to obtain
H
root
H_{\text{root}}
and
H
tool
avg
H_{\text{tool}}^{\text{avg}}
8:
Global rollout size
m
←
k
⋅
σ
⁡
(
β
⁡
(
H
root
−
H
tool
avg
)
)
m\leftarrow k\cdot\sigma\!\bigl(\beta(H_{\text{root}}-H_{\text{tool}}^{\text{avg}})\bigr)
9:
Branch rollout size
b
←
k
−
m
b\leftarrow k-m
10:
// Entropy-Balanced Adaptive Rollout
11:
Initialize rollout pool
𝒫
←
∅
\mathcal{P}\leftarrow\varnothing
12:
Consecutive-high-entropy counter
l
←
0
l\leftarrow 0
13:
while
|
𝒫
|
<
m
|\mathcal{P}|<m
do
14:
Sample trajectory
r
r
; add to
𝒫
\mathcal{P}
15:
end
while
16:
while
b
>
0
b>0
and
∃
r
j
∈
𝒫
\exists\,r_{j}\in\mathcal{P}
not terminated
do
17:
// (1) Entropy Variation Monitoring
18:
Select a trajectory
r
∈
𝒫
r\in\mathcal{P}
at tool-call step
t
t
19:
Δ
​
H
t
←
Normalize
​
(
H
t
−
H
initial
)
\Delta H_{t}\leftarrow\text{Normalize}(H_{t}-H_{\text{initial}})
20:
// (2) Entropy-Balanced Beaming
21:
Consecutive penalty
P
^
​
(
l
)
←
γ
⋅
l
\hat{P}(l)\leftarrow\gamma\cdot l
22:
Branch probability
P
t
←
(
α
+
β
​
Δ
​
H
t
)
​
(
1
−
P
^
​
(
l
)
)
P_{t}\leftarrow(\alpha+\beta\Delta H_{t})(1-\hat{P}(l))
23:
// (3) Termination Conditions
24:
if
P
t
>
τ
P_{t}>\tau
then
25:
Branch
Z
Z
sub-trajectories;
b
←
b
−
Z
b\leftarrow b-Z
26:
else
27:
l
←
l
+
1
l\leftarrow l+1
if
Δ
​
H
t
>
0
\Delta H_{t}>0
28:
end
if
29:
end
while
30:
if
b
>
0
b>0
then
31:
Sample
b
b
additional trajectories and add to
𝒫
\mathcal{P}
32:
end
if
33:
end
for
34:
end
for
35:
Output:
rollout trajectory set
𝒫
\mathcal{P}
3.2.2.
Entropy-aware Advantage Estimation.
Owing to the clipping-balanced mechanism, we retain the gradients of high-entropy tokens. However, a challenge arises in training the model to better distinguish between exploratory and non-exploratory tokens. Traditional outcome-based RL algorithms assign the same advantage to all tokens in a sequence based on the answer correctness, neglecting the model’s confidence levels across different tokens
(
Shao et al., 2024
;
Hu, 2025
)
.
To this end, we propose an
entropy-aware advantage estimation
that incorporates token entropy calculation into advantage shaping. This approach allows the model to assign greater rewards to exploratory tokens that are correct but exhibit high uncertainty. A natural way is to calculate an accuracy-based advantage while integrating an entropy-based advantage term, defined as follows:
(10)
A
~
Acc
(
t
)
=
r
t
−
mean
⁡
(
{
R
i
}
i
=
1
G
)
std
⁡
(
{
R
i
}
i
=
1
G
)
,
A
~
Δ
​
H
(
t
)
=
H
t
−
mean
⁡
(
{
H
t
}
t
=
1
T
)
std
⁡
(
{
H
t
}
t
=
1
T
)
,
\small\tilde{A}^{(t)}_{\text{Acc}}=\frac{r_{t}-\operatorname{mean}\left(\left\{R_{i}\right\}_{i=1}^{G}\right)}{\operatorname{std}\left(\left\{R_{i}\right\}_{i=1}^{G}\right)},\ \ \tilde{A}^{(t)}_{\Delta H}=\frac{H_{t}-\operatorname{mean}\left(\left\{H_{t}\right\}_{t=1}^{T}\right)}{\operatorname{std}\left(\left\{H_{t}\right\}_{t=1}^{T}\right)},
where
H
t
H_{t}
represents the
t
t
-th token entropy, and
T
T
is the total number of tokens across all trajectories in the group. . We estimate the entropy advantage for each token based on the average token entropy within the same trajectory. Furthermore, we treat the entropy advantage as a regularization term in the advantage estimation to reshape
A
acc
A_{\text{acc}}
as:
(11)
A
~
(
t
)
=
A
~
Acc
(
t
)
∗
(
1
+
a
⋅
A
~
Δ
​
H
(
t
)
)
.
\small\tilde{A}^{(t)}=\tilde{A}^{(t)}_{\text{Acc}}*\left(1+a\cdot\tilde{A}^{(t)}_{\Delta H}\right).
This step is computed before the policy update. Notably, our entropy-aware advantage estimation can be seamlessly integrates with existing agentic RL algorithms to further enhance the model’s emphasis on learning exploratory tokens during training. The full algorithm of AEPO is detailed in Algorithm
2
.
Table 1.
Overall performance on deep information seeking tasks. The best results are indicated in
bold
, and the second-best results are
underlined
. Results from larger or closed-source models are presented in
gray
for reference.
Method
General AI Assistant
WebWalkerQA
Humanity’s Last Exam
XBench-DR
FRAMES
Lv.1
Lv.2
Lv.3
Avg.
Easy
Med.
Hard
Avg.
NS
CE
SF
Avg.
Avg.
Avg.
Direct Reasoning (>=32B)
Qwen3-32B-thinking
26.2
12.1
0
14.9
6.9
1.1
2.9
3.1
14.6
9.8
8.4
12.6
14.0
26.0
DeepSeek-R1-32B
21.5
13.6
0.0
14.2
7.5
1.4
4.2
3.8
6.6
5.1
6.5
6.4
10.0
23.8
QwQ-32B
30.9
6.5
5.2
18.9
7.5
2.1
4.6
4.3
11.5
7.3
5.2
9.6
10.7
28.8
GPT-4o
23.1
15.4
8.3
17.5
6.7
6.0
4.2
5.5
2.7
1.2
3.2
2.6
18.0
44.6
DeepSeek-R1-671B
40.5
21.2
5.2
25.2
5.0
11.8
11.3
10.0
8.5
8.1
9.3
8.6
32.7
45.6
o1-preview
†
-
-
-
-
11.9
10.4
7.9
9.9
12.9
8.1
6.6
11.1
-
-
Single-Enhanced Method (Qwen3-8B)
Vanilla RAG
28.2
15.4
16.7
20.4
8.9
10.7
9.9
10.0
5.1
1.6
12.9
5.8
8.0
18.8
Search-o1
35.9
15.4
0.0
21.4
6.7
15.5
9.7
11.5
7.6
2.7
5.3
6.4
10.0
19.2
WebThinker
43.6
11.5
0.0
22.3
6.7
13.1
16.9
13.0
7.3
4.0
6.3
6.6
13.0
21.4
ReAct
35.9
17.3
8.3
23.3
8.9
16.7
18.3
15.5
4.2
4.0
6.3
4.6
16.0
21.1
RL-based Method (Qwen3-8B)
Qwen3-8B
28.1
15.4
16.7
20.4
0.0
2.4
2.8
2.0
3.9
2.7
8.4
4.6
9.0
19.0
+ GRPO
48.7
25.0
8.3
32.0
28.9
32.1
28.2
30.0
7.9
4.0
10.5
7.8
20.0
46.2
+ ARPO
53.9
32.7
16.7
38.8
31.1
35.7
28.2
32.0
7.3
6.7
15.8
8.8
25.0
47.8
+ AEPO (Ours)
61.5
42.3
8.3
45.6
40.0
39.3
35.2
38.0
12.1
5.3
11.6
11.0
28.0
50.2
Single-Enhanced Method (Qwen3-14B)
Vanilla RAG
38.5
19.2
8.3
25.2
17.8
13.1
11.3
13.5
5.5
6.3
9.4
6.0
15.0
31.4
Search-o1
48.7
23.1
0.0
30.1
11.1
21.4
16.9
17.5
6.4
4.0
10.5
6.8
21.0
39.8
WebThinker
48.7
26.9
8.3
33.0
13.3
23.8
18.3
19.5
7.0
4.0
9.5
7.0
23.0
40.8
ReAct
48.7
25.0
8.3
32.0
11.1
20.2
12.7
15.5
5.8
5.3
10.5
6.6
20.0
37.6
RL-based Method (Qwen3-14B)
Qwen3-14B
33.3
13.5
0.0
19.4
6.7
2.4
4.2
4.0
5.5
6.7
11.6
6.8
14.0
23.8
+ GRPO
51.3
34.6
0.0
36.9
35.6
42.9
35.2
38.5
7.9
6.7
12.6
8.6
27.0
54.6
+ ARPO
56.4
40.4
16.7
43.7
40.0
44.1
36.6
40.5
10.3
10.7
13.7
10.0
32.0
55.4
+ AEPO (Ours)
61.5
44.2
16.7
47.6
40.0
50.0
40.9
44.5
10.6
14.7
10.5
11.2
35.0
58.8
Figure 5.
The comparison analysis of Qwen3-14B using ARPO and AEPO across Pass@1 to Pass@5 metrics.
