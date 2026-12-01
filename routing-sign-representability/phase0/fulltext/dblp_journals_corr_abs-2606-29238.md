# On the Policy Gradient Foundations of Group Relative Policy Optimization: Credit Assignment, Gradient Sparsity, and Rank Collapse

paper_id: dblp:journals/corr/abs-2606-29238
tier: A
source_used: html_arxiv
warning: none

## Intro

Policy gradient methods have become central to post-training of large language models, both for aligning with human preferences
Ouyang et al. (2022)
and for improving reasoning capabilities
DeepSeek-AI (2025)
;
Shao et al. (2024)
. The standard approach uses Proximal Policy Optimization (PPO)
Schulman et al. (2017)
, which requires a learned value function (critic) to estimate advantages doubling memory and compute footprint.
Group Relative Policy Optimization (GRPO)
Shao et al. (2024)
offers an elegant alternative for each prompt, sample
R
R
completions, compute their rewards, and use the group mean as the baseline. This eliminates the critic entirely. GRPO has been successfully deployed in DeepSeek-R1
DeepSeek-AI (2025)
and other systems, but its theoretical properties-particularly around
credit assignment
and its links to Policy Gradient Methods remain poorly understood.
In this paper, we show that the GRPO gradient is fundamentally a policy gradient estimator, and derive it step by step from the policy gradient theorem. By making explicit the assumptions under which GRPO is formulated—output-only reward and a group-mean baseline—we reveal a structural consequence:
GRPO assigns identical credit to every token in a sequence
. This uniform credit assignment is not merely a simplification but a fundamental property that shapes the gradient’s spectral characteristics.
Contributions.
1.
We derive GRPO as a special case of the REINFORCE estimator with a group-mean baseline, making all approximations explicit (
Section
2
).
2.
We prove that output-only reward induces a
uniform credit assignment
where every token receives the same advantage, and characterize the resulting gradient sparsity (
Section
3
).
3.
We empirically demonstrate that the GRPO gradient matrix collapses to an effective rank
≈
2
\approx 2
independent of group size
R
R
, and formalize how the zero-sum constraint drives this behavior.
4.
We validate our theory empirically: SVD analysis of GRPO gradients on Nemotron-4B/GSM8K confirms effective rank
≈
2
\approx 2
for
R
∈
{
2
,
4
,
8
}
R\in\{2,4,8\}
(
Section
7
).
5.
We also explain multi turn limitations of GRPO.
Scope.
We focus on the policy gradient core of GRPO the advantage estimator and gradient structure deliberately setting aside clipping and KL regularization, which affect the optimization step but not the gradient signal’s fundamental properties.

## Method

We derive GRPO from first principles, following the chain: value functions
→
\to
policy gradient theorem
→
\to
REINFORCE with baseline
→
\to
advantage estimation
→
\to
GRPO.
2.1
MDP Formulation for Text Generation
We model autoregressive generation as an episodic MDP
ℳ
=
(
𝒮
,
𝒜
,
P
,
r
,
ρ
0
)
\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\rho_{0})
. A state
s
t
s_{t}
is the concatenation of the prompt and tokens generated so far. An action
a
t
∈
𝒜
a_{t}\in\mathcal{A}
(the vocabulary) appends a token. The transition
P
P
is deterministic (concatenation). The initial distribution
ρ
0
\rho_{0}
is the prompt distribution.
Definition 2.1
(Value Functions)
.
For policy
π
θ
\pi_{\theta}
with parameters
θ
∈
ℝ
d
\theta\in\mathbb{R}^{d}
:
v
π
​
(
s
)
\displaystyle v^{\pi}(s)
=
𝔼
π
​
[
G
t
∣
S
t
=
s
]
,
G
t
=
∑
k
=
0
T
−
t
−
1
γ
k
​
r
t
+
k
+
1
,
\displaystyle=\mathbb{E}_{\pi}[G_{t}\mid S_{t}=s],\quad G_{t}=\sum_{k=0}^{T-t-1}\gamma^{k}r_{t+k+1},
(1)
q
π
​
(
s
,
a
)
\displaystyle q^{\pi}(s,a)
=
𝔼
π
[
G
t
∣
S
t
=
s
,
A
t
=
a
]
,
\displaystyle=\mathbb{E}_{\pi}[G_{t}\mid S_{t}=s,A_{t}=a],
(2)
A
π
​
(
s
,
a
)
\displaystyle A^{\pi}(s,a)
=
q
π
​
(
s
,
a
)
−
v
π
​
(
s
)
.
\displaystyle=q^{\pi}(s,a)-v^{\pi}(s).
(3)
2.2
Policy Gradient Theorem
The objective
J
⁡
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
G
0
]
J(\theta)=\mathbb{E}_{\tau\sim\pi_{\theta}}[G_{0}]
has gradient
Sutton et al. (1999)
:
∇
θ
J
​
(
θ
)
=
𝔼
π
θ
​
[
∑
t
=
0
T
−
1
γ
t
​
q
π
θ
​
(
S
t
,
A
t
)
​
∇
θ
​
log
⁡
π
θ
​
(
A
t
∣
S
t
)
]
.
\nabla_{\theta}J(\theta)=\mathbb{E}_{\pi_{\theta}}\left[\sum_{t=0}^{T-1}\gamma^{t}q^{\pi_{\theta}}(S_{t},A_{t})\nabla_{\theta}\log\pi_{\theta}(A_{t}\mid S_{t})\right].
(4)
2.3
The REINFORCE Estimator
The REINFORCE algorithm
Williams (1992)
estimates the policy gradient by replacing the expected return with a single Monte Carlo sample. Given a trajectory
τ
=
(
s
0
,
a
0
,
r
1
,
…
,
s
T
−
1
,
a
T
−
1
,
r
T
)
\tau=(s_{0},a_{0},r_{1},\ldots,s_{T-1},a_{T-1},r_{T})
, the estimator is:
g
^
RF
=
∑
t
=
0
T
−
1
γ
t
​
G
^
t
​
∇
θ
​
log
⁡
π
θ
​
(
A
t
∣
S
t
)
,
\hat{g}_{\text{RF}}=\sum_{t=0}^{T-1}\gamma^{t}\hat{G}_{t}\nabla_{\theta}\log\pi_{\theta}(A_{t}\mid S_{t}),
(5)
where
G
^
t
=
∑
k
=
0
T
−
t
−
1
γ
k
​
r
t
+
k
+
1
\hat{G}_{t}=\sum_{k=0}^{T-t-1}\gamma^{k}r_{t+k+1}
is the empirical return from time
t
t
. The key insight is that
G
^
t
\hat{G}_{t}
is a Monte Carlo estimate of
q
π
​
(
S
t
,
A
t
)
q^{\pi}(S_{t},A_{t})
: by definition,
q
π
(
s
,
a
)
=
𝔼
π
[
G
t
∣
S
t
=
s
,
A
t
=
a
]
q^{\pi}(s,a)=\mathbb{E}_{\pi}[G_{t}\mid S_{t}=s,A_{t}=a]
, so a single rollout from state
s
t
s_{t}
after taking action
a
t
a_{t}
gives an unbiased (but high-variance) sample of the action-value function. This substitution replacing
q
π
q^{\pi}
with the realized return from the trajectory is what makes REINFORCE a practical algorithm, at the cost of high variance.
2.4
Variance Reduction via Baselines
To reduce variance, we can subtract any state-dependent baseline
b
⁡
(
S
t
)
b(S_{t})
from the return. This does not introduce bias because:
𝔼
π
θ
​
[
b
⁡
(
S
t
)
​
∇
θ
​
log
⁡
π
θ
​
(
A
t
∣
S
t
)
]
=
b
⁡
(
S
t
)
​
∑
a
∇
θ
π
θ
​
(
a
∣
S
t
)
=
b
⁡
(
S
t
)
⋅
∇
θ
1
=
0
.
\mathbb{E}_{\pi_{\theta}}\left[b(S_{t})\nabla_{\theta}\log\pi_{\theta}(A_{t}\mid S_{t})\right]=b(S_{t})\sum_{a}\nabla_{\theta}\pi_{\theta}(a\mid S_{t})=b(S_{t})\cdot\nabla_{\theta}1=0.
(6)
Therefore we can write:
g
^
RF
=
∑
t
=
0
T
−
1
γ
t
​
(
G
^
t
−
b
⁡
(
S
t
)
)
​
∇
θ
​
log
⁡
π
θ
​
(
A
t
∣
S
t
)
.
\hat{g}_{\text{RF}}=\sum_{t=0}^{T-1}\gamma^{t}(\hat{G}_{t}-b(S_{t}))\nabla_{\theta}\log\pi_{\theta}(A_{t}\mid S_{t}).
(7)
The variance-minimizing choice is
b
∗
​
(
s
)
=
v
π
​
(
s
)
b^{*}(s)=v^{\pi}(s)
. To see why this yields the advantage, note that the return
G
^
t
\hat{G}_{t}
can be decomposed via the Bellman equation. In the one-step (TD) form:
G
^
t
=
r
t
+
1
+
γ
​
G
^
t
+
1
=
r
t
+
1
+
γ
​
v
π
​
(
S
t
+
1
)
.
\hat{G}_{t}=r_{t+1}+\gamma\hat{G}_{t+1}=r_{t+1}+\gamma v^{\pi}(S_{t+1}).
(8)
Subtracting the baseline
b
⁡
(
S
t
)
=
v
π
​
(
S
t
)
b(S_{t})=v^{\pi}(S_{t})
:
G
^
t
−
v
π
​
(
S
t
)
≈
r
t
+
1
+
γ
​
v
π
​
(
S
t
+
1
)
−
v
π
​
(
S
t
)
=
δ
t
,
\hat{G}_{t}-v^{\pi}(S_{t})\approx r_{t+1}+\gamma v^{\pi}(S_{t+1})-v^{\pi}(S_{t})=\delta_{t},
(9)
which is the temporal difference (TD) error. In expectation, this equals the advantage:
𝔼
[
G
^
t
−
v
π
(
S
t
)
∣
S
t
=
s
,
A
t
=
a
]
=
q
π
(
s
,
a
)
−
v
π
(
s
)
=
A
π
(
s
,
a
)
\mathbb{E}[\hat{G}_{t}-v^{\pi}(S_{t})\mid S_{t}=s,A_{t}=a]=q^{\pi}(s,a)-v^{\pi}(s)=A^{\pi}(s,a)
. Thus the policy gradient becomes:
∇
θ
J
​
(
θ
)
=
𝔼
⁡
[
∑
t
=
0
T
−
1
γ
t
​
A
π
​
(
S
t
,
A
t
)
​
∇
θ
​
log
⁡
π
θ
​
(
A
t
∣
S
t
)
]
.
\nabla_{\theta}J(\theta)=\mathbb{E}\left[\sum_{t=0}^{T-1}\gamma^{t}A^{\pi}(S_{t},A_{t})\nabla_{\theta}\log\pi_{\theta}(A_{t}\mid S_{t})\right].
(10)
This is the advantage actor-critic gradient. The challenge is that computing
v
π
​
(
s
)
v^{\pi}(s)
exactly requires a learned critic which is precisely what GRPO eliminates.
2.5
Deriving GRPO
GRPO arises from two specializations of the advantage-based policy gradient (
Equation
10
).
Specialization 1: Output-only reward (ORM).
In LLM training with an outcome reward model, reward is given only at the terminal state:
r
⁡
(
s
t
,
a
t
)
=
0
r(s_{t},a_{t})=0
for all
t
<
T
−
1
t<T-1
, and
r
⁡
(
s
T
−
1
,
a
T
−
1
)
=
R
terminal
r(s_{T-1},a_{T-1})=R_{\text{terminal}}
. Setting
γ
=
1
\gamma=1
, consider what happens to the advantage at each token position.
The return at any time step
t
t
is:
G
^
t
=
∑
k
=
t
T
−
1
r
⁡
(
s
k
,
a
k
)
=
R
terminal
∀
t
∈
{
0
,
…
,
T
−
1
}
,
\hat{G}_{t}=\sum_{k=t}^{T-1}r(s_{k},a_{k})=R_{\text{terminal}}\quad\forall\,t\in\{0,\ldots,T-1\},
(11)
since all intermediate rewards are zero. Now consider the value function: since the only reward comes at the end and
γ
=
1
\gamma=1
, the value of
any
intermediate state
s
t
s_{t}
along a trajectory is the expected terminal reward conditioned on being in that state. But crucially, once we condition on the full trajectory (as in REINFORCE), the realized return is the same
R
terminal
R_{\text{terminal}}
regardless of which token position
t
t
we evaluate.
This means the TD error at every position becomes:
δ
t
=
r
t
+
1
+
v
π
​
(
s
t
+
1
)
−
v
π
​
(
s
t
)
=
0
+
v
π
​
(
s
t
+
1
)
−
v
π
​
(
s
t
)
\delta_{t}=r_{t+1}+v^{\pi}(s_{t+1})-v^{\pi}(s_{t})=0+v^{\pi}(s_{t+1})-v^{\pi}(s_{t})\quad
(12)
and the full Monte Carlo advantage
G
^
t
−
v
π
​
(
s
t
)
=
R
terminal
−
v
π
​
(
s
t
)
\hat{G}_{t}-v^{\pi}(s_{t})=R_{\text{terminal}}-v^{\pi}(s_{t})
. Since all states share the same initial prompt
s
0
s_{0}
and the value function under output-only reward satisfies
v
π
​
(
s
0
)
=
𝔼
π
​
[
R
terminal
∣
s
0
]
v^{\pi}(s_{0})=\mathbb{E}_{\pi}[R_{\text{terminal}}\mid s_{0}]
, the advantage estimate for the entire trajectory collapses to a single scalar:
A
t
=
R
terminal
−
v
π
​
(
s
0
)
∀
t
.
A_{t}=R_{\text{terminal}}-v^{\pi}(s_{0})\quad\forall\,t.
(13)
Every token receives the same advantage.
The first token, the critical reasoning step, and filler tokens all get identical credit.
Specialization 2: Group-mean baseline.
The remaining challenge is estimating
v
π
​
(
s
0
)
v^{\pi}(s_{0})
. Instead of learning a critic, GRPO estimates it by sampling
R
R
rollouts from the same prompt and computing the sample mean:
v
^
R
​
(
s
0
)
=
1
R
​
∑
i
=
1
R
r
i
,
\hat{v}_{R}(s_{0})=\frac{1}{R}\sum_{i=1}^{R}r_{i},
(14)
where
r
i
r_{i}
is the terminal reward of rollout
i
i
. This is a valid Monte Carlo estimate of
v
π
​
(
s
0
)
=
𝔼
π
​
[
R
terminal
∣
s
0
]
v^{\pi}(s_{0})=\mathbb{E}_{\pi}[R_{\text{terminal}}\mid s_{0}]
.
Substituting both specializations into
Equation
7
, the GRPO gradient for a single prompt is:
g
^
GRPO
=
1
R
​
∑
i
=
1
R
(
r
i
−
v
^
R
)
⏟
A
^
i
​
∑
t
=
0
T
i
−
1
∇
θ
​
log
​
π
θ
​
(
a
t
(
i
)
∣
s
t
(
i
)
)
.
\boxed{\hat{g}_{\text{GRPO}}=\frac{1}{R}\sum_{i=1}^{R}\underbrace{(r_{i}-\hat{v}_{R})}_{\hat{A}_{i}}\sum_{t=0}^{T_{i}-1}\nabla_{\theta}\log\pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}).}
(15)
This derivation makes explicit that GRPO is REINFORCE with a specific baseline choice, operating under the output-only reward assumption. The key consequence is immediate:
A
^
i
\hat{A}_{i}
does not depend on
t
t
.
Note:
The full GRPO objective also includes importance sampling clipping (analogous to PPO) and a KL divergence penalty against a reference policy. We omit these terms here as they affect the optimization step size but not the fundamental structure of the gradient signal—the credit assignment and rank properties we analyze depend only on the advantage estimator.
