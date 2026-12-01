# ProcessThinker: Enhancing Multi-modal Large Language Models Reasoning via Rollout-based Process Reward

paper_id: arxiv:2606.11209v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Multimodal large language models (MLLMs) have made rapid progress in open-ended visual understanding and question answering. With chain-of-thought (CoT) prompting, MLLMs can produce multi-step reasoning traces and often improve task performance. This long-horizon reasoning ability is increasingly important for complex problems where the answer depends on a sequence of intermediate inferences.
Recently, post-training with reinforcement learning under verifiable rewards (RLVR), often paired with group-based objectives such as Group Relative Policy Optimization (GRPO), has further strengthened multi-step reasoning in both text-only and multimodal settings
(
Shao et al., 2024
;
DeepSeek-AI, 2025
;
Su et al., 2025
;
Sim et al., 2025
;
Feng et al., 2025
;
Zhang et al., 2025b
;
Park et al., 2025
;
Wang et al., 2025b
;
Zhang et al., 2025d
;
Yang et al., 2025
;
Huang et al., 2025
)
.
However, the supervision signal in GRPO-style RLVR is typically
sparse
: the verifier only checks the final answer. For long reasoning traces, many samples within a group can receive identical outcome rewards, which weakens learning signals and motivates reward shaping and sampling strategies
(
Yao et al., 2025
;
Chen et al., 2025
;
Zhang et al., 2025c
;
Niu et al., 2026
;
Yari and Koto, 2026
;
Tao et al., 2025
;
Lyu et al., 2025
)
. Even with these improvements, outcome-only supervision still provides little information about
which intermediate steps
were helpful when the final answer is wrong.
A natural way to densify supervision is to score intermediate steps. Process reward models (PRMs) provide step-level feedback and have been used for reranking, search, and test-time scaling by evaluating the quality of the reasoning process
(
Lightman et al., 2023
;
Setlur et al., 2024
;
Khalifa et al., 2025
;
Zhao et al., 2025a
;
Wang et al., 2025a
;
Du et al., 2025
)
.
Recent work also explores using PRMs to supply process rewards during RL training
(
Luo et al., 2025
)
.
However, PRM-based supervision usually requires high-quality step annotations (or a complex pipeline to synthesize them), and automated approaches often rely on Monte-Carlo rollouts or MCTS-style search, which can be noisy and sensitive to how “steps” are defined
(
Zhang et al., 2024
;
Zhang et al., 2025a
;
Zhang et al., 2025e
;
Tan et al., 2025
;
Ding et al., 2025
)
. Moreover, training and maintaining a separate PRM adds engineering overhead and can introduce a mismatch between the PRM and the final policy.
This raises a question central to logical multi-step reasoning:
can we obtain step-level training signals that encourage more consistent reasoning traces
without
training a separate PRM?
StepGRPO
(
Zhang et al., 2025b
)
is an important step in this direction, using rule-based step-wise rewards (e.g., rewarding the presence of key steps and enforcing a well-structured reasoning format). However, it still does not directly measure whether a specific intermediate step actually makes the problem easier to solve.
VinePPO
(
Kazemnejad et al., 2025
)
shares a similar intuition, using Monte Carlo rollouts to estimate step-level values for credit assignment in PPO; however, it targets text-only LLMs and does not provide rollout-based process rewards within a GRPO framework.
We propose
ProcessThinker
, which assigns a rollout-based
process reward
to each reasoning step via
continuation solvability
(Figure
1
).
The key idea is simple: an intermediate step is useful if, conditioned on the partial trace, the model is more likely to reach the correct final answer. We estimate this by sampling multiple continuations from the current policy starting from each step prefix and computing the empirical success rate under the same final-answer verifier used in RLVR. This provides a direct, model-free estimate of step utility and encourages reasoning traces whose steps more reliably support a correct conclusion, reducing inconsistent progress across steps—a core challenge in logical reasoning
(
Lightman et al., 2023
)
.
We instantiate ProcessThinker on
Qwen3-VL-8B-Instruct
(
Bai et al., 2025
)
and train in two stages:
(i) a SFT warm-up on a step-tagged dataset obtained by rewriting
Video-R1-CoT
traces into explicit step decompositions using a stronger teacher model, and
(ii) GRPO post-training with a weighted combination of sparse outcome reward and our rollout-based process reward, along with lightweight formatting incentives.
We evaluate in the video domain, but the proposed reward construction is model- and modality-agnostic.
In summary, we make the following contributions:
(1) We propose a simple GRPO-based post-training framework that incorporates step-level rewards
without
training an explicit process reward model (PRM).
(2) We introduce a rollout-based process reward that scores each reasoning step by the empirical success rate of multiple continuations conditioned on the step prefix.
(3) We demonstrate consistent improvements over
Qwen3-VL-8B-Instruct
on four video reasoning benchmarks, and ablations show that increasing the weight of the process reward yields larger gains.
Figure 1:
Rollout-based process reward inside one GRPO update. For a question
Q
Q
, we sample a group of
G
G
candidate responses from the current policy. For each response, we extract step segments
{
s
t
}
\{s_{t}\}
(incl. multiple
a
a
) and score each step
k
k
by the success rate of
M
M
continuation rollouts from previous steps
(
s
1
,
…
,
s
k
)
(s_{1},\dots,s_{k})
under policy model, producing step scores
c
t
c_{t}
and an averaged process score. The final reward for each response combines format reward, process reward, and step-count shaping (bonus + penalty gate), which is then used to compute group-relative advantages for GRPO.

## Method

Given a multimodal context
x
x
(video frames or an image plus text prompt), the model generates an output
y
y
.
We enforce a step-tagged reasoning format
y
=
⟨
think
⟩
…
⟨
step
⟩
s
k
⟨
/
step
⟩
…
⟨
/
think
⟩
⟨
answer
⟩
a
n
s
⟨
/
answer
⟩
,
y=\langle\texttt{think}\rangle\dots\langle\texttt{step}\rangle s_{k}\langle/\texttt{step}\rangle\dots\langle/\texttt{think}\rangle\langle\texttt{answer}\rangle ans\langle/\texttt{answer}\rangle,
(1)
which makes intermediate steps explicit and enables step-wise scoring (Figure
1
).
2.1
SFT data construction (format + filtering)
Starting from
Video-R1-CoT-165k
(
Feng et al., 2025
)
, we rewrite each sample into the step-tagged format using a stronger teacher model
Qwen3-VL-30B-A3B-Instruct
(
Bai et al., 2025
)
.
The teacher is instructed to preserve the original solution while segmenting the reasoning into non-trivial, non-redundant steps.
To reduce rewriting noise (missing/duplicated steps, semantic drift, step-answer mismatch), we apply a second-pass filter with the teacher that scores: (i) answer fidelity vs. the original solution, (ii) consistency between steps and the final answer, and (iii) step quality. We keep the top 19k samples for SFT and sample 1,250 prompts for RL.
We fine-tune
Qwen3-VL-8B-Instruct
on the 19k set to obtain ProcessThinker-SFT, which reliably emits parsable step-tagged traces.
2.2
GRPO with rollout-based process rewards
GPRO
For each prompt
x
x
, we sample a group of
G
G
responses
{
y
(
g
)
}
g
=
1
G
\{y^{(g)}\}_{g=1}^{G}
from the current policy
π
θ
(
⋅
|
x
)
\pi_{\theta}(\cdot|x)
, compute a scalar reward
r
(
g
)
r^{(g)}
for each response, and normalize rewards within the group to obtain relative advantages (mean/variance normalization). The policy is then updated using the standard GRPO recipe with KL regularization to a reference policy.
ProcessThinker differs from prior RLVR work mainly in the reward design below.
Rollout-based process reward (continuation solvability).
For a sampled response
y
y
with steps
s
1
:
K
s_{1:K}
and ground-truth answer
a
​
n
​
s
⋆
ans^{\star}
, we score each prefix
p
i
=
(
s
1
,
…
,
s
i
)
p_{i}=(s_{1},\ldots,s_{i})
by how often the model can successfully
finish
the problem when conditioned on that prefix.
We sample
M
M
continuations
y
^
i
(
m
)
∼
π
θ
(
⋅
|
x
,
p
i
)
\hat{y}_{i}^{(m)}\sim\pi_{\theta}(\cdot|x,p_{i})
and define the step score as the empirical success rate:
c
i
=
1
M
∑
m
=
1
M
𝐈
[
Ans
(
y
^
i
(
m
)
)
=
a
n
s
⋆
]
.
c_{i}=\frac{1}{M}\sum_{m=1}^{M}\mathbf{I}\!\left[\mathrm{Ans}(\hat{y}_{i}^{(m)})=ans^{\star}\right].
(2)
The trajectory-level process reward averages prefix solvability:
R
proc
​
(
y
)
=
1
min
⁡
(
K
,
K
max
)
​
∑
i
=
1
min
⁡
(
K
,
K
max
)
c
i
,
R_{\text{proc}}(y)=\frac{1}{\min(K,K_{\max})}\sum_{i=1}^{\min(K,K_{\max})}c_{i},
(3)
using
M
=
4
M{=}4
and
K
max
=
6
K_{\max}{=}6
unless noted. This gives dense credit assignment: early steps can receive partial credit even if the final answer in
y
y
is wrong.
Format reward, bounded step bonus, and penalty gate.
We use a strict format reward
r
fmt
r_{\text{fmt}}
that is awarded only if tags are properly nested and
K
∈
[
K
min
,
K
max
]
K\in[K_{\min},K_{\max}]
(and optionally a length bonus if within
[
L
min
,
L
max
]
[L_{\min},L_{\max}]
), similar in spirit to step-structured RL recipes.
To encourage using more than the minimum number of steps without step inflation, we add a bounded step bonus
B
⁡
(
K
)
=
α
​
clip
⁡
(
K
−
K
min
K
max
−
K
min
,
0
,
1
)
.
B(K)=\alpha\sqrt{\mathrm{clip}\Big(\frac{K-K_{\min}}{K_{\max}-K_{\min}},\,0,\,1\Big)}.
(4)
To reduce reward hacking (too few steps or shallow steps that only satisfy format), we gate rewards with a simple penalty:
R
¯
acc
=
{
1
,
R
acc
=
1
,
−
B
⁡
(
K
)
,
otherwise
,
R
¯
proc
=
{
R
proc
,
R
proc
≥
τ
,
−
B
⁡
(
K
)
,
otherwise
,
\bar{R}_{\text{acc}}=\begin{cases}1,&R_{\text{acc}}=1,\\
-\,B(K),&\text{otherwise},\end{cases}\qquad\bar{R}_{\text{proc}}=\begin{cases}R_{\text{proc}},&R_{\text{proc}}\geq\tau,\\
-\,B(K),&\text{otherwise},\end{cases}
(5)
where
R
acc
∈
{
0
,
1
}
R_{\text{acc}}\in\{0,1\}
is final-answer accuracy and
τ
=
0.5
\tau{=}0.5
.
Final reward.
For format-valid responses, the reward is
r
(
g
)
=
(
r
fmt
+
β
)
+
λ
acc
​
R
¯
acc
+
λ
proc
​
R
¯
proc
+
B
⁡
(
K
)
,
λ
acc
+
λ
proc
=
1
.
r^{(g)}=(r_{\text{fmt}}+\beta)\;+\;\lambda_{\text{acc}}\bar{R}_{\text{acc}}\;+\;\lambda_{\text{proc}}\bar{R}_{\text{proc}}\;+\;B(K),\qquad\lambda_{\text{acc}}+\lambda_{\text{proc}}=1.
(6)
If formatting is invalid, we set
r
(
g
)
=
0
r^{(g)}{=}0
and skip continuation rollouts for efficiency.
