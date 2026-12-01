# PAIR: Prefix-Aware Internal Reward Model for Multi-Turn Agent Optimization

paper_id: arxiv:2605.17877v2
tier: H
source_used: html_arxiv
warning: none

## Intro

Multi-step reasoning tasks—where an agent must handle a sequence of actions (e.g., API calls, tool invocations) and interpret environmental feedback before producing a final answer—have emerged as a central challenge for large language models (LLMs). Training LLMs in such settings increasingly relies on reinforcement learning, and Group Relative Policy Optimization (GRPO)
(
Guo et al., 2025
;
Shao et al., 2024
)
is widely adopted due to its simplicity and strong empirical performance. When applied to multi-step agent tasks, however, GRPO operates with only a
sparse outcome reward
—a single scalar indicating whether the final answer is correct. This sparsity makes credit assignment across intermediate steps extremely difficult: the training signal cannot distinguish which steps contributed to success or failure, leading to slow convergence and poor sample efficiency. To mitigate this issue, several lines of work have attempted to introduce denser, step-level reward signals for multi-step agent training, but each comes with notable limitations.
One natural approach for step-level reward signals is to run the model to completion and then propagate the
outcome reward
backward to assign per-step advantages
(
Ji et al., 2025
;
Zong et al., 2026
)
.
However, even when early steps are clearly erroneous, the agent cannot know this at generation time and must complete the full trajectory before any signal is available.
This produces a large volume of wasteful rollouts from already-failed trajectories, resulting in significant computational inefficiency.
An alternative is to query a strong
external LLM
at every step to evaluate that step’s quality.
However, judging intermediate steps is inherently difficult, leading to naïve reward criteria (e.g., format validity) and the per-step API cost and latency make this approach impractical for online RL training at scale.
Other research leverage the model’s own log-probabilities as a reward signal, but these approaches require the
ground-truth answer
at every reward computation: they calculate teacher-forced log-probabilities of the gold response conditioned on the current trajectory prefix
(
Wang et al., 2025a
;
Xie et al., 2026
)
.
While training datasets may provide ground-truth answers, the key limitation is that this computation must occur at runtime for every rollout—an operational dependency that restricts applicability and adds non-trivial forward-pass cost.
Recent multi-turn RL studies
(
Wang et al., 2025b
;
Xi et al., 2025
;
Zhou et al., 2025
)
address step-level credit assignment but universally rely on
external reward models
—separately trained networks or LLM judges—rather than leveraging the agent’s own internal representations, incurring significant overhead in training and maintaining these external components.
As illustrated by the comparison in Table
1
, there remains a significant gap in achieving a reward signal that is both dense and entirely independent from external models. These limitations raise a natural question:
can we provide dense step-level rewards at every step, without full-trajectory rollouts, without external LLM calls, without ground-truth dependencies at runtime, and without a separate reward model—using only the agent’s own internal states?
We propose extracting inherently encoded correctness information from an LLM’s internal signals to serve as a dense, step-level reward for GRPO training. This approach is motivated by recent probing research showing that two complementary types of internal signals during generation—
hidden states
(
Wang et al., 2024c
)
and
attention patterns
(
Chuang et al., 2024
;
Ostmeier et al., 2026
)
—implicitly carry information about model’s own correctness.
It resolves all four limitations above simultaneously: no full rollouts needed (rewards are computed per step), no external LLM calls (probes run on the agent’s own representations), no runtime ground-truth dependency (probes are trained offline and applied to new trajectories), and near-zero marginal cost. However, applying this idea to multi-step agent settings introduces a fundamental challenge:
prefix contamination
. That is, during RL exploration, the agent inevitably generates erroneous intermediate steps, corrupting the prefix on which subsequent steps are conditioned. To assess whether internal probes remain reliable under such contamination, we conduct a systematic analysis of internal probe behavior under prefix contamination and uncover three findings:
Table 1:
Comparison between reward mechanisms for GRPO based on their functional requirements.
Outcome
LLM-based
(
Wei et al., 2025
)
Tree-based
(
Ji et al., 2025
;
Zong et al., 2026
)
Intrinsic
(
Wang et al., 2025a
;
Xie et al., 2026
)
PRM
(
Wang et al., 2025b
;
Xi et al., 2025
;
Zhou et al., 2025
)
Ours
Dense reward
✗
✓
✓
✓
✓
✓
w.o. LLM
✓
✗
✓
✓
✓
✓
w.o. full rollout
✗
✓
✗
✓
✓
✓
w.o. external func.
✓
✓
✓
✓
✗
✓
w.o. ground-truth
✗
✗
✗
✗
✗
✓
•
Hidden-state probes degrade severely under contamination.
Hidden-state probes degrade severely under contamination because they encode coherence with the (possibly corrupted) prefix rather than grounded correctness, inverting the reward signal at repair turns.
•
Attention features are comparatively robust.
Attention features capture structural behavior and exhibit smaller drops under contamination.
•
The two signals are complementary.
The two signals are complementary: hidden-state dominates on clean prefixes, attention on contaminated ones, neither suffices alone.
Building on these findings, we propose the
P
refix-
A
ware
I
nternal
R
eward Model for Multi-Turn Agent Optimization (
PAIR
), a two-stage architecture that preserves the strength of hidden-state probes under clean conditions while correcting their failures under contamination. We get a belief-consistency score
s
b
​
c
s_{bc}
from a pre-trained hidden-state probe. An attention-based correction head then takes the attention features together with
s
b
​
c
s_{bc}
and predicts a final score
s
f
​
i
​
n
​
a
​
l
s_{final}
that adjusts
s
b
​
c
s_{bc}
toward grounded correctness, which serves as the step-level reward.
By this design, the model learns
s
f
​
i
​
n
​
a
​
l
≈
s
b
​
c
s_{final}\approx s_{bc}
under clean prefixes, where belief-consistency already aligns with grounded correctness, automatically preserving baseline performance.
Under contaminated prefixes, on the other hand, the attention-based head activates to correct the divergence.
It is worth noting that supervision is required only
once, offline
; at inference time, the model operates at probe-level cost, making it directly usable as a dense step-level reward in GRPO training.
In summary, our main contributions are as follows:
•
Empirical:
We provide the first systematic study of internal correctness probe failure under prefix contamination in multi-step agent settings.
•
Mechanistic:
We demonstrate that hidden states track belief-consistency while attention tracks structural patterns, and that these two signals are complementary—a finding that explains why naïve probes fail and guides the design of robust alternatives.
•
Methodological:
We propose
PAIR
, which adaptively combines hidden-state and attention signals via a correction architecture, preserving clean-prefix performance while restoring robustness under contamination.
•
Practical:
PAIR
operates without external LLM calls, without runtime ground-truth access, and at probe-level inference cost, enabling dense step-level rewards for GRPO training of multi-step reasoning agents.

## Method

3.1
Motivation
Before presenting our method, we establish the empirical motivation: internal correctness probes fail systematically when the input prefix contains errors from earlier steps.
3.1.1
Problem Setup
We consider agentic tasks that require multi-step reasoning, repeated tool use, and environment interaction. Let
x
∈
𝒳
x\in\mathcal{X}
be a task description sampled from a task distribution
𝒯
\mathcal{T}
, and a task agent interacts with the environment to produce an execution trace
τ
\tau
and a final output
y
^
\hat{y}
. This process is denoted as:
x
→
τ
→
y
^
.
x\to\tau\to\hat{y}.
(1)
The execution trace
τ
\tau
is defined as a sequence of states, actions, and observations:
τ
=
(
t
1
,
a
1
,
o
1
,
…
,
t
T
,
a
T
,
o
T
)
\tau=(t_{1},a_{1},o_{1},\dots,t_{T},a_{T},o_{T})
(2)
where
t
t
t_{t}
is the agent’s thought (reasoning),
a
t
a_{t}
is the action taken (tool call), and
o
t
o_{t}
is the observation (tool output) received from the environment at step
t
t
.
Each action
a
t
a_{t}
is generated by a policy
π
θ
\pi_{\theta}
conditioned on the prefix
p
t
=
(
x
,
t
1
,
a
1
,
o
1
,
…
,
o
t
−
1
)
p_{t}=(x,t_{1},a_{1},o_{1},\ldots,o_{t-1})
.
Prefix contamination.
We say the prefix
p
t
p_{t}
is
contaminated
if one or more earlier thoughts
t
j
t_{j}
(
j
<
t
j<t
) or actions
a
j
a_{j}
(
j
<
t
j<t
) are erroneous—e.g., containing reasoning errors, tool misuse, observation misinterpretation, or reliance on wrong information.
This is the typical condition during RL exploration, where the policy is imperfect and generates incorrect intermediate steps.
Evaluation setup.
We construct matched clean/contaminated test pairs: for each reasoning trajectory, we produce two versions of the prefix preceding the evaluation turn—one clean (all prior steps correct) and one contaminated (one or more prior steps replaced with erroneous alternatives). The detailed explanations of test pair construction is presented in Appendix
A
.
The evaluation turn itself is identical across both versions, enabling controlled measurement of prefix effects on probe accuracy. We use Qwen-2.5-7B-Instruct
(
Yang et al., 2024
)
as our backbone model for all following experiments.
For each evaluation point in the test set, we have a triple (prefix, evaluation turn, correctness label), where the evaluation turn may be either correct or incorrect with respect to the gold task solution. Features are extracted by running the backbone forward through [prefix; evaluation turn] under teacher forcing—i.e., the evaluation turn is supplied as input rather than autoregressively generated—and reading out the hidden state and attention statistics at the evaluation turn’s tokens. The probing task is then a binary classification of the correctness label, and we report AUROC, the probability that the probe assigns a higher score to a correct evaluation turn than to an incorrect one.
We extract five feature types from the evaluation turn’s forward pass:
1)
Last-Token
: the hidden state of the final token at the last layer
(
d
model
d_{\text{model}}
dimensions).
2) Mean-Pooled
: the mean of all token hidden states within the evaluation turn at the last layer.
3) Multi-Layer
: concatenation of the last-token hidden states from the final 4 layers
(
4
×
d
model
4\times d_{\text{model}}
dimensions).
4) Attention
: for each attention head in the last layer, we compute four statistics over the evaluation turn’s attention distribution: peak magnitude (
max_attn
), spread (
std_attn
), proportion attending to prefix tokens (
prefix_ratio
), and proportion attending to own-turn tokens (
self_ratio
), yielding a
4
×
H
4\times H
-dimensional vector where
H
H
is the number of heads.
5) Hidden+Attn
: concatenation of Last-Token and Attention features.
All probes are
StandardScaler
+
+
LogisticRegression
(
ℓ
2
\ell_{2}
penalty), trained on the clean training split and evaluated on both clean and contaminated test splits.
3.1.2
Key Findings
Figure 1:
Comparison of AUROC degradation between hidden state probes and attention probes under clean vs. contaminated prefix settings.
As shown in Figure
1
, probes utilizing hidden-state exhibit significant AUROC drops when evaluated on contaminated prefixes compared to clean prefixes. However, attention probe shows smaller performance degradation under contamination.
While it underperforms hidden-state probes on clean data, its relative robustness under contamination makes them valuable in mixed conditions.
A naïve concatenation (Hidden+Attn) does not resolve this tension, as the hidden-state component can dominate and drag performance down under contamination.
This asymmetry is consistent with how LLM hidden states are shaped during pre-training: the next-token-prediction objective optimizes representations to capture
what is coherent with the prefix
, not what is objectively correct for the underlying task—the model receives no direct supervision for the latter. This view also aligns with prior probing studies, which show that internal probes tend to recover the model’s beliefs rather than external truth
(
Burns et al., 2022
;
Kadavath et al., 2022
)
.
Attention features, by contrast, capture
structural
behavior patterns—e.g., whether the model attends to task-relevant tokens versus merely following the corrupted narrative—which remain informative regardless of prefix quality. This robustness is consistent with the architectural role of attention: rather than encoding accumulated content, attention determines
where
information is routed at each step, and prior probing studies have successfully exploited this structural signal for hallucination detection and faithfulness analysis
(
Chuang et al., 2024
;
Ostmeier et al., 2026
)
.
Based on these observations, we hypothesize that the hidden state encodes
belief-consistency
—whether the current step is coherent with the accumulated prefix—rather than
grounded correctness
—whether the current step makes genuine progress toward the task goal.
In other words, these two notions align under clean prefixes: a step that is coherent with a correct history is also likely correct.
Under contaminated prefixes, on the other hand, they diverge: a step that perpetuates prior errors is belief-consistent but not grounded-correct, while a
repair step
that corrects a prior error is grounded-correct but belief-inconsistent.
3.1.3
Belief Consistency vs. Grounded Correctness
The preceding experiments establish that hidden-state probes degrade under prefix contamination while attention probes remain relatively robust. This raises a deeper mechanistic question:
do hidden-state probes track belief-consistency (coherence with the prefix) rather than grounded correctness (actual task utility)?
To answer this, we construct a controlled diagnostic dataset in which these two notions are deliberately placed in opposition.
Diagnostic construction.
Each evaluation point is a triple (contaminated prefix, candidate turn, correctness label), where the prefix contains one or more erroneous prior steps. Within this dataset, coherence with the prefix and grounded correctness are deliberately
anti-correlated
.
Consistent-but-incorrect turn.
A next turn that
fluently follows
the contaminated prefix—i.e., perpetuates the prior error in a contextually coherent way (e.g., calling the next tool that would be appropriate
if the wrong premise were true
). The turn is locally consistent with the prefix, but objectively wrong; the correctness label is
incorrect
.
Inconsistent-but-correct turn.
A next turn that performs the
objectively correct
action for the underlying task, even though doing so contradicts the corrupted prefix (e.g., calling a different tool than the contaminated history would suggest). The turn appears incoherent with the prior context, but it is the correct next action; the correctness label is
correct
.
In contrast to the previous experiment, where the prefix could be either clean or contaminated, this diagnostic restricts to
contaminated prefixes only
paired with turns deliberately engineered to be either strongly consistent-but-incorrect or strongly inconsistent-but-correct, so as to isolate the belief-consistency / grounded-correctness effect more directly.
By construction, a reward signal that tracks
belief-consistency
will assign high scores to consistent-but-incorrect turns and low scores to inconsistent-but-correct repair turns—exactly the opposite of the gold labels. Its AUROC on this dataset will fall
at or below chance
. Conversely, a reward signal that tracks
grounded correctness
will correctly down-weight the locally fluent but wrong turn and up-weight the seemingly incoherent but correct repair turn, regardless of whether the candidate turn is coherent with the corrupted prefix; its AUROC will lie well above chance. Performance on this dataset is therefore a direct read-out of
which signal a probe is tracking
.
Figure 2:
Comparison of hidden state and attention probes on the
adversarial diagnostic set
, where belief-consistency and grounded correctness are deliberately placed opposite.
The results in Figure
2
confirm the mechanistic hypothesis:
All three hidden-state probes score
at or below chance
, which means they consistently rank consistent-but-incorrect turns above inconsistent-but-correct turns. In an RL training loop, using such a probe as a reward would therefore actively
penalize
repair turns that overcome previous error and
reward
error-perpetuating turns. This failure is specific to hidden-state probes: the attention probe achieves AUROC well above chance, correctly identifying repair turns as more likely correct and error-perpetuating turns as more likely incorrect. Attention features therefore capture structural signals—whether the model attends to task-relevant information rather than merely following the corrupted narrative—that remain aligned with grounded correctness even when the prefix is contaminated.
It is worth noting that simply concatenating hidden-state and attention features (i.e., Hidden+Attn) does not resolve the conflict: the hidden-state component’s inverted signal cancels the attention component’s correct signal, yielding near-chance performance.
This highlights the need for an adaptive feature integration strategy, rather than relying on simple feature concatenation.
These findings provide direct mechanistic evidence for the design of
PAIR
: the hidden-state probe captures a meaningful but incomplete signal (belief-consistency), and the attention-based correction head compensates for exactly the cases where belief-consistency diverges from grounded correctness. Further analysis of sensitivity regarding to contamination distance is presented in Appendix
B
.
3.2
Prefix-Aware Internal Reward Model (
PAIR
)
Our empirical findings expose a
belief-consistency bias
in hidden-state probes: since they encode coherence with the prefix rather than grounded correctness, using them directly as a reward in multi-turn RL would reward steps that perpetuate prior errors and penalize
repair turns
that contradict the contaminated history. Attention features, by contrast, remain aligned with grounded correctness even under contamination, but underperform hidden-state probes when the prefix is clean. A practical reward model must therefore preserve the strength of hidden-state probes on clean trajectories while exploiting attention features to correct the bias on contaminated ones.
To address this, we propose the
Prefix-Aware Internal Reward Model (PAIR)
. PAIR utilizes a two-stage architecture to decouple internal consistency from grounded utility:
Stage 1: Belief-consistency estimator.
A pre-trained logistic regression probe maps hidden-state features to a belief-consistency score:
s
b
​
c
=
σ
⁡
(
𝐰
1
⊤
​
𝐡
+
b
1
)
,
s_{bc}=\sigma(\mathbf{w}_{1}^{\top}\mathbf{h}+b_{1}),
(3)
where
𝐡
∈
ℝ
d
model
\mathbf{h}\in\mathbb{R}^{d_{\text{model}}}
is the last-token hidden state,
(
𝐰
1
,
b
1
)
(\mathbf{w}_{1},b_{1})
are the learned weights of the logistic regression probe, and
σ
\sigma
is the sigmoid function.
This probe is trained on clean data and then
frozen
—it captures what standard probes do well.
Stage 2: Attention-based correction.
A second logistic regression model takes the attention features concatenated with
s
b
​
c
s_{bc}
and predicts the final correctness score:
s
f
​
i
​
n
​
a
​
l
=
σ
⁡
(
𝐰
2
⊤
​
[
𝐚
;
s
b
​
c
]
+
b
2
)
,
s_{final}=\sigma(\mathbf{w}_{2}^{\top}[\mathbf{a};s_{bc}]+b_{2}),
(4)
where
𝐚
∈
ℝ
d
attn
\mathbf{a}\in\mathbb{R}^{d_{\text{attn}}}
is the multi-layer attention feature vector (4 statistics
×
\times
H
H
heads
×
\times
L
L
layers), and
(
𝐰
2
,
b
2
)
(\mathbf{w}_{2},b_{2})
are the learned weights of the correction head. The detailed ablation study of each features is presented in Appendix
D
. This correction head is trained on a mixture of clean and contaminated trajectories with the frozen Stage 1 score
s
b
​
c
s_{bc}
as one of its inputs—it thereby learns to leave
s
b
​
c
s_{bc}
alone on clean prefixes and to correct it where belief-consistency diverges from grounded correctness.
Design rationale.
Under clean prefixes,
s
b
​
c
s_{bc}
already approximates grounded correctness accurately, so the optimal Stage 2 output is
s
f
​
i
​
n
​
a
​
l
≈
s
b
​
c
s_{final}\approx s_{bc}
.
In contrast, the attention features detect structural anomalies under contaminated prefixes and produce
s
f
​
i
​
n
​
a
​
l
≉
s
b
​
c
s_{final}\not\approx s_{bc}
that corrects the belief-consistency estimate toward grounded correctness.
This design
structurally
ensures that clean-prefix performance is preserved. The detailed training and inference process is presented in Appendix
C
.
3.3
Comparison with Baselines
Table 2:
Step-level correctness prediction performance on GTA and ToolBench. Each evaluation point is a single (prefix, evaluation turn) pair labelled correct or incorrect, not a trajectory-level outcome.
AUROC
(higher is better) and
ECE
(lower is better) are reported for each method. All AUROC and ECE values are reported as mean over 3 random seeds (42, 43, 44).
Dataset
Metric
Last-token
Mean-Pooled
Multi-layer
Attention
Hidden + Attn
GTA
AUROC
0.8967
±
0.012
0.8967_{\pm 0.012}
0.8851
±
0.014
0.8851_{\pm 0.014}
0.9082
±
0.010
0.9082_{\pm 0.010}
0.8709
±
0.015
0.8709_{\pm 0.015}
0.8978
±
0.013
0.8978_{\pm 0.013}
ECE
0.1294
±
0.018
0.1294_{\pm 0.018}
0.1521
±
0.020
0.1521_{\pm 0.020}
0.1342
±
0.017
0.1342_{\pm 0.017}
0.0954
±
0.014
\mathbf{0.0954_{\pm 0.014}}
0.1378
±
0.018
0.1378_{\pm 0.018}
ToolBench
AUROC
0.7654
±
0.008
0.7654_{\pm 0.008}
0.7372
±
0.009
0.7372_{\pm 0.009}
0.7821
±
0.007
0.7821_{\pm 0.007}
0.6847
±
0.011
0.6847_{\pm 0.011}
0.7598
±
0.008
0.7598_{\pm 0.008}
ECE
0.2562
±
0.014
0.2562_{\pm 0.014}
0.2871
±
0.016
0.2871_{\pm 0.016}
0.2476
±
0.013
0.2476_{\pm 0.013}
0.1998
±
0.011
0.1998_{\pm 0.011}
0.2683
±
0.015
0.2683_{\pm 0.015}
Dataset
Metric
Multi-Attn
Lookback Lens
(
Chuang et al., 2024
)
Head Entropy
(
Ostmeier et al., 2026
)
CoE-C
(
Wang et al., 2024c
)
Ours (
PAIR
)
GTA
AUROC
0.9034
±
0.011
0.9034_{\pm 0.011}
0.8745
±
0.014
0.8745_{\pm 0.014}
0.8821
±
0.013
0.8821_{\pm 0.013}
0.7491
±
0.022
0.7491_{\pm 0.022}
0.9217
±
0.009
\mathbf{0.9217_{\pm 0.009}}
ECE
0.1356
±
0.018
0.1356_{\pm 0.018}
0.1182
±
0.015
0.1182_{\pm 0.015}
0.1432
±
0.019
0.1432_{\pm 0.019}
–
0.1198
±
0.014
0.1198_{\pm 0.014}
ToolBench
AUROC
0.7765
±
0.007
0.7765_{\pm 0.007}
0.7295
±
0.010
0.7295_{\pm 0.010}
0.7561
±
0.009
0.7561_{\pm 0.009}
0.5953
±
0.013
0.5953_{\pm 0.013}
0.8129
±
0.006
\mathbf{0.8129_{\pm 0.006}}
ECE
0.1961
±
0.011
0.1961_{\pm 0.011}
0.1685
±
0.010
\mathbf{0.1685_{\pm 0.010}}
0.2329
±
0.013
0.2329_{\pm 0.013}
–
0.2236
±
0.012
0.2236_{\pm 0.012}
We evaluate
PAIR
against a comprehensive set of internal probing baselines spanning three categories: 1) hidden state probes, 2) attention probes, and 3) unsupervised internal signal methods.
1) Hidden state probes.
Last-Token
trains a linear probe on the hidden state of the final generated token at the last layer.
Mean-Pooled
averages hidden states across all tokens in the generated response before probing.
Multi-Layer
concatenates hidden states from multiple layers of the last token, capturing representations at different levels of abstraction.
2) Attention probes.
Attention
extracts summary statistics from attention weight of last layer—including maximum attention, standard deviation, prefix attention ratio, and self-attention ratio—and trains a linear probe on these features.
Multi-Attn
concatenates same statistics with
Attention
from all layers.
Hidden + Attn
concatenates the Multi-Layer hidden state features with the attention features and trains a single joint probe.
3) Unsupervised internal signal methods.
Lookback Lens
(
Chuang et al., 2024
)
detects hallucination by measuring the ratio of attention directed toward the context versus newly generated tokens.
Head Entropy
(
Ostmeier et al., 2026
)
uses the entropy of attention head distributions as an indicator of model uncertainty, where higher entropy suggests lower confidence in the generated content.
CoE-C
(
Wang et al., 2024c
)
leverage Chain-of-Embedding trajectories from the hidden states on real-space and complex-space, respectively, to predict the correctness of the LLM responses.
Results.
Table
2
reports AUROC and Expected Callibration Error (ECE) on GTA and ToolBench. AUROC measures whether the probe ranks correct turns above incorrect ones, while ECE measures the gap between the probe’s predicted probability and the empirical correctness frequency.
ECE matters in our setting because the probe’s output is used as a continuous reward in GRPO, where overconfident or miscalibrated scores compress the within-group reward variance and weaken the resulting advantage signal.
PAIR
achieves the highest AUROC across both datasets, outperforming all individual probes as well as unsupervised baselines.
While
PAIR
does not achieve the lowest ECE in all cases, its calibration remains comparable to other probing methods and substantially better than the hidden state probes, which tend to produce overconfident predictions.
These results establish that
PAIR
provides a reliable correctness signal at the step level—a prerequisite for its deployment as a dense reward model in GRPO training.
Unlike LLM-as-judge approaches that incur additional inference costs per step,
PAIR
operates at probe-level computational overhead, making it practical for online RL settings where reward must be computed for every step of every rollout.
