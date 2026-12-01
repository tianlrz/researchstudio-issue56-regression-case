# IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

paper_id: arxiv:2604.15148v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Large language models (LLMs) have shown impressive abilities in language understanding, planning, and problem solving
[
18
,
31
,
21
]
.
Recent advances demonstrate that reinforcement learning (RL) further enhances LLMs’ reasoning capabilities
[
6
,
19
]
, especially in complex tasks such as mathematical problem solving
[
26
]
and code generation
[
5
]
.
However, the knowledge encoded in LLMs is inherently bounded by their training corpora, limiting their reasoning performance on tasks that require up-to-date or specialized factual information
[
9
,
25
]
.
A common strategy to address this limitation is retrieval-augmented generation (RAG), which equips LLMs with retrieval tools to access external knowledge bases during reasoning
[
14
,
10
,
23
]
.
While early RAG approaches rely on supervised fine-tuning (SFT) to teach models when and how to search
[
1
,
28
,
38
]
, recent work draws inspiration from RL-based post-training
[
6
]
and explores RL for retrieval-augmented reasoning, forming a
search-during-think
paradigm where the model autonomously invokes retrieval tools within its reasoning trajectories
[
11
,
2
,
30
]
.
Building on this paradigm, AutoRefine
[
29
]
introduces an explicit knowledge refinement step after each retrieval call and incorporates a retrieval-specific reward alongside the answer correctness reward via Group Relative Policy Optimization (GRPO)
[
26
]
, achieving strong performance on both single-hop and multi-hop question answering scenarios.
MR-Search
[
36
]
further introduces cross-episode self-reflection, but assigns credit at the episode level rather than to individual search steps.
Despite these promising results, we observe that reward signals in existing retrieval-augmented reasoning methods operate at trajectory level.
In GRPO, a group of trajectories is sampled for each question, and each trajectory’s advantage is determined by its overall reward relative to the group.
This design introduces two structural issues that limit fine-grained learning of search behaviors.
Figure 1
:
Trajectory-level rewards obscure step-level query quality. Despite the left trajectory executing a precise search and the right one retrieving irrelevant contents, both receive identical rewards for producing the same final answer.
Inability to distinguish query quality within a rollout group.
As illustrated in Figure
1
, for a multi-hop question, one trajectory may generate a precise query that directly retrieves the answer-bearing document, while another may issue a vague query that returns mostly irrelevant content.
If both trajectories produce the same final answer, they receive identical reward signals, leaving the model unable to learn which query formulation is more effective.
This problem is particularly severe in multi-hop scenarios, where a suboptimal query at an early step can derail the entire reasoning chain.
Vanishing signal in the all-failure scenario.
When all trajectories fail to produce a correct answer, the trajectory-level advantages become approximately zero, yielding nearly no gradient signal.
This scenario is common during early training and on difficult multi-hop questions, exactly when effective supervision is most needed.
To address these limitations, we propose
IG-Search
, an RL framework that rewards each search step according to the Information Gain (IG) of its retrieval.
The core idea is simple: given a fixed retriever, the quality of a search query is directly reflected in the documents it retrieves, so we can evaluate each query by measuring the informational value of those documents.
Concretely, for each search step, IG quantifies how much the actual retrieved documents improve the model’s confidence in the gold answer relative to a counterfactual baseline of random documents.
This signal is then propagated back to the corresponding query tokens through per-token advantage modulation within GRPO, so that different search steps within the same trajectory receive gradients proportional to their informational contribution, rather than sharing a single trajectory-level advantage.
Crucially, because IG is computed independently of whether the final answer is correct, the step-level signal remains informative even when all trajectories fail.
We further develop stabilization mechanisms to ensure robust training, detailed in §
2.4
.
Prior works have also explored step-level supervision.
IGPO
[
34
]
defines a turn-level reward as the temporal difference in gold-answer log-probability between consecutive turns, but this signal conflates reasoning, querying, and retrieval within each turn rather than isolating query quality.
StepSearch
[
41
]
and GiGPO
[
4
]
rely respectively on GPT-4o-generated sub-question annotations and on state recurrence across trajectories.
IG-Search requires none of these: it derives a query-grounded signal via counterfactual comparison, using only standard QA pairs; we discuss these methods in detail in Appendix
A
.
We evaluate IG-Search on seven QA benchmarks spanning single-hop (NQ, TriviaQA, PopQA) and multi-hop (HotpotQA, 2WikiMultihopQA, Musique, Bamboogle) settings.
With Qwen2.5-3B as the base model, IG-Search achieves an average Exact Match of 0.430, outperforming the strongest trajectory-level baseline (MR-Search) by 1.6 points and step-level method GiGPO by 0.9 points on average across benchmarks, with particularly pronounced gains on multi-hop reasoning tasks.
Experiments with Qwen2.5-7B further confirm the generalizability of our method, yielding consistent improvements across all benchmarks.
Our contributions are summarized as follows:
•
We propose IG-Search, which introduces a step-level IG reward that measures the informational contribution of each search step. IG-Search can be viewed as a
retrieval-grounded process reward
: it derives signal from the policy’s own generation probabilities conditioned on the gold answer, requiring neither a separately trained reward model nor intermediate annotations beyond standard question-answer pairs.
•
We develop per-token advantage modulation within GRPO so that different search steps receive gradient signals proportional to their informational contribution, together with stabilization mechanisms that prevent degenerate behaviors. Notably, the resulting signal remains informative even when all sampled trajectories answer incorrectly.
•
Extensive experiments on diverse QA benchmarks demonstrate that IG-Search achieves the strongest results among open-source models of comparable size at both the 3B and 7B scales, and comprehensive ablations validate the necessity of each proposed component.

## Method

We introduce IG-Search, a reinforcement learning framework that provides step-level IG rewards for retrieval-augmented reasoning.
We first review the necessary background (§
2.1
), then present the IG formulation (§
2.2
), describe how IG modulates per-token advantages in GRPO (§
2.3
), and detail the stabilization mechanisms that ensure robust training (§
2.4
).
The overall framework is illustrated in Figure
2
, and the training pipeline is summarized in Appendix
B
.
Figure 2
:
Overview of IG-Search.
Right:
The policy model generates
G
G
trajectories per question, each scored by rule-based rewards and step-level IG rewards to compute group advantages.
Left:
IG computation for search step
t
t
: the log-probability of the gold answer under the real retrieval context minus the average under
N
N
randomly sampled retrieval contexts.
2.1
Preliminaries
Trajectory Generation.
Following recent work on retrieval-augmented reasoning
[
11
,
29
]
, policy model
π
θ
\pi_{\theta}
generates reasoning trajectories by interacting with an external retriever
ℰ
\mathcal{E}
.
Each trajectory
o
=
(
τ
1
,
τ
2
,
…
,
τ
T
)
o=(\tau_{1},\tau_{2},\ldots,\tau_{T})
consists of a sequence of structured actions:
<think>
for reasoning,
<search>
for querying the search engine,
<documents>
for the content returned by the search engine,
<refine>
for distilling (by the policy) key evidence from the retrieved documents into a concise summary, and
<answer>
for producing the final answer.
The number of search cycles is not predefined but determined autonomously by the model. For each search step
t
t
, we denote the generated query as
𝐪
t
\mathbf{q}_{t}
, the retrieved documents as
𝐝
t
=
ℰ
⁡
(
𝐪
t
)
\mathbf{d}_{t}=\mathcal{E}(\mathbf{q}_{t})
, and the refinement output as
𝐫
t
\mathbf{r}_{t}
.
GRPO.
We adopt GRPO
[
26
]
as the policy optimization algorithm. For each question
q
q
, a group of
G
G
trajectories
{
o
1
,
…
,
o
G
}
\{o_{1},\ldots,o_{G}\}
is sampled from the current policy
π
θ
old
\pi_{\theta_{\text{old}}}
. Each trajectory
o
i
o_{i}
receives a scalar reward
R
i
R_{i}
, and the advantage is computed via group-level normalization:
A
^
i
=
R
i
−
mean
​
(
{
R
j
}
j
=
1
G
)
std
​
(
{
R
j
}
j
=
1
G
)
.
\footnotesize\hat{A}_{i}=\frac{R_{i}-\text{mean}(\{R_{j}\}_{j=1}^{G})}{\text{std}(\{R_{j}\}_{j=1}^{G})}.
(1)
In GRPO, this advantage
A
^
i
\hat{A}_{i}
is shared across all tokens in trajectory
o
i
o_{i}
.
Baseline Rewards.
Following AutoRefine
[
29
]
, we inherit a trajectory-level reward
R
i
R_{i}
consisting of two components: (1)
r
F1
r_{\text{F1}}
, F1 score between the predicted and gold answers; and (2)
r
ret
r_{\text{ret}}
, a retrieval-specific reward that evaluates whether the
<refine>
blocks contain the gold answer.
IG-Search retains both reward components and introduces the step-level IG signal as an additional per-token advantage modulation, as detailed in §
2.3
.
2.2
Step-Level Information Gain
The central contribution of IG-Search is a step-level reward that directly measures the informational value of each search step.
We define IG as the difference in the model’s confidence in generating the gold answer when conditioned on the real retrieved documents relative to random documents.
IG Definition.
For search step
t
t
in a trajectory, let
𝒞
t
real
\mathcal{C}_{t}^{\text{real}}
denote the full context up to and including step
t
t
, with all preceding steps retaining their original retrieved documents and refinements, i.e.,
𝒞
t
real
=
(
τ
<
t
,
𝐪
t
,
𝐝
t
,
𝐫
t
)
\mathcal{C}_{t}^{\text{real}}=(\tau_{<t},\,\mathbf{q}_{t},\,\mathbf{d}_{t},\,\mathbf{r}_{t})
,
where
τ
<
t
\tau_{<t}
denotes all preceding steps in their entirety, and
𝐪
t
\mathbf{q}_{t}
,
𝐝
t
\mathbf{d}_{t}
,
𝐫
t
\mathbf{r}_{t}
are the query, retrieved documents, and refinement at the current step
t
t
.
We construct
N
N
counterfactual contexts
{
𝒞
t
rand
,
j
}
j
=
1
N
\{\mathcal{C}_{t}^{\text{rand},j}\}_{j=1}^{N}
by replacing only the (documents, refinement) pair at step
t
t
with pairs drawn from randomly selected search steps of other questions in the same training batch, which ensures a consistent document-length distribution without additional data loading overhead.
The IG
1
1
1
Strictly speaking, Eq.
2
is a log-likelihood ratio comparing the real retrieval context against an empirical average over
N
N
random ones, evaluated at the gold answer
a
∗
a^{*}
. It is not a Shannon information gain but shares the same sign convention: positive values indicate that the real documents raise the model’s confidence in
a
∗
a^{*}
relative to uninformative retrievals. We use the term “Information Gain” for this intuitive reading; all claims in this paper refer to this pointwise quantity.
for step
t
t
is then defined as:
IG
t
=
log
⁡
π
θ
old
​
(
a
∗
∣
𝒞
t
real
)
−
1
N
​
∑
j
=
1
N
log
⁡
π
θ
old
​
(
a
∗
∣
𝒞
t
rand
,
j
)
,
\footnotesize\text{IG}_{t}=\log\pi_{\theta_{\text{old}}}(a^{*}\mid\mathcal{C}_{t}^{\text{real}})-\frac{1}{N}\sum_{j=1}^{N}\log\pi_{\theta_{\text{old}}}(a^{*}\mid\mathcal{C}_{t}^{\text{rand},j}),
(2)
where
a
∗
a^{*}
denotes the gold answer, and
π
θ
old
\pi_{\theta_{\text{old}}}
is the rollout policy used to sample the trajectories.
The real-context term
log
⁡
π
θ
old
​
(
a
∗
∣
𝒞
t
real
)
\log\pi_{\theta_{\text{old}}}(a^{*}\mid\mathcal{C}_{t}^{\text{real}})
and the
N
N
counterfactual terms can be computed highly efficiently. By stacking the real context and the
N
N
random contexts into a single batch, we obtain the log-probabilities of the gold answer for all
N
+
1
N{+}1
variants in a single forward pass. Crucially, this batched pass scores only the short gold-answer tokens (typically a few subwords) rather than generating new sequences; the resulting overhead is detailed in Appendix
H
.
When multiple valid answers exist, we compute the log-probability for each variant and average the values.
We provide a concrete example of the IG computation on a two-hop question in Appendix
K
, illustrating how IG captures the marginal informational contribution of each successive search step.
The log-probability of the gold answer is computed as the length-normalized sum of per-token log-probabilities:
log
⁡
π
θ
old
​
(
a
∗
∣
𝒞
)
=
1
|
a
∗
|
​
∑
k
=
1
|
a
∗
|
log
⁡
π
θ
old
​
(
a
k
∗
∣
𝒞
,
a
<
k
∗
)
.
\footnotesize\log\pi_{\theta_{\text{old}}}(a^{*}\mid\mathcal{C})=\frac{1}{|a^{*}|}\sum_{k=1}^{|a^{*}|}\log\pi_{\theta_{\text{old}}}(a^{*}_{k}\mid\mathcal{C},a^{*}_{<k}).
(3)
Because Eq.
3
length-normalizes by
|
a
∗
|
|a^{*}|
, all subsequent IG values (including the thresholds
δ
\delta
and
η
\eta
) are reported in
nats per answer token
, making them comparable across answers of different length.
Why against Random Documents?
A natural alternative is to compare against an empty context.
However, real and empty contexts differ not only in informativeness but also in length and positional structure, introducing a systematic bias unrelated to retrieval quality.
Drawing counterfactual documents from other questions in the same batch matches the length and structural characteristics of the real context while removing its topical relevance, so that
IG
t
\mathrm{IG}_{t}
isolates the informational contribution of retrieval.
Figure
3
confirms that the empty baseline performs worst, with its degradation mainly concentrated on multi-hop scenarios.
2.3
Advantage Modulation with IG
In GRPO, all tokens in a trajectory share identical
A
^
i
\hat{A}_{i}
(Eq.
1
).
IG-Search breaks this uniformity by modulating the advantage of query tokens based on the IG of the corresponding search step.
Concretely, let
𝒬
t
\mathcal{Q}_{t}
denote the set of token positions that belong to the search query at step
t
t
(i.e., tokens within
<search>
​
…
​
</search>
\texttt{<search>}\ldots\texttt{</search>}
).
The modulated advantage for each token at position
p
p
in trajectory
o
i
o_{i}
is:
A
~
i
,
p
=
{
A
^
i
+
α
⋅
IG
~
t
|
𝒬
t
|
,
if
​
p
∈
𝒬
t
,
A
^
i
,
otherwise
,
\footnotesize\tilde{A}_{i,p}=\begin{cases}\hat{A}_{i}+\alpha\cdot\dfrac{\widetilde{\text{IG}}_{t}}{|\mathcal{Q}_{t}|},&\text{if }p\in\mathcal{Q}_{t},\\[6.0pt]
\hat{A}_{i},&\text{otherwise},\end{cases}
(4)
where
IG
~
t
\widetilde{\text{IG}}_{t}
is the processed IG value (detailed in §
2.4
),
|
𝒬
t
|
|\mathcal{Q}_{t}|
denotes the number of tokens in the search query, and
α
\alpha
is a weighting coefficient.
The division by
|
𝒬
t
|
|\mathcal{Q}_{t}|
ensures that a search step’s total contribution to the trajectory loss equals
α
⋅
IG
~
t
\alpha\cdot\widetilde{\text{IG}}_{t}
and is therefore decoupled from the query length, which is essential to prevent the reward-hacking behavior discussed in §
2.4
.
We modulate only the query tokens instead of all tokens in the trajectory because IG directly reflects the quality of the documents retrieved by the fixed retriever, which is determined by the search query.
This formulation has two vital properties.
First, in a single trajectory, different search steps receive different gradient signals proportional to their informational contribution, enabling the model to learn which query formulations are more effective.
Second, even when all trajectories answer incorrectly, the IG term
α
⋅
IG
~
t
/
|
𝒬
t
|
\alpha\cdot\widetilde{\text{IG}}_{t}/|\mathcal{Q}_{t}|
still ensures nonzero gradients to query tokens, allowing the model to learn from the relative quality of different search steps across otherwise indistinguishable trajectories.
2.4
Stabilization Mechanisms
As observed in prior work on policy optimization and language model alignment
[
24
,
22
,
8
]
, metrics derived from the difference or ratio of raw LLM log-probabilities inherently exhibit high variance and heavy-tailed distributions.
If used directly, these extreme values and estimation noise can destabilize training or induce degenerate behaviors, similar to the unbounded implicit rewards in preference learning.
To ensure robust optimization, we process the raw
IG
t
\text{IG}_{t}
into
IG
~
t
\widetilde{\text{IG}}_{t}
through a pipeline of stabilization mechanisms.
Dead Zone Filtering.
For questions the model can answer from parametric knowledge, IG does not faithfully reflect query quality: relevant documents add little new information and yield near-zero IG, while real documents can even introduce competing facts that slightly dilute the parametric prior, producing small negative IG for well-formed queries (see Case 3 in §
3.4.3
).
In both cases the value of IG is driven by the model’s parametric knowledge rather than by the effectiveness of the query.
We therefore apply a dead zone: if
|
IG
t
|
<
δ
|\text{IG}_{t}|<\delta
, we set
IG
t
=
0
\text{IG}_{t}=0
. We use
δ
=
0.5
\delta=0.5
by default.
Asymmetric Negative Scaling.
A negative IG indicates that the actual retrieved documents are less helpful than random ones, suggesting a poor search query.
However, we observe that applying full-strength penalties for negative IG can cause the model to collapse to a degenerate strategy of never issuing search queries, thereby avoiding all negative signals.
To prevent this, we scale negative IG values by a factor
λ
<
1
\lambda<1
:
IG
t
←
{
IG
t
,
if
IG
t
≥
0
,
λ
⋅
IG
t
,
if
IG
t
<
0
.
\footnotesize\text{IG}_{t}\leftarrow\begin{cases}\text{IG}_{t},&\text{if }\text{IG}_{t}\geq 0,\\
\lambda\cdot\text{IG}_{t},&\text{if }\text{IG}_{t}<0.\end{cases}
(5)
By default, we set
λ
=
0.1
\lambda=0.1
. This asymmetry ensures that the optimal strategy is to search
and search well
, rather than to avoid searching entirely.
We retain a small nonzero
λ
\lambda
rather than setting it to zero, because fully ignoring negative signals leaves poorly formulated queries gradient-wise indistinguishable from non-query tokens; the sensitivity analysis in Figure
4
confirms that
λ
=
0
\lambda{=}0
underperforms
λ
=
0.1
\lambda{=}0.1
.
Soft Clipping.
Extreme IG values can dominate the reward signal and cause gradient instability. We apply a logarithmic soft clipping for values exceeding a threshold
η
\eta
:
IG
t
←
{
IG
t
,
if
​
|
IG
t
|
≤
η
,
sign
​
(
IG
t
)
⋅
(
η
+
log
⁡
(
1
+
|
IG
t
|
−
η
)
)
,
otherwise
.
\footnotesize\text{IG}_{t}\leftarrow\begin{cases}\text{IG}_{t},&\text{if }|\text{IG}_{t}|\leq\eta,\\
\text{sign}(\text{IG}_{t})\cdot\bigl(\eta+\log(1+|\text{IG}_{t}|-\eta)\bigr),&\text{otherwise}.\end{cases}
(6)
This preserves the ordering of extreme values while substantially reducing their magnitude. We use
η
=
3.0
\eta=3.0
by default.
Query Length Normalization.
As defined in Eq.
4
, the IG bonus is divided by the query length
|
𝒬
t
|
|\mathcal{Q}_{t}|
. Without this normalization, the model can exploit a reward hacking strategy by generating unnecessarily long queries: since each query token receives the IG bonus, longer queries accumulate larger total bonuses when the IG is positive.
The three mechanisms are applied in a fixed order to produce
IG
~
t
\widetilde{\text{IG}}_{t}
: (i) dead zone filtering zeroes out values with
|
IG
t
|
<
δ
|\text{IG}_{t}|<\delta
; (ii) asymmetric negative scaling compresses the surviving negative values by
λ
\lambda
; (iii) soft clipping bounds the remaining extreme (predominantly positive) values.
Empirically, the raw negative IG values surviving the dead zone rarely exceed
−
3
-3
nats, so after scaling by
λ
=
0.1
\lambda{=}0.1
they lie approximately within
[
−
0.3
,
−
0.05
]
[-0.3,-0.05]
, well below the soft-clipping threshold
η
=
3
\eta{=}3
.
We visualize the raw IG distribution at three training checkpoints in Appendix
I
, confirming that each mechanism addresses a substantial and distinct fraction of the search steps.
