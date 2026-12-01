# SWE-Shepherd: Advancing PRMs for Reinforcing Code Agents

paper_id: arxiv:2604.10493v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Automating real-world software engineering tasks remains a major challenge for large language models (LLMs). Tasks such as bug fixing, code modification, and test-driven development require long-horizon reasoning, interaction with large and evolving codebases, and consistent decision-making across sequences of interdependent actions. Existing LLM-based agents typically rely on handcrafted heuristics or static prompting strategies to select actions such as reading files, editing code, or executing tests. While effective in constrained settings, these approaches often lack mechanisms to evaluate intermediate decisions, leading to inefficient exploration, error propagation, and brittle solutions.
To address these limitations, we introduce
SWE-Shepherd
, a framework that operationalizes
Process Reward Models (PRMs)
for repository-level code agents. Instead of relying solely on sparse signals of final task success, SWE-Shepherd converts agent trajectories into dense, step-level supervision by assigning scalar rewards to intermediate actions according to their estimated contribution toward resolving the issue. Using trajectories collected from
SWE-Bench
, we construct a dataset of action-level reward annotations and train a lightweight reward model on top of a base LLM.
At inference time, the PRM evaluates multiple candidate actions and guides the agent toward those predicted to be more useful, enabling reward-guided search without requiring full reinforcement learning. This design positions PRMs as a practical middle ground between supervised imitation learning and RL-based optimization: they provide dense behavioral feedback while remaining simple to train and deploy.
Our goal is not only to improve task performance, but also to study whether process-level supervision can produce more efficient and interpretable decision-making in code agents. Through experiments on SWE-Bench Verified, we show that PRM guidance reduces interaction steps and alters agent behavior, while also revealing important alignment challenges between intermediate rewards and final task success.
Codebase:
https://github.com/mahirlabibdihan/swe-shepherd
Dataset:
https://huggingface.co/datasets/mahirlabibdihan/swe-prm-collection
Model:
https://huggingface.co/mahirlabibdihan/swe-shepherd-1.5b
Figure 1.
Overview of the SWE-Shepherd framework. The framework consists of six stages. (1) Training tasks are collected from SWE-Bench. (2) An LLM-based agent tries to solve the tasks by interacting with the codebase and generate solution trajectories composed of intermediate reasoning steps and actions. (3) Each intermediate step is assigned a scalar reward reflecting its contribution toward solving the task. (4) A dataset is constructed where the input text (problem description, execution history, and current action) is paired with the computed reward labels. (5) A Process Reward Model (PRM) is trained by feeding text representations from the LLM into an MLP head and optimizing with mean squared error (MSE) loss to predict step-level rewards. (6) During inference, the trained PRM guides reward-aware search, prioritizing higher-quality intermediate steps to improve problem-solving performance.

## Method

This section presents the SWE-Shepherd pipeline, covering task collection, trajectory generation, reward computation, dataset construction, process reward model training, and reward-guided inference (Figure
1
).
Task Collection
We use the SWE-Bench dataset, which contains real-world GitHub issues, repository snapshots, and test suites. Each task includes a repository, base commit, problem statement, and tests. Out of 2,294 tasks, 500 form the SWE-Bench Verified subset used for evaluation, while the remaining 1,794 tasks are used for training.
Trajectory Collection
A baseline LLM-based agent generates trajectories for each task, consisting of alternating actions (reading files, editing code, running tests) and observations (outputs, file contents, test results). These trajectories capture the agent’s reasoning and decision-making.
Reward Computation.
We assign intermediate rewards based on heuristics reflecting progress toward task resolution, including successful execution, relevant file access, target file modification, test results, and avoidance of repetitive actions. Discounted cumulative rewards capture long-term contributions.
Dataset Construction.
Trajectories and rewards are converted into supervised training samples: problem statement, recent interaction history, candidate action, and scalar reward (normalized to
[
0
,
1
]
[0,1]
). The dataset contains over 15,000 samples covering diverse tasks.
Process Reward Model Training.
The Process Reward Model (PRM) predicts the reward of candidate actions given context. Built on a pretrained language model, the final hidden token is projected to a scalar. We use qLoRA for parameter-efficient fine-tuning and train with mean squared error (MSE) loss.
Reward-Guided Inference.
During inference, the PRM scores candidate actions at each step, and the agent selects the highest-scoring action. This reward-guided selection improves decision-making without requiring reinforcement learning, continuing until the issue is resolved or a step limit is reached.
