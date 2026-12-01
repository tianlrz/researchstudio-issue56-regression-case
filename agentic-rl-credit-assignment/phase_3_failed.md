# Terminal failure report — agentic RL credit assignment under outcome-only verifiable reward

**Status:** run abandoned. Retry budget exhausted. Attempt 1 → `revise`; one bottleneck re-diagnosis spent; attempt 2 → `abandon` (Phase 3.2, `verdict_layer: soft_judgment`).

**Envelope this was scoped to:** 2× A100 40GB, ~60 GPU-days total (≈40% of the canonical funded-single-researcher budget), Qwen3-4B-class policy, verl-style critic-free GRPO, evaluated on SWE-bench Verified + tau-bench (retail/airline).

This is a negative result. Its value is that a reader does not have to spend the 60 GPU-days rediscovering it.

---

## 1. What was attempted

### Attempt 1 — bottleneck: *existence*

**Framing** (`attempt_1/phase1/phase1_output.json`): every scheme turning a single terminal verifiable reward into per-step credit falls into one of two families, each with an *environment*-level precondition. The **contrast family** needs two rollouts of the same task to meet again at a common decision point; the **imputation family** needs a supervision source a pass/fail verdict does not supply. In SWE-bench (every edit permanently mutates a container) and tau-bench (database writes plus a stochastic LLM user simulator), rollouts diverge irreversibly at the first action. Anchor was GiGPO (`arxiv:2505.10978v3`), whose step-group membership predicate is *exact environment-state equality*: with a singleton step group the numerator `R_t − mean(group)` is identically zero, so the method silently reduces to the plain GRPO baseline while still reporting a step-level term.

**Candidate:** *Credit Without Recurrence: Terminal-Artifact Counterfactuals for Step-Level Agentic RL* (TACC). Four components: (a) last-writer provenance map from terminal-artifact units back to steps; (b) artifact-deletion counterfactual — delete the step's surviving footprint and re-query the *same* verifier, with no agent replay and no environment restore; (c) raised verifier resolution (four-level execution-trace ladder instead of pass/fail); (d) an elision channel reading the teacher-forced log-prob drop of later recorded actions.

**Phase 3.2 verdict: `revise`.** One upheld blocking finding: `c_t = V(S_T) − V(S_T \ footprint(t))` is identically zero on every trajectory whose terminal artifact leaves the verifier's test vector equal to the base commit's — the modal all-fail rollout, i.e. exactly the class the hook declared to be where step credit is *densest*. Five revision targets were issued.

### Why attempt 1's framing was retired

The revision was never executed. A targeted scoop-check (`attempt_1/phase3_collision/scoop_recheck.json`, 149 records read / 145 unique) killed the framing rather than the machinery:

- **The anchor gap sentence is false as written.** "No retrieved leaf produces a per-step credit signal that stays non-degenerate when the environment state never recurs and the trajectory prefix cannot be cheaply re-entered" — **VICT** (`arxiv:2608.28128`), **IAPO** (`arxiv:2608.24588`, evaluated on tau²-Bench, i.e. *inside* the candidate's own target environment), and the five-paper hindsight-logprob family (TurnSight `arxiv:2608.04007`, SERL, SERL-SQL, CrEST, HiMPO) all produce non-degenerate per-step credit from a single completed rollout with no state recurrence, no prefix re-entry, no critic and no gold labels. The GiGPO-singleton argument was a straw man as of mid-2026.
- **VICT additionally pre-empts the central insight**, published four days before the check: that step-credit methods "still treat the verifier that judged success as a scalar reward, discarding its internal task structure" — plus verifier-atom-to-action tracing, GRPO advantage redistribution, an abstain rule, and the identical "no critic, no process labels, no branch rollouts" positioning. Component (c) is pre-empted as an insight and (a) as an abstract move.
- **Component (d) is not novel at all**: textbook leave-one-out / occlusion context attribution (AttriBoT `arxiv:2411.15102`, LOOC, AGORA, the trajectory-attribution benchmark `arxiv:2608.06909`), and already installed inside an RL advantage by CVT-RL (`arxiv:2606.05263`) via tool-output perturbation.

Surviving clear across all 145 records: (b), and (a) in its specific overwrite-aware last-writer form. Phase 1 was re-run and recorded the retired framing as a **negative anchor** hard constraint: *do not generate anything whose pitch is "existing per-step credit degenerates to zero when environment state never recurs."*

### Attempt 2 — bottleneck: *identifiability*

**Framing** (`phase1/phase1_output.json`): every published way to *establish* that a per-step credit value tracks the step's effect on the terminal verdict obtains its ground truth by intervening and then **re-evaluating the outcome** — executed replay from a restored decision point (`arxiv:2608.19760`, licensed by prefix-restore determinism verified over 20,538 ALFWorld replay rollouts), exact restoration of a deterministic text-only history (C3, `arxiv:2603.06859`), frozen-continuation counterfactual rollouts under a doubly-robust estimator (CVT-RL), leave-one-out removal and re-scoring. The methods that actually run inside the user's envelope are precisely the ones built to avoid that requirement, and they do not measure a step's effect; they **route or predict** the existing outcome-derived scalar (VICT's Proposition 1 guarantees "verifier-backed eligibility" and explicitly disclaims causal necessity; IAPO proves mass conservation, sign preservation and uniform fallback — properties of the redistribution, not of its fidelity). So in a non-restorable, state-mutating environment a faithful assignment and an arbitrary one satisfying the same structural constraints generate identical observables. Measurement and validation share one environmental precondition, so they are available only where the cheap family is unnecessary.

**Candidate:** *Auditing Step Credit Without Replay: Artifact-Deletion Ground Truth at the Verifier's Own Resolution.* Stage A: last-writer provenance map + artifact-deletion contrast `Delta_t` at one verifier call, over a four-rung readout ladder R0 (binary) / R1 (pass fraction) / R2 (mean-of-ordinals `V_2`, the headline `r*`) / R3 (set-valued). Stage B: vary only the readout rung and report the divergence between apparent and de-confounded measurability. Stage C: grade five shipped credit families (F1 VICT-rebuild, F2 frozen-annotator, F3, F4, F5 footprint-size) against `Delta^(r)`, each gated by its own marginal-preserving shuffled control.

**Phase 3.2 verdict: `abandon`.**

---

## 2. Verdicts and the checks that triggered

### Attempt 1 (`attempt_1/phase3_critique/phase3_critique_output.json`) — `revise`, soft judgment

No hard-floor rule fired. `gap_closure_reject_check` = borderline with no lesson at `candidate_match: yes`; `anti_pattern_check` matched `audit_decomp_supervisor` but `mitigation_substantively_delivered = true` (arms D and E separately identify decomposition from signal); `falsification_structure_check` = **sound**; the paper-pointed threat was partial rather than exact-mechanism overlap.

The verdict was capped below `advance` by the upheld blocking finding, whose executed identity puts `c_t = 0` and `IDR = 0` on every rollout whose terminal test vector is unmoved — the modal all-fail rollout, precisely the regime the hook declared to be where the step-credit vector is densest. The fix was writable as a **field-level rework** of `core_mechanism` (raise `V`'s resolution to the test-execution trace the same harness call already emits; un-gate the elision channel so `Xi_t` yields a value that does not multiply `c_s`), since the finding's own salvage confirmed the provenance map and the terminal-artifact counterfactual survive intact. Two further repairable findings: `arxiv:2608.19760` already reports leg B's coverage statistic (30.5% of defined decision points with a nonzero replay contrast, model-dependent measurability) against a marginal-matched shuffled control, falsifying the "no retrieved leaf reports…" claim as written; and the lesson *"Omitting comparison against both the strongest uniform baseline and the obvious cheap alternative…"* was unmitigated because no arm tested credit proportional to surviving footprint size.

Blocking-finding disposition, attempt 1: **upheld**, no concrete flaw nameable. Formalization matched the quoted step verbatim (`V` = fraction of that instance's FAIL_TO_PASS ∪ PASS_TO_PASS tests that pass); arithmetic correct (7/10 with the full patch, 7/10 with any hunk removed, difference 0 for all three hunks and all 8 subsets); the constructed instance violated no stated premise — P1 (verifier is a function of the terminal artifact) is *what makes the identity hold*.

### Attempt 2 (`phase3_critique/phase3_critique_output.json`) — `abandon`, soft judgment

All three blocking findings upheld, so `advance` is forbidden; the question was only whether the confrontation is a field-level rework of `core_mechanism` (revise) or a redesign of *what the mechanism is* (abandon). **It is the latter, and the three findings converge on one structural hole from three directions: the candidate's per-step ground truth has no non-degenerate WITHIN-TRAJECTORY SPREAD on failed rollouts, which is the class the whole contribution is for.** Finding 1 kills the headline statistic (the rank-stability table is 0/0 at R0 on the modal class under all three declared tie conventions, so any ladder flip is confounded with a change in the averaged population). Finding 2 kills the training arm's discriminator by the same degeneracy, through the centring rather than the readout. Finding 3 shows the mechanism's R1 *is* the naive, so the declared obstacle is dissolved by a free pass-fraction readout, and what remains over a plain write log is one abstention on fully-superseded steps.

Every legal Phase 3.3 route was closed:

- `recipe_application_check.entries[1].verdict = borderline` because C02's *"hold all other axes constant"* constraint is violated **by the estimand itself**, not by a field's wording. The repair the gate's own structural requirement names — a rung-invariant estimand, or a set-valued profile contrast replacing the scalar mean-of-ordinals `V_2` as `r*` — changes what the audit measures, which is outside `tactical` field edits and outside `sub_pattern` swaps.
- The `falsification` scope is barred from touching the experiment, the metric or the claim, and the hook's rank-stability prediction **is exactly the claim that must go**.
- `gap_closure_reject_check` = borderline (no entry reaches `triggered`, so no hard floor), driven by gap 1 / C01: the "adaptive same-locus adversary" lesson is borderline-not-clear because finding 3's naive — the cheapest instrument at the same new locus — reproduces the mechanism's R1 values exactly and was never in the competitor set.
- `falsification_structure_check` = borderline (formally every requirement for `sound` was met; held down by finding 2 showing the load-bearing discriminator is provably inert on the target class).
- `anti_pattern_check.matched_pattern_id = null`; the paper-pointed threat (`openalex:W7160271972`, alias channel, structure-aware delta debugging) is independently addressable and does not fire the hard floor. Hence *soft judgment, not a mechanical floor*.

The audit's own closing line on the retry framing: the audit shape is a legitimate move and the relocation is sound, but it is not enough that a retry be more honest than its predecessor — this one's headline instrument is undefined on its own target class, and passing it forward would be the reviewer tiring, not the candidate surviving.

Two older families the pool never surfaced, flagged as **must-query before any further investment**: (i) spectrum-based fault localization / change impact analysis (the R3 rung and the failing-stack reachability contrast sit squarely inside it); (ii) surrogate endpoint validation (Prentice criterion / meta-analytic surrogate threshold) — the concurrent-validity design *is* the standard shape of that literature.

---

## 3. The three executed blocking findings (attempt 2)

All three were executed on one fully specified, stdlib-Python instance, so the arithmetic is checkable by hand.

**The instance.** One **failed** SWE-bench-like rollout, 8 steps, 5 terminal diff-line units L1..L5. Write log: `s1` writes {L1,L2}; `s2` reads; `s3` writes {L3}; `s4` rewrites {L1}; `s5` writes {L4}; `s6` runs tests; `s7` writes {L5}; `s8` rewrites {L2}. Last-writer map `lw = {L1:s4, L2:s8, L3:s3, L4:s5, L5:s7}`, so `footprint = {s3:[L3], s4:[L1], s5:[L4], s7:[L5], s8:[L2]}` and s1, s2, s6 are **unmeasurable**. Identified steps `n = 5 ≥ n_min = 4`, so the trajectory legitimately **enters** the statistic. Verifier model over tests (f1,f2 = FAIL_TO_PASS; p1,p2,p3 = PASS_TO_PASS), g ∈ {0,1,2,3}: f1 = 1 if L2 present else 2; f2 = 2 if L1 present else 1; p1 = 3 if L2 present else 2; p2 = 2 if L4 present else 3; p3 = 3. Terminal profile (1,2,3,2,3) → `V_0 = 0` (failed), `V_1 = 2/5 = 0.4`, `V_2 = 11/15 = 0.7333`.

### Finding 1 — the headline fidelity statistic is UNDEFINED (0/0) on the modal class

`Delta^(R0)` over the five identified steps = `[0.0, 0.0, 0.0, 0.0, 0.0]` — constant, because `V_0(reduced) = 0` for all five deletions (f1 and f2 never reach g = 3). Against any varying family vector (executed with F4 = [0.90, 0.10, 0.50, 0.30, 0.70]):

| tie convention | value | why |
|---|---|---|
| average-rank Spearman | **0/0** | the constant argument has zero deviation from its own mean rank 3.0 in all 5 slots |
| Kendall tau-b | **0/0** | n0 = 5·4/2 = 10 pairs; all 10 are ties in the constant argument, so ty = 10 and the denominator `sqrt((10−tx)(10−10)) = 0` |
| Goodman–Kruskal gamma | **0/0** | concordant C = 0 and discordant D = 0, so C + D = 0 |

All three are 0/0 *identically*, not numerically; no floating-point tolerance changes it. The same trajectory **is** defined at the finer rungs: `Delta^(R1) = [0, 0, −0.2, 0, +0.2]` → Spearman 0.2236 / tau-b 0.1195 / gamma 0.1429; `Delta^(R2) = [0, +0.0667, −0.0667, 0, 0]` → Spearman −0.4472 / tau-b −0.3586 / gamma −0.4286. **One trajectory contributes nothing at R0 and contributes values of opposite sign at R1 versus R2** — the exact shape a rank-stability flip would be read as evidence for, produced purely by the averaged population changing between rungs. `n_min` gates on the *count* of identified steps, never on their variance, so the contributing set is a function of the very axis being varied. Dropping the undefined trajectories does not remove the confound — *dropping is what produces it*. The degeneracy is symmetric in the family argument (IAPO's uniform fallback, GiGPO's singleton/zero-variance anchor groups add a second, family-dependent missingness channel), and it recurs in the concurrent-validity oracle: the anchor's own reported **69.5%-zero replay contrast** makes `A_replay` a constant vector on much of the pinned subset, so the one arm that could independently confirm the contested estimand cannot fire where it matters.

### Finding 2 — the training term is identically ZERO wherever `Delta` is constant

Step 9 adds `omega · (Delta_t^(r*) − mean over identified steps of Delta^(r*))` to every token of action `a_t`. With ω = 0.5, n_min = 4, n = 5 (the arm **fires**):

```
R0: Delta = [0, 0, 0, 0, 0]                      mean 0  ->  centred = [0, 0, 0, 0, 0]        ALL ZERO
R1: Delta = [0, 0, -0.2, 0, +0.2]                mean 0  ->  centred = [0, 0, -0.1, 0, +0.1]  non-zero
R2: Delta = [0, +0.0667, -0.0667, 0, 0]          mean 0  ->  centred = [0, +0.0333, -0.0333, 0, 0]
```

The R0 line is a one-line identity: **centring a constant vector at its own mean yields the zero vector**, for any constant and any ω. Consequences follow with no further computation: (1) arm D's per-token advantage equals arm A's (outcome-only GRPO) on every such trajectory; (2) permuting a constant vector *within* the trajectory returns that same constant vector, so arm P (provenance-permuted) equals arm D equals arm A there — **the falsification design's load-bearing negative control has no support on the class the contribution exists for**; (3) the flat class is rung-dependent (empty at R2 here, all five steps at R0), so the arms' effective training dose varies with `r*`, and the matched-dose protocol matches on the **fraction of non-zero step values**, which does not control the count of trajectories with non-zero within-trajectory **variance**.

This is logically independent of finding 1: `Delta_t` can be non-zero, well-measured and perfectly informative *as a level* and still contribute exactly nothing. A trajectory in which every identified step has `Delta = +0.0667` has a perfectly non-zero ground truth and produces zero gradient.

### Finding 3 — `equivalent_to_naive`: a plain write log with a pass-fraction readout reproduces the mechanism to 1e-12

The candidate declared T5 branch (i) — that the naive version rests on a premise false in this setting: *"that the readout has enough resolution to move under a single step's deletion. It does not."* Executed against an independently constructed naive, **that declaration does not hold.**

The naive is a **strict subset** of the mechanism — plain per-step write log (`footprint_naive(t)` = every unit t ever wrote), one readout `V_1` (the pass fraction the same harness report JSON already emits at zero additional execution cost, per the candidate's own premise P3), one verifier call per measured step, no provenance recovery, no ordinal rungs, no run-log parser, no R3. Simpler by three components, relaxing no constraint.

```
step   naive D^V1    mech D^R1    mech D^R2
s1        +0.2000       UNMEAS       UNMEAS
s2             --       UNMEAS       UNMEAS
s3         0.0000       0.0000       0.0000
s4         0.0000       0.0000      +0.0667
s5        -0.2000      -0.2000      -0.0667
s6             --       UNMEAS       UNMEAS
s7         0.0000       0.0000       0.0000
s8        +0.2000      +0.2000       0.0000
```

**The arithmetic that kills it:** the naive is non-zero on **3 of 6 measured steps of a FAILED rollout** (s1 +0.2, s5 −0.2, s8 +0.2), so the declared "the readout does not move" premise is simply false for the naive. And on the **five commonly-measured steps the mechanism's R1 column is identical to the naive's to 1e-12**. That identity is structural, not an artifact of this instance: `foot_naive(t)` and `foot_lw(t)` coincide for every step that is the last writer of every unit it wrote — i.e. every step except those whose writes were *entirely superseded*. The last-writer map's only behavioural effect is to move such steps from `measured` to `unmeasurable`. Here that is exactly one step, **s1**, where the naive reports a spurious +0.2 for deleting units it no longer owns and the mechanism correctly abstains. That abstention is real and is the map's genuine contribution — but it is an *increment over the naive*, not the confrontation of a declared obstacle. The candidate's stated obstacle is dissolved by rung R1, and **rung R1 is the naive**.

Worse for the headline readout: the scalar `V_2` at R2 sometimes does the *opposite* of refining — step s8 is measurable at R1 (+0.2) and exactly **zero** at R2, because a deletion moving one test 1→2 and another 3→2 cancels in the mean of ordinals.

The audit pressed hardest on this one. The obvious refutation — that reading per-test outcomes out of the report JSON is itself part of the ladder's contribution — fails on the candidate's own premise P3: the pass-fraction readout relaxes no constraint and costs nothing. The finding was run under the reading *less* favourable to itself (all-writes footprint, the cruder of the two).

---

## 4. What survived both attempts

Read faithfully from `carry_forward_for_internal_retry`.

**Positive directive** (to be carried as a *requirement*, not scoped around): any instrument at this bottleneck must produce a per-step contrast that **separates the steps of a rollout that failed for a reason no single step can undo**. Non-zero is not enough — a rank statistic consumes only the ordering, so a constant non-zero vector is exactly as silent as a zero one. And the naive to beat is now **fixed and pre-registered**: same deletion, same single verifier call, pass fraction only, plain write log.

**Salvage list (5):**

1. **The overwrite-aware LAST-WRITER PROVENANCE MAP** — correct as specified, cheap, unoccupied in the corpus, and the one component the executed dry run confirmed does real work (it refuses to score a fully-superseded step that a plain write log scores at +0.2). This plus the artifact-deletion locus is the strongest carryable object.
2. **The artifact-deletion locus itself** — editing the object the verifier reads rather than restoring the world. Sound, needs no re-execution, and is what makes the whole thing runnable in non-restorable environments.
3. **The explicit `unmeasurable` / `censored` / `pooled` accounting with no imputation** — more honest than every imputation-based instrument in the corpus.
4. **The pilot-before-training discipline of step 2**, with its reported statistic changed from the unmeasurable FRACTION to the within-trajectory **VARIANCE** of the contrast.
5. **The provenance-permutation negative control**, reported conditional on the trajectory class where it has support, with its power computed on that class.

**Discard list (5):**

1. **The scalar mean-of-ordinals `V_2` as the headline readout `r*`** — executed evidence shows it can CANCEL a step the coarser R1 resolves (a deletion moving one test 1→2 and another 3→2 has `Delta^(R2)` exactly zero).
2. **The four-rung ladder framed as nested and as the headline independent variable** — R0 ⊂ R1 holds, but the signed contrasts are not nested, and the ladder as the primary axis is what makes the averaged population rung-dependent.
3. **The median-across-trajectories rank-correlation-plus-shuffled-control statistic** as the audit's output shape.
4. **The claim that matching "the fraction of non-zero step values" across arms controls the training-dose confound.**
5. **BLOCK 2's branch (i) framing**, and BLOCK 2's structure (3) as a novelty claim — structure-aware delta debugging already prices coupled removal units and apply-failure censoring.

**Available and unexploited (recorded, unproven):** the per-test ordinal **profile as a vector** rather than the scalar mean (same zero execution cost, retains what the mean cancels; R3 already exists but is restricted to a measurability indicator); **joint / small-subset (coalition) deletions**, correctly priced as a multiplier on the deletion budget rather than as an impossibility (a failure no single step can undo may be undone by a *pair*; the pooled fallback is already a degenerate one-cell version); **contrasts that never read the graded test suite** — e.g. reachability of the deleted lines from the failing test's stack, for which the harness run log already carries a locus (costs a parser, not a verifier call); and **a narrower paper shape** than a five-family audit across a ladder.

---

## 5. User-side options

Concrete, and specific to this direction and this envelope. Ranked by honest odds.

### Option A — Keep the object, shrink the deliverable (strongest of a weak field)

Ship exactly one claim: **overwrite-aware, step-indexed last-writer attribution changes per-step measurements that a plain write log gets wrong**, measured on already-collected SWE-bench Verified / SWE-Gym and tau-bench rollouts, against the pre-registered naive (same deletion, one verifier call, pass fraction, plain write log). No training arms, no ladder, no five-family audit, no fidelity claim. The headline number is the rate at which the two instruments disagree on real rollouts and the direction of the disagreement (the naive scoring fully-superseded steps it no longer owns).

- **Cost:** essentially no GPU training. The spend is container time for deletion runs (~2 min each on SWE-bench) plus a write-log instrumentation of the harness. It fits inside ~60 GPU-days with room left over, which is the strongest thing about it.
- **Why it can work:** it is the only component executed evidence *confirmed does real work*, it is unoccupied across all 145 scoop records, and it does not depend on any statistic that was shown degenerate.
- **Where it is weak — say this out loud:** on the executed dry run the entire measured increment was **one abstention on one fully-superseded step**. If the real disagreement rate on SWE-bench rollouts is a few percent, there is no paper. It is also a measurement-tooling contribution, not a method contribution, which is thin for the ICLR/ICML/NeurIPS-class venue the run was scoped to. And the novelty boundary is narrow: against structure-aware delta debugging (`openalex:W7160271972` and descendants), **only** the step-indexed last-writer map survives — delta debugging has no notion of which agent step owns a surviving unit. Before spending anything, run the two scoop queries the audit flagged as never issued: *spectrum-based fault localization / change impact analysis*, and *Prentice-criterion surrogate endpoint validation*. Either could close this option outright.
- **Gate it:** measure the disagreement rate on ~100 pilot rollouts first. If it is near zero, stop there — that is a cheap, honest stop.

### Option B — Keep the bottleneck, change the estimand (medium odds, must be piloted before compute)

The abandon verdict is not "this bottleneck is unreachable"; it is "the scalar-mean-of-ordinals estimand has no within-trajectory spread on failed rollouts." The two named replacements are the **set-valued per-test ordinal profile** (zero extra execution cost, retains exactly the information the mean cancels — the executed s8 case) and **coalition deletions** (pairs and small subsets: a failure no single step can undo may be undone by a pair).

- **The pre-condition is non-negotiable and is now pre-registered:** the pilot statistic must be the **within-trajectory VARIANCE** of the contrast on the *failed*-rollout class, not the fraction of non-zero values, and it must be reported before any training compute is committed. Attempt 2's own text forbids the avoidance patch — no arm may restrict training or analysis to rollouts whose readout happens to move.
- **Where it is weak:** nothing measured anywhere in this run says the profile contrast actually separates steps on real SWE-bench rollouts; that is a hypothesis, not a finding. Coalition deletions multiply the container budget by the coalition count, and under ~60 GPU-days that multiplier has to be priced *before* commitment, not discovered. And a set-valued estimand makes the downstream training term harder, not easier, to insert into a trajectory-centred GRPO advantage — the centring identity in finding 2 applies to whatever scalar you eventually project the profile onto.

### Option C — Keep the direction, change the anchor gap (the strongest *untried* framing)

Two gaps from attempt 2's Phase 1 were never built on, and both are stated as properties the competitors **prove about themselves**, not as absence claims — which is what made both dead framings fragile:

- **The subtractive gap:** nothing tests whether a step's credit must be defined against the trajectory's own terminal verdict at all. IAPO proves *mass conservation and sign preservation*; VICT anchors on `A_base` with a clipped bounded correction; TurnSight preserves the original optimization direction. A conserved, sign-preserving share of the verdict **cannot represent a step whose true effect opposes its trajectory's verdict** — which is literally half the user's stated failure (a correct prefix inside a failure; a lucky or redundant step inside a success). That is a representability limit provable from the competitors' own theorems, on 2× A100, with no ground truth required.
- **The coverage/abstention gap:** no method relates its *covered fraction* to end-task gain. VICT logs coverage / sparsity / abstention as interface health and silently returns the majority of steps to the uniform advantage; CVT-RL measures at most 8 steps of a 10–50 step trajectory and imputes the rest; the anchor shows the covered fraction is endogenous to the policy and drifts by a factor of two between similar-scale models. An experiment that varies only the covered fraction and reports the end-task response is cheap and is currently nobody's.
- **Where it is weak:** the second gap is an ablation-shaped contribution and will read as such. The first needs a *target quantity other than the terminal verdict*, and the Phase 1 hard constraints bar the obvious ones as regressions: potential-based shaping invariance (1999), sum-constrained learned decomposition (RUDDER/SPA-RL), critic-approximated counterfactual baselines, axiomatic/Shapley splits, shuffled-control-as-the-whole-contribution (already the anchor's), synthetic planted effects (already cited as concurrent work by the anchor), estimator-diagnostic-as-the-whole-contribution, and variable-length credit units (a 1999–2000 move).

### Option D — Non-test-suite contrasts (weak; scoop-check first)

Reachability of deleted lines from the failing test's stack, using the locus the harness run log already carries. Costs a parser, not a verifier call, and sidesteps the saturated-verdict problem entirely. **This is weak as a research contribution**: it lands squarely inside spectrum-based fault localization / change impact analysis, a decades-old named family the collision pool never queried. Do not invest before that query returns.

### Option E — Drop the direction (a legitimate choice, stated honestly)

Two independent framings — *existence* (attempt 1) and *identifiability* (attempt 2) — died against the same underlying fact: **the terminal verifiable readout has no within-trajectory spread on the failed rollouts that carry the research question, and everything cheap enough to run in ~60 GPU-days routes an already-realized scalar rather than measuring anything.** The measurement family that does measure (executed replay, C3, CVT-RL) is priced out twice over: it needs restore-and-re-execute, which SWE-bench containers make expensive and tau-bench's stochastic LLM user simulator makes ill-defined, and CVT-RL's own budget (4 intervention families × K=4 continuations × ≤8 selected steps per trajectory, plus a critic and two nuisance models) does not fit 2× A100 40GB at ~60 GPU-days — roughly 40% of a standard single-researcher envelope. If the goal is a top-tier *method* paper on credit assignment in this exact envelope, the honest odds are poor, and the field is moving fast enough (VICT and IAPO both landed inside this run's window) that framings decay in weeks. If the goal is a defensible artifact, Option A is the only thing this run produced that survived execution.

### Whatever the next run does, these are now closed

- The naive to beat is **fixed**: same deletion, same single verifier call, pass fraction only, plain write log. Any new mechanism must beat it *on real trajectories*, not by construction.
- No arm, and no analysis, may be restricted to rollouts whose readout happens to move.
- Matched-dose controls must be stated on the **within-trajectory variance** of the step term, never on the fraction of non-zero values.
- Do not pitch "existing per-step credit degenerates to zero when environment state never recurs" (retired negative anchor: VICT, IAPO, HCAPO, TurnSight, CRAFT).
- Any statistic on the anchor `arxiv:2608.19760` must be reported across a grid over its unpinned parameters (admissibility/distinctness predicate, tie convention, reliability correction, dose-matching construction), never at a single assumed setting.
