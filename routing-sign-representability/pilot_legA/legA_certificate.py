"""
Leg A pilot: the polarity certificate.

Claim under test (from the candidate's core_claim):
  Under a binary terminal verifier, every step-credit map whose per-step term is
  (a) zero-sum over its own normalizing subset and (b) nondecreasing in the terminal
  return, is POLARITY-LOCKED at every value of its published coefficients.

Two parts:
  PART 1 - symbolic lemma (sympy): prove/refute the general statement.
  PART 2 - exhaustive enumeration over concrete published maps, counting
           counter-verdict events per cell.

A "counter-verdict event" = a step whose assigned advantage has sign strictly
opposite to its own rollout's episode-level advantage.

Nothing here needs a GPU. Zero external data.
"""
import itertools, statistics, json, sys
from fractions import Fraction as F

# ----------------------------------------------------------------------------
# PART 1 -- the general lemma, symbolically
# ----------------------------------------------------------------------------
def part1_lemma():
    import sympy as sp
    out = {}

    # A group of G rollouts with binary terminal returns R_i in {0,1}.
    # Let f(R) be the per-step term as a function of the rollout's own return,
    # holding everything else fixed. Assumptions:
    #   (A1) zero-sum:      sum_i n_i * f(R_i) = 0     (n_i = weight/count of steps)
    #   (A2) nondecreasing: f(1) >= f(0)
    # Claim: f(1) >= 0 >= f(0), i.e. sign(f(R_i)) never opposes sign(R_i - mean).
    f0, f1, k, G, n = sp.symbols('f0 f1 k G n', real=True)
    # k successes out of G, each rollout contributing n steps (n>0 cancels).
    zero_sum = sp.Eq(k * f1 + (G - k) * f0, 0)
    sol = sp.solve(zero_sum, f0)[0]          # f0 = -k*f1/(G-k)
    out['f0_from_zero_sum'] = str(sol)

    # Under A2 (f1 - f0 >= 0), with 0 < k < G (a mixed group):
    #   f1 - f0 = f1 + k*f1/(G-k) = f1 * G/(G-k) >= 0  ==>  f1 >= 0 (since G/(G-k) > 0)
    diff = sp.simplify(f1 - sol)
    out['f1_minus_f0'] = str(sp.factor(diff))
    # diff = f1*G/(G-k); with G>0 and 0<k<G the factor is strictly positive,
    # so A2 (diff >= 0) forces f1 >= 0, and then f0 = -k*f1/(G-k) <= 0.
    out['lemma'] = ("f1 - f0 = f1*G/(G-k); for 0<k<G the factor G/(G-k) is > 0, "
                    "so nondecreasing (f1>=f0) forces f1>=0, and zero-sum then forces f0<=0. "
                    "Hence a successful rollout's step term is never negative and a failed "
                    "rollout's is never positive: POLARITY-LOCKED.")

    # Sanity 1: symbolic satisfiability of the negation, with 0<k<G assumed.
    kk, GG, ff1 = sp.symbols('kk GG ff1', positive=True)
    neg = sp.And(sp.Gt(ff1 * GG / (GG - kk), 0), sp.Lt(ff1, 0))   # nondecreasing AND f1<0
    out['negation_satisfiable_symbolic'] = str(
        sp.simplify(neg.subs({GG: 8, kk: 3})))   # concrete mixed group

    # Sanity 2: brute-force counterexample hunt over a dense numeric grid.
    found = []
    for Gv in (4, 8):
        for kv in range(1, Gv):
            for f1v in [x / 20.0 for x in range(-100, 101)]:
                f0v = -kv * f1v / (Gv - kv)          # forced by zero-sum
                if (f1v - f0v) >= 0 and f1v < 0:     # nondecreasing AND negative success term
                    found.append((Gv, kv, f1v, f0v))
    out['counterexample_bruteforce'] = (
        f"{len(found)} counterexamples over {2*7*201} grid points"
        if found else f"NO counterexample over {2*7*201} grid points (lemma holds)")

    # Degenerate case the lemma does NOT cover: homogeneous groups (k=0 or k=G).
    out['degenerate_note'] = ("k=0 or k=G makes the group-relative anchor 0/0; the lemma "
                              "says nothing there, and every group-relative map emits 0.")
    return out


# ----------------------------------------------------------------------------
# PART 2 -- concrete published maps, exhaustive enumeration
# ----------------------------------------------------------------------------
def zscore(vals):
    """Group-relative normalisation. Homogeneous group -> all zeros (0/0 convention)."""
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    if var <= 0:
        return [0.0] * len(vals)
    sd = var ** 0.5
    return [(v - m) / sd for v in vals]


def episode_adv(R):
    """GRPO / episode-level group-relative advantage. Broadcast to every step."""
    return zscore([float(r) for r in R])


def gigpo_step_adv(R, T, anchor_partition, gamma):
    """
    GiGPO: A_{i,t} = A^E_i + omega * A^S_{i,t}  (omega applied by caller).
    A^S is the group-relative discounted return-to-go inside the anchor-state bucket.
    Reward only at the terminal step, so rtg_{i,t} = gamma^(T_i - t) * R_i.
    anchor_partition: list of buckets; each bucket is a list of (i, t) pairs.
    Returns dict[(i,t)] -> A^S value.
    """
    rtg = {}
    for i, Ti in enumerate(T):
        for t in range(Ti):
            rtg[(i, t)] = (gamma ** (Ti - 1 - t)) * float(R[i])
    A_S = {}
    for bucket in anchor_partition:
        vals = [rtg[p] for p in bucket]
        zs = zscore(vals)
        for p, z in zip(bucket, zs):
            A_S[p] = z
    return A_S


def iapo_step_adv(A_E_i, w):
    """IAPO: A_{i,l} = A_E_i * w_i with w_i > 0 (multiplicative positive routing)."""
    return A_E_i * w


def vict_step_adv(A_E_i, correction, lam, c):
    """VICT: A_base + lambda * clip(correction, -c, +c) -- ADDITIVE, signal-consuming."""
    return A_E_i + lam * max(-c, min(c, correction))


def counter_verdict(step_val, episode_val, eps=1e-12):
    """Step advantage strictly opposes its own rollout's episode verdict."""
    if abs(step_val) <= eps or abs(episode_val) <= eps:
        return False
    return (step_val > 0) != (episode_val > 0)


def enumerate_gigpo(G_values=(4, 8), gammas=(1.0, 0.95),
                    omegas=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
                    length_sets=((3, 3, 3, 3), (2, 3, 4, 5))):
    """
    Exhaustive over: all binary outcome patterns, two length profiles,
    a coarse-to-fine anchor partition, the omega grid, and both gammas.
    """
    results = {}
    for G in G_values:
        lens_for_G = [ls for ls in length_sets if len(ls) == G]
        if not lens_for_G:                       # extend a 4-length profile to G=8
            lens_for_G = [tuple(list(ls) * (G // len(ls))) for ls in length_sets]
        for gamma in gammas:
            cells = 0
            events = 0
            mixed_cells = 0
            homog_cells = 0
            witness = None
            for T in lens_for_G:
                # anchor partitions: (a) every step its own bucket (singletons ->
                # A^S == 0 by the 0/0 convention), (b) bucket by step index t
                # across rollouts (the "same state at same depth" idealisation).
                buckets_by_depth = {}
                for i, Ti in enumerate(T):
                    for t in range(Ti):
                        buckets_by_depth.setdefault(t, []).append((i, t))
                partitions = {
                    'singleton': [[(i, t)] for i, Ti in enumerate(T) for t in range(Ti)],
                    'by_depth': list(buckets_by_depth.values()),
                }
                for pname, part in partitions.items():
                    for R in itertools.product([0, 1], repeat=G):
                        A_E = episode_adv(R)
                        k = sum(R)
                        A_S = gigpo_step_adv(R, T, part, gamma)
                        for omega in omegas:
                            cells += 1
                            if k == 0 or k == G:
                                homog_cells += 1
                            else:
                                mixed_cells += 1
                            for i, Ti in enumerate(T):
                                for t in range(Ti):
                                    val = A_E[i] + omega * A_S[(i, t)]
                                    if counter_verdict(val, A_E[i]):
                                        events += 1
                                        if witness is None:
                                            witness = dict(G=G, gamma=gamma, T=list(T),
                                                           partition=pname, R=list(R),
                                                           omega=omega, step=(i, t),
                                                           A_E=round(A_E[i], 6),
                                                           A_S=round(A_S[(i, t)], 6),
                                                           total=round(val, 6))
            results[f'G={G},gamma={gamma}'] = dict(cells=cells, mixed_cells=mixed_cells,
                                                   homogeneous_cells=homog_cells,
                                                   counter_verdict_events=events,
                                                   first_witness=witness)
    return results


def check_failed_rollout_prefix(gammas=(1.0, 0.95, 0.5), omegas=(0.1, 1.0, 10.0, 100.0)):
    """
    The card's sharpened sub-claim: a CORRECT PREFIX STEP inside a FAILED rollout is
    unrepresentable by GiGPO at every (gamma, omega), because a failed rollout's
    return-to-go is identically zero.
    """
    findings = []
    R = [1, 0, 1, 0]            # mixed group so the episode anchor is well-defined
    T = (4, 4, 4, 4)
    buckets = {}
    for i, Ti in enumerate(T):
        for t in range(Ti):
            buckets.setdefault(t, []).append((i, t))
    part = list(buckets.values())
    A_E = episode_adv(R)
    for gamma in gammas:
        A_S = gigpo_step_adv(R, T, part, gamma)
        for omega in omegas:
            # rollout 1 is a FAILED rollout; can ANY of its steps get positive credit?
            vals = [A_E[1] + omega * A_S[(1, t)] for t in range(T[1])]
            findings.append(dict(gamma=gamma, omega=omega,
                                 failed_rollout_step_values=[round(v, 6) for v in vals],
                                 any_positive=any(v > 1e-12 for v in vals),
                                 rtg_all_zero=all(abs(A_S[(1, t)] - A_S[(1, 0)]) < 1e-12
                                                  for t in range(T[1]))))
    return findings


def enumerate_additive_escape(lams=(0.1, 0.5, 1.0), cs=(0.1, 0.5, 1.0, 2.0)):
    """
    VICT-style ADDITIVE map: does a signal-consuming additive correction escape the class?
    Correction magnitude is what decides it -- we sweep it against the episode anchor.
    """
    R = [1, 0, 1, 0]
    A_E = episode_adv(R)
    escapes = []
    total = 0
    for lam in lams:
        for c in cs:
            for corr in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
                for i in range(len(R)):
                    total += 1
                    val = vict_step_adv(A_E[i], corr, lam, c)
                    if counter_verdict(val, A_E[i]):
                        escapes.append(dict(lam=lam, c=c, correction=corr, rollout=i,
                                            A_E=round(A_E[i], 6), total=round(val, 6)))
    return dict(cells=total, escape_events=len(escapes),
                threshold_note=("escape requires lam*clip(corr,-c,c) to exceed |A_E| in "
                                "magnitude and oppose it in sign"),
                first_escapes=escapes[:5])


def enumerate_iapo(ws=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """IAPO: multiplicative positive routing. Sweep w over orders of magnitude."""
    R = [1, 0, 1, 0]
    A_E = episode_adv(R)
    events = 0
    cells = 0
    for w in ws:
        for i in range(len(R)):
            cells += 1
            if counter_verdict(iapo_step_adv(A_E[i], w), A_E[i]):
                events += 1
    return dict(cells=cells, counter_verdict_events=events)


if __name__ == '__main__':
    report = {}
    report['part1_symbolic_lemma'] = part1_lemma()
    report['part2_gigpo_enumeration'] = enumerate_gigpo()
    report['part2_failed_rollout_prefix'] = check_failed_rollout_prefix()
    report['part2_iapo'] = enumerate_iapo()
    report['part2_vict_additive'] = enumerate_additive_escape()
    print(json.dumps(report, indent=1, ensure_ascii=False))
