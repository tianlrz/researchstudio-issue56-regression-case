"""
Leg A, paper-grade: the polarity certificate C(M, theta) over six published maps.

Deliverables
  D1  General lemma (symbolic + exhaustive numeric): zero-sum + nondecreasing-in-verdict
      => polarity-locked.
  D2  Per-map certificate: LOCKED at all published coefficients, or a closed-form
      escape threshold theta*(k, G).
  D3  A reproducible enumeration count per cell (this is what replaces the card's
      unsourced "1163/19345").

Binary terminal verifier. Reward only at the terminal step.
Everything is CPU-only and deterministic.
"""
import itertools, json, math

EPS = 1e-12

# ---------------------------------------------------------------- helpers
def zscore(vals):
    """Group-relative normalisation; homogeneous group -> zeros (the 0/0 convention)."""
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    if var <= EPS:
        return [0.0] * n
    sd = math.sqrt(var)
    return [(v - m) / sd for v in vals]


def episode_adv(R):
    return zscore([float(r) for r in R])


def opposes(step_val, ep_val):
    if abs(step_val) <= EPS or abs(ep_val) <= EPS:
        return False
    return (step_val > 0) != (ep_val > 0)


def rtg_table(R, T, gamma):
    return {(i, t): (gamma ** (T[i] - 1 - t)) * float(R[i])
            for i in range(len(T)) for t in range(T[i])}


def anchor_partitions(T):
    """Anchor-state bucketings, coarse to fine (the state-key grid axis)."""
    parts = {}
    # (1) singleton: no two rollouts ever share a state -> A^S == 0 by 0/0
    parts['singleton'] = [[(i, t)] for i in range(len(T)) for t in range(T[i])]
    # (2) by depth: same step index across rollouts
    d = {}
    for i in range(len(T)):
        for t in range(T[i]):
            d.setdefault(t, []).append((i, t))
    parts['by_depth'] = list(d.values())
    # (3) by depth parity: a coarser key that merges more steps
    p = {}
    for i in range(len(T)):
        for t in range(T[i]):
            p.setdefault(t % 2, []).append((i, t))
    parts['by_parity'] = list(p.values())
    # (4) all-one-bucket: the coarsest possible state key
    parts['single_bucket'] = [[(i, t) for i in range(len(T)) for t in range(T[i])]]
    return parts


# ---------------------------------------------------------------- the six maps
# Each map returns dict[(i,t)] -> step advantage, given (R, T, gamma, partition, theta).

def map_grpo(R, T, gamma, part, th):
    A_E = episode_adv(R)
    return {(i, t): A_E[i] for i in range(len(T)) for t in range(T[i])}, A_E


def map_iapo(R, T, gamma, part, th):
    """A_{i,l} = A_E_i * w_i, w_i > 0 (multiplicative positive routing)."""
    A_E = episode_adv(R)
    w = th['w']
    return {(i, t): A_E[i] * w for i in range(len(T)) for t in range(T[i])}, A_E


def map_gigpo(R, T, gamma, part, th):
    """A = A^E + omega * A^S, A^S = group-relative discounted rtg in the anchor bucket."""
    A_E = episode_adv(R)
    rtg = rtg_table(R, T, gamma)
    A_S = {}
    for bucket in part:
        for p, z in zip(bucket, zscore([rtg[p] for p in bucket])):
            A_S[p] = z
    om = th['omega']
    return {p: A_E[p[0]] + om * A_S[p] for p in rtg}, A_E


def map_sparl(R, T, gamma, part, th):
    """
    SPA-RL attribution layer: non-negative per-step progress contributions summing to
    the terminal reward, then group-relative normalisation across the step population.
    A failed rollout contributes all zeros.  th['profile'] shapes how R is split.
    """
    A_E = episode_adv(R)
    contrib = {}
    for i in range(len(T)):
        n = T[i]
        if th['profile'] == 'uniform':
            wts = [1.0 / n] * n
        elif th['profile'] == 'front':
            wts = [(n - t) for t in range(n)]
            s = sum(wts); wts = [w / s for w in wts]
        else:                                    # 'back'
            wts = [(t + 1) for t in range(n)]
            s = sum(wts); wts = [w / s for w in wts]
        for t in range(n):
            contrib[(i, t)] = wts[t] * float(R[i])
    keys = list(contrib)
    zs = zscore([contrib[k] for k in keys])
    return {k: z for k, z in zip(keys, zs)}, A_E


def map_vict(R, T, gamma, part, th):
    """VICT: A_E + lambda * clip(correction, -c, +c). Additive, signal-consuming."""
    A_E = episode_adv(R)
    lam, c, corr = th['lam'], th['c'], th['corr']
    term = lam * max(-c, min(c, corr))
    return {(i, t): A_E[i] + term for i in range(len(T)) for t in range(T[i])}, A_E


def map_cvtrl(R, T, gamma, part, th):
    """CVT-RL: A_E + a*Delta - b*hack. Additive with a free-signed counterfactual term."""
    A_E = episode_adv(R)
    a, b, D, h = th['a'], th['b'], th['Delta'], th['hack']
    term = a * D - b * h
    return {(i, t): A_E[i] + term for i in range(len(T)) for t in range(T[i])}, A_E


# ---------------------------------------------------------------- coefficient grids
def grids():
    return {
        'GRPO':   [{}],
        'IAPO':   [{'w': w} for w in (0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0)],
        'GiGPO':  [{'omega': o} for o in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 100.0)],
        'SPA-RL': [{'profile': p} for p in ('uniform', 'front', 'back')],
        'VICT':   [{'lam': l, 'c': c, 'corr': r}
                   for l in (0.1, 0.5, 1.0, 2.0)
                   for c in (0.1, 0.5, 1.0, 2.0)
                   for r in (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0)],
        'CVT-RL': [{'a': a, 'b': b, 'Delta': D, 'hack': h}
                   for a in (0.3, 0.7, 1.5)
                   for b in (0.0, 0.9)
                   for D in (-2.0, -0.5, 0.0, 0.5, 2.0)
                   for h in (0.0, 1.0)],
    }


MAPS = {'GRPO': map_grpo, 'IAPO': map_iapo, 'GiGPO': map_gigpo,
        'SPA-RL': map_sparl, 'VICT': map_vict, 'CVT-RL': map_cvtrl}


# ---------------------------------------------------------------- enumeration
LENGTH_PROFILES = {
    4: [(3, 3, 3, 3), (2, 3, 4, 5), (2, 2, 5, 5), (1, 2, 3, 6)],
    8: [(3,) * 8, (2, 3, 4, 5, 2, 3, 4, 5), (1, 2, 3, 4, 5, 6, 7, 8)],
}


def enumerate_all(G_values=(4, 8), gammas=(1.0, 0.95)):
    table = {}
    for name, fn in MAPS.items():
        for G in G_values:
            for gamma in gammas:
                cells = events = mixed = homog = 0
                witnesses = []
                for T in LENGTH_PROFILES[G]:
                    parts = anchor_partitions(T)
                    for pname, part in parts.items():
                        for R in itertools.product([0, 1], repeat=G):
                            k = sum(R)
                            A_E_chk = episode_adv(R)
                            for th in grids()[name]:
                                cells += 1
                                if k in (0, G):
                                    homog += 1
                                else:
                                    mixed += 1
                                adv, A_E = fn(R, T, gamma, part, th)
                                for p, v in adv.items():
                                    if opposes(v, A_E[p[0]]):
                                        events += 1
                                        if len(witnesses) < 3:
                                            witnesses.append(
                                                dict(G=G, gamma=gamma, T=list(T),
                                                     partition=pname, R=list(R), k=k,
                                                     theta=th, step=list(p),
                                                     A_E=round(A_E[p[0]], 6),
                                                     total=round(v, 6)))
                key = f'{name}|G={G}|gamma={gamma}'
                table[key] = dict(cells=cells, mixed_cells=mixed, homogeneous_cells=homog,
                                  counter_verdict_events=events, witnesses=witnesses)
    return table


# ---------------------------------------------------------------- closed-form threshold
def closed_form_threshold():
    """
    For an ADDITIVE map A = A_E + term, an escape needs |term| > |A_E| with opposite sign.
    With binary R and k successes out of G:
        A_E(success) = +sqrt((G-k)/k)        A_E(failure) = -sqrt(k/(G-k))
    The largest magnitude VICT's term can reach is lam*c (the clip ceiling), so:
        escape a SUCCESS step  <=>  lam*c > sqrt((G-k)/k)
        escape a FAILURE step  <=>  lam*c > sqrt(k/(G-k))
    theta*(k,G) = min of the two = the smallest lam*c at which ANY escape becomes possible.
    Verified below against the enumeration rather than asserted.
    """
    rows = []
    ok = True
    for G in (4, 8):
        for k in range(1, G):
            A_succ = math.sqrt((G - k) / k)
            A_fail = math.sqrt(k / (G - k))
            # numeric check against the actual z-scores
            R = [1] * k + [0] * (G - k)
            A_E = episode_adv(R)
            num_succ, num_fail = A_E[0], A_E[-1]
            match = (abs(num_succ - A_succ) < 1e-9 and abs(num_fail + A_fail) < 1e-9)
            ok = ok and match
            rows.append(dict(G=G, k=k,
                             A_E_success=round(A_succ, 6), A_E_failure=round(-A_fail, 6),
                             theta_star=round(min(A_succ, A_fail), 6),
                             closed_form_matches_zscore=match))
    return dict(formula="theta*(k,G) = min( sqrt((G-k)/k), sqrt(k/(G-k)) );  "
                        "an additive map escapes iff its term ceiling exceeds it",
                all_rows_match=ok, rows=rows)


def verify_threshold_against_enumeration():
    """For every (G,k) and every VICT (lam,c), does escape occur iff lam*c > theta*?"""
    mismatches, checked = [], 0
    T = (3, 3, 3, 3)
    part = anchor_partitions(T)['by_depth']
    for G in (4,):
        for R in itertools.product([0, 1], repeat=G):
            k = sum(R)
            if k in (0, G):
                continue
            th_star = min(math.sqrt((G - k) / k), math.sqrt(k / (G - k)))
            for lam in (0.1, 0.5, 1.0, 2.0, 3.0):
                for c in (0.1, 0.5, 1.0, 2.0, 3.0):
                    # best case for escape: corr saturates the clip in the flipping direction
                    escaped = False
                    for corr in (-c, c):
                        adv, A_E = map_vict(R, T, 1.0, part,
                                            {'lam': lam, 'c': c, 'corr': corr})
                        if any(opposes(v, A_E[p[0]]) for p, v in adv.items()):
                            escaped = True
                    predicted = (lam * c) > th_star + 1e-9
                    checked += 1
                    if escaped != predicted:
                        mismatches.append(dict(R=list(R), k=k, lam=lam, c=c,
                                               lam_c=round(lam * c, 6),
                                               theta_star=round(th_star, 6),
                                               escaped=escaped, predicted=predicted))
    return dict(checked=checked, mismatches=len(mismatches), examples=mismatches[:5])


if __name__ == '__main__':
    out = {}
    out['enumeration'] = enumerate_all()
    out['closed_form_threshold'] = closed_form_threshold()
    out['threshold_vs_enumeration'] = verify_threshold_against_enumeration()

    # certificate table: LOCKED iff zero counter-verdict events anywhere
    cert = {}
    for name in MAPS:
        tot = sum(v['counter_verdict_events'] for k, v in out['enumeration'].items()
                  if k.startswith(name + '|'))
        cells = sum(v['cells'] for k, v in out['enumeration'].items()
                    if k.startswith(name + '|'))
        g1 = sum(v['counter_verdict_events'] for k, v in out['enumeration'].items()
                 if k.startswith(name + '|') and 'gamma=1.0' in k)
        cert[name] = dict(total_cells=cells, total_events=tot, events_at_gamma_1=g1,
                          verdict='LOCKED (all coefficients enumerated)' if tot == 0
                          else ('LOCKED at gamma=1.0, escapes only at gamma<1'
                                if g1 == 0 else 'ESCAPES'))
    out['certificate_table'] = cert
    print(json.dumps(out, indent=1, ensure_ascii=False))
