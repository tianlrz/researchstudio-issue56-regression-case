"""
The 4-row auditable table. Faithful to the papers' own equations, quoted in
formulas_verbatim.json. No abstract proxies.

Rows attempted:
  IAPO   Eq.(2),(3),(4),(5),(6),(7)   -- can the map emit credit opposing the verdict?
  GiGPO  Eq.(3),(5),(7),(8)           -- same question, over its DECLARED ranges
  VICT   Eq.(5),(6),(7),(9)           -- blocked: delta-hat's sign convention is in Appendix D
  Shapley                             -- boundary: efficiency without sign preservation

"Counter-verdict" = a per-step/per-token advantage whose sign is strictly opposite to
that step's own rollout's terminal-verdict-derived episode advantage.
"""
import itertools, math, json

EPS_IAPO = 1e-6          # IAPO Eq.(4): "epsilon = 10^-6"
TOL = 1e-12


# ===========================================================================
# ROW 1 -- IAPO.  A_{i,l} = hatA_tau * w_i   (Eq. 7)
# ===========================================================================
def iapo_weights(phis, Ls, c, beta_plus, psi_minus, branch):
    """
    Eq.(4): z_i = (phi_i - phibar)/(sigma_phi + eps),
            m_i = L*exp(clip(z_i,-c,c)) / sum_j L_j*exp(clip(z_j,-c,c))
      with phibar = (1/L) sum_i L_i phi_i,  sigma_phi^2 = (1/L) sum_i L_i (phi_i-phibar)^2
    Eq.(5): w+_i = L*m+_i*exp(-beta+ * psi-_i) / sum_j L_j*m+_j*exp(-beta+ * psi-_j)
    Eq.(6): w-_i = m-_i
    """
    L = sum(Ls)
    phibar = sum(Li * p for Li, p in zip(Ls, phis)) / L
    var = sum(Li * (p - phibar) ** 2 for Li, p in zip(Ls, phis)) / L
    sigma = math.sqrt(var)
    z = [(p - phibar) / (sigma + EPS_IAPO) for p in phis]
    ez = [math.exp(max(-c, min(c, zi))) for zi in z]
    denom = sum(Lj * e for Lj, e in zip(Ls, ez))
    m = [L * e / denom for e in ez]
    if branch == 'negative':
        return m                                     # Eq.(6)
    num = [Li * mi * math.exp(-beta_plus * ps) for Li, mi, ps in zip(Ls, m, psi_minus)]
    d2 = sum(num)
    return [L * mi * math.exp(-beta_plus * ps) / d2 for mi, ps in zip(m, psi_minus)]


def row_iapo():
    """Exhaustive over a wide coefficient + feature grid, INCLUDING far outside defaults."""
    events = 0
    cells = 0
    min_w = float('inf')
    mass_err = 0.0
    # graph features phi come from Eq.(3): log(1 + d + d_in) and log(1 + e(1+d+d_in)) >= 0
    feature_sets = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.69, 1.10, 1.39],
        [3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0],
        [2.3, 2.3, 0.0, 4.6],
    ]
    length_sets = [[1, 1, 1, 1], [1, 5, 2, 9], [10, 1, 1, 1]]
    psi_sets = [[0.0] * 4, [0.0, 1.0, 2.0, 3.0], [5.0, 0.0, 0.0, 0.0]]
    for c in (0.0, 0.125, 0.25, 0.5, 2.0, 10.0):          # default 0.25; sweep 0.125/0.25/0.5
        for beta in (0.0, 0.05, 0.1, 0.3, 5.0, -5.0):      # default 0.05; sweep 0/.05/.1/.3
            for phis in feature_sets:
                for Ls in length_sets:
                    for psi in psi_sets:
                        for A_tau in (-2.5, -1.0, -0.3, 0.3, 1.0, 2.5):
                            branch = 'positive' if A_tau > 0 else 'negative'
                            w = iapo_weights(phis, Ls, c, beta, psi, branch)
                            cells += 1
                            min_w = min(min_w, min(w))
                            # Prop 1 mass identity: sum_i sum_{l in a_i} A = sum_i L_i*A_tau*w_i
                            mass = sum(Li * A_tau * wi for Li, wi in zip(Ls, w))
                            mass_err = max(mass_err, abs(mass - sum(Ls) * A_tau))
                            for wi in w:
                                A = A_tau * wi
                                if abs(A) > TOL and (A > 0) != (A_tau > 0):
                                    events += 1
    return dict(
        equations="Eq.(2),(3),(4),(5),(6),(7) implemented verbatim",
        cells=cells,
        counter_verdict_events=events,
        min_weight_observed=round(min_w, 12),
        max_mass_identity_error=mass_err,
        coefficient_coverage="c in {0,.125,.25(def),.5,2,10}; beta+ in {0,.05(def),.1,.3,5,-5}",
        algebraic_argument=("Eq.(4) m_i = L*exp(clip(z_i))/sum_j L_j*exp(clip(z_j)); exp>0 and the "
                            "denominator is a positive sum, so m_i>0 STRICTLY. Eq.(5) multiplies by "
                            "exp(-beta*psi)>0 and renormalises by a positive sum, so w+_i>0. Eq.(6) "
                            "w-_i=m-_i>0. Hence A_{i,l}=hatA_tau*w_i has sign(hatA_tau) for EVERY "
                            "real beta+ and c, not merely the published defaults."),
        verdict="LOCKED -- ALGEBRAIC (holds for all real coefficients, verified + proved)")


# ===========================================================================
# ROW 2 -- GiGPO.  A(a_t^i) = A^E(tau_i) + omega * A^S(a_t^i)   (Eq. 8)
# ===========================================================================
def fnorm(vals, kind):
    if kind == 'one':
        return 1.0
    n = len(vals)
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / n)


def gigpo(R, T, gamma, omega, Fkind, bucket_of):
    """Eq.(3) episode-level, Eq.(5) discounted step return, Eq.(7) anchor-group, Eq.(8) sum."""
    N = len(R)
    fe = fnorm([float(r) for r in R], Fkind)
    mE = sum(R) / N
    A_E = [((float(R[i]) - mE) / fe) if fe > TOL else 0.0 for i in range(N)]
    # Eq.(5): terminal-only reward => R_t^(i) = gamma^(T_i-1-t) * R_i
    rtg = {(i, t): (gamma ** (T[i] - 1 - t)) * float(R[i])
           for i in range(N) for t in range(T[i])}
    buckets = {}
    for key in rtg:
        buckets.setdefault(bucket_of(key), []).append(key)
    A_S = {}
    for _, members in buckets.items():
        vals = [rtg[k] for k in members]
        f = fnorm(vals, Fkind)
        mm = sum(vals) / len(vals)
        for k in members:
            A_S[k] = ((rtg[k] - mm) / f) if f > TOL else 0.0
    A = {k: A_E[k[0]] + omega * A_S[k] for k in rtg}
    return A, A_E


def row_gigpo():
    """Search the paper's DECLARED ranges: omega in R_{>=0}, gamma in (0,1], F_norm in {std,1}."""
    found = {}
    cells = 0
    length_sets = {4: [(3, 3, 3, 3), (2, 3, 4, 5), (1, 2, 4, 8)]}
    for gamma in (1.0, 0.99, 0.95, 0.9, 0.5):
        for Fkind in ('std', 'one'):
            ev = 0
            witness = None
            for T in length_sets[4]:
                for R in itertools.product([0, 1], repeat=4):
                    if sum(R) in (0, 4):
                        continue                       # homogeneous: A^E == 0
                    for omega in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0):
                        cells += 1
                        A, A_E = gigpo(R, T, gamma, omega, Fkind,
                                       bucket_of=lambda k: k[1])   # anchor = same depth
                        for k, v in A.items():
                            if abs(v) > TOL and abs(A_E[k[0]]) > TOL and (v > 0) != (A_E[k[0]] > 0):
                                ev += 1
                                if witness is None:
                                    witness = dict(R=list(R), T=list(T), gamma=gamma,
                                                   omega=omega, F_norm=Fkind, step=list(k),
                                                   A_E=round(A_E[k[0]], 6), A=round(v, 6))
            found[f'gamma={gamma},F_norm={Fkind}'] = dict(counter_verdict_events=ev,
                                                          witness=witness)
    return dict(equations="Eq.(3),(5),(7),(8) implemented verbatim",
                declared_ranges="omega in R_{>=0}; gamma in (0,1]; F_norm in {std (default), 1}",
                cells=cells, by_setting=found)


# ===========================================================================
# ROW 3 -- VICT: blocked
# ===========================================================================
def row_vict():
    return dict(
        equations="Eq.(5) sign gate, Eq.(6) q_i-signed displacement, Eq.(7) A^VICT, Eq.(9) final",
        blocked=True,
        blocking_unknowns=[
            "delta-hat_{i,j}: the fulltext says only 'the normalized value' using 'a robust group "
            "scale defined in Appendix D'. Its SIGN convention -- whether it inherits q_i or is a "
            "signed per-atom marginal -- is NOT in the cached intro+method.",
            "lambda in Eq.(9): UNSTATED in fulltext.",
            "c in Eq.(9): UNSTATED in fulltext.",
        ],
        what_is_determinable=(
            "omega_{i,t,j} = sum of beta_r with beta_r a 'fixed nonnegative relation weight' "
            "(default 1), and Z_{i,j} is a total witness weight plus smoothing, so the "
            "omega/Z factor is nonnegative. Eq.(9) applies a SYMMETRIC clip(.,-c,c), which is "
            "only meaningful if A^VICT can take either sign. Both facts are quoted, but neither "
            "pins delta-hat's sign."),
        verdict="UNDETERMINED from available text -- requires Appendix D or the released code")


# ===========================================================================
# ROW 4 -- Shapley boundary
# ===========================================================================
def row_shapley():
    """Efficiency (a conservation axiom) does NOT imply sign preservation: exhibit it."""
    # 3 players; v is a characteristic function with a genuinely harmful player.
    v = {(): 0.0, (0,): 1.0, (1,): 1.0, (2,): 0.0,
         (0, 1): 2.0, (0, 2): 0.2, (1, 2): 0.2, (0, 1, 2): 1.0}

    def val(S):
        return v[tuple(sorted(S))]

    n = 3
    phi = [0.0] * n
    for i in range(n):
        others = [x for x in range(n) if x != i]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                phi[i] += w * (val(list(S) + [i]) - val(list(S)))
    return dict(shapley_values=[round(x, 6) for x in phi],
                efficiency_check=round(sum(phi) - val(list(range(n))), 12),
                grand_coalition_value=val(list(range(n))),
                verdict=("Efficiency holds exactly (sum of shares == v(N)) while player 2's share "
                         "is NEGATIVE despite v(N) > 0: a conserving redistribution that assigns "
                         "credit OPPOSING the collective outcome. Efficiency does NOT imply "
                         "sign preservation -- classical, cited as background, not a finding."))


if __name__ == '__main__':
    out = {'IAPO': row_iapo(), 'GiGPO': row_gigpo(),
           'VICT': row_vict(), 'Shapley': row_shapley()}
    print(json.dumps(out, indent=1, ensure_ascii=False))
