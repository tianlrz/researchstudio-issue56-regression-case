# Regression Case for `microsoft/ResearchStudio#56`

Complete `idea-spark` run artifacts and extracted-formula audit shared as a regression case for [microsoft/ResearchStudio#56](https://github.com/microsoft/ResearchStudio/issues/56) (fixed in [#66](https://github.com/microsoft/ResearchStudio/pull/66)).

Only local home-directory path prefixes have been replaced with `<run_root>` / `<home>` / `<scratchpad>`; all run artifacts, outputs, and verbatim quotes are otherwise unmodified.

## Contents

- **`routing-sign-representability/`** — Main run directory (Phase 0–4, `attempt_1`, collision logs, and all three rendered idea cards under `phase4/` that passed the full pre-#66 validator suite).
  - **`routing-sign-representability/pilot_legA/formulas_verbatim.json`** — Verbatim advantage equations and predicate audit extracted from `phase0/fulltext_cache.json` for IAPO, GiGPO, VICT, SPA-RL, and CVT-RL.
  - **`routing-sign-representability/pilot_legA/`** — Follow-up verification scripts (`legA_certificate.py`, `legA_full.py`, `sparl_dualread.py`, `table4.py`) and JSON results.
  - **`routing-sign-representability/phase0/semanticscholar_phase0.json` & `ss_recent_phase0.json`** — Empty (`[]`) Semantic Scholar outputs recorded during Phase 0 without a degraded marker.
- **`agentic-rl-credit-assignment/`** — First run directory (`attempt_1` + retry through Phase 3 abandon) on the same direction, including `phase0/semanticscholar_phase0.json` (`[]`) from the Semantic Scholar rate-limiting issue.
