"""AI4I 2020 (real, UCI, CC BY 4.0): learn the failure rules from data, check them
against the published generator rules, recommend the smallest fix per machine,
and compare with a correlation-driven policy. Writes results/ai4i.json."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from causaltwin import ai4i  # noqa: E402

t0 = time.perf_counter()
df = ai4i.load(ROOT / "data" / "ai4i2020.csv")
counts = ai4i.check_counts(df)
assert counts["ok"], counts
rules = ai4i.learn_rules(df)
t_learn = time.perf_counter() - t0
fx = ai4i.fix_table(df, rules["learned"])
t_fix = time.perf_counter() - t0 - t_learn
ver = ai4i.verify_fixes(df, fx)
naive = ai4i.naive_policy(df, fx)
corr = ai4i.correlation_vs_mechanism(df)

pos = fx[(fx.fix_speed_pct > 0) | (fx.fix_torque_pct > 0)]
out = {
    "data": "REAL - AI4I 2020 Predictive Maintenance, UCI ML Repository, CC BY 4.0",
    "counts": counts, "learned_vs_published": ai4i.compare(rules["learned"]),
    "rule_f1": {k: float(v) for k, v in rules["f1"].items()},
    "at_risk_machines": int(len(fx)),
    "at_risk_actual_failures": int(fx.actual_failure.sum()),
    "fixes_found": int(fx.fix_cost.notna().sum()),
    "median_fix_cost_pct": float(fx.fix_cost.median()),
    "fixes_needing_an_increase": int(len(pos)),
    "verification_on_published_rules": ver,
    "naive_correlation_policy": naive,
    "correlation_with_failure": corr.to_dict(orient="records"),
    "examples": [ai4i.sentence(r) for r in fx.dropna(subset=["fix_cost"]).head(5).to_dict("records")],
    "runtime_s": {"learn_rules": round(t_learn, 2), "fix_all": round(t_fix, 2)},
}
(ROOT / "results").mkdir(exist_ok=True)
fx.to_csv(ROOT / "results" / "ai4i_fixes.csv", index=False)
(ROOT / "results" / "ai4i.json").write_text(json.dumps(out, indent=2, default=float))
print(pd.DataFrame(out["learned_vs_published"]).to_string(index=False))
for k in ("at_risk_machines", "at_risk_actual_failures", "fixes_found", "median_fix_cost_pct",
          "fixes_needing_an_increase", "verification_on_published_rules", "naive_correlation_policy",
          "runtime_s"):
    print(k, out[k])
print(corr.to_string(index=False))
print("\n".join(out["examples"]))
