import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin import simulator
from causaltwin.baselines import lagged_correlation_parents
from causaltwin.discovery import edge_set, parents_of, run_pcmci, score


def _data():
    return simulator.simulate(simulator.SimConfig()), simulator.truth_dict()


def test_simulator_deterministic_and_labelled():
    a, truth = _data()
    b = simulator.simulate(simulator.SimConfig())
    assert a.equals(b)
    assert "SIMULATED" in truth["data_label"]
    assert len(a) == truth["T"]


def test_naive_baseline_falls_for_decoy():
    df, truth = _data()
    base = lagged_correlation_parents(df[truth["variables"]], truth["kpi"])
    assert bool(base.loc[base.source == truth["decoy"], "flagged"].iloc[0])


def test_pcmci_rejects_decoy_and_recovers_regime1():
    df, truth = _data()
    r1 = df[truth["variables"]].iloc[: truth["regime_change_t"]]
    res = run_pcmci(r1, tau_max=3, alpha=0.01)
    kpi_parents = parents_of(res["edges"], truth["kpi"])
    assert truth["decoy"] not in kpi_parents
    assert set(truth["true_causes_of_kpi"]) <= set(kpi_parents)
    true_edges = {(e["source"], e["target"], e["lag"]) for e in truth["regimes"][0]["edges"]
                  if not e["self_lag"]}
    s = score(edge_set(res["edges"]), true_edges)
    assert s["recall"] >= 0.9


def test_intervention_on_decoy_does_nothing_and_real_cause_works():
    from causaltwin import twin
    df, truth = _data()
    seg = df.iloc[: truth["regime_change_t"]]
    edges = [(e["source"], e["target"], e["lag"]) for e in truth["regimes"][0]["edges"]]
    scm = twin.fit_scm(seg[truth["variables"]], edges)
    assert abs(twin.total_effect(scm, truth["decoy"], truth["kpi"])) < 1e-9
    assert twin.total_effect(scm, "load", truth["kpi"]) > 0.3


def test_ai4i_rules_learned_and_fixes_verified():
    from causaltwin import ai4i
    df = ai4i.load(Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv")
    assert ai4i.check_counts(df)["ok"]
    learned = ai4i.learn_rules(df)["learned"]
    for k in ("hdf_dT", "hdf_speed", "pwf_low", "pwf_high", "osf_L"):
        assert abs(learned[k] - ai4i.PUBLISHED[k]) / ai4i.PUBLISHED[k] < 0.01
    fx = ai4i.fix_table(df, learned)
    v = ai4i.verify_fixes(df, fx)["no_tool_change"]
    assert v["fixed_under_published_rules"] == v["fix_found"] >= 0.95 * len(fx)


def test_fdr_control_drops_links_but_keeps_true_causes():
    df, truth = _data()
    r1 = df[truth["variables"]].iloc[: truth["regime_change_t"]]
    plain = run_pcmci(r1, tau_max=3, alpha=0.01, exogenous=truth["exogenous"])
    fdr = run_pcmci(r1, tau_max=3, alpha=0.01, exogenous=truth["exogenous"], fdr_method="fdr_bh")
    assert edge_set(fdr["edges"]) <= edge_set(plain["edges"])
    kp = parents_of(fdr["edges"], truth["kpi"])
    assert set(truth["true_causes_of_kpi"]) <= set(kp) and truth["decoy"] not in kp


def test_scaling_results_are_consistent():
    import json
    r = json.loads((Path(__file__).resolve().parents[1] / "results" / "scaling.json").read_text())
    for n, row in r["by_size"].items():
        assert row["recall"] == 1.0 and row["recall_fdr"] == 1.0
        assert row["precision_fdr"] >= row["precision"]
        assert row["found_links_fdr"] <= row["found_links"]
    sizes = sorted(int(k) for k in r["by_size"])
    times = [r["by_size"][str(k)]["pcmci_s"] for k in sizes]
    assert times == sorted(times)                     # discovery cost grows with sensors
    assert max(row["smallest_fix_s"] for row in r["by_size"].values()) < 1.0  # live part stays fast
