"""The ledger itself: which quoted numbers come from which results file.

Keys in `quotes`: "README.md" (repo) and "deck" (the submission deck, checked only
when the checker is given the deck file). Add an entry whenever a new number is
quoted; the checker fails on any mismatch.
"""
from __future__ import annotations

from causaltwin.ledger import Entry

R1, R2, HID = "regime 1 (method built here)", "regime 2 (held out)", "regime 1, confounder hidden"


def h2h(regime, method, key="matched_oracle"):
    return lambda d: d["summary"][regime][method][key]


def stress_inside(d):
    s = d["summary"].values()
    return sum(v.get("simulated_inside_90pct_range", 0) for v in s)


def stress_checked(d):
    return sum(v.get("fix_checked", 0) for v in d["summary"].values())


def curve_last(method):
    return lambda d: d["summary"]["mean_gap_to_target_pts_by_round"][method][-1]


def cm(d, prefix, monitor):
    (key,) = [k for k in d["sealed"] if k.startswith(prefix)]
    return d["sealed"][key]["summary"][monitor]["caught"]


def first_rec(d):
    return d["regimes"][0]["recommendations"][0]["fix"]


ENTRIES: list[Entry] = [
    # ---- head-to-head, one plant ----
    Entry("h2h_r1_twin_best", "results/head_to_head.json", h2h(R1, "causaltwin"), "int",
          {"README.md": ("best lever {} / 200 (sealed",),
           "deck": ()}),
    Entry("h2h_r1_shap_best", "results/head_to_head.json", h2h(R1, "shap"), "int",
          {"README.md": ("SHAP {}, Granger 10, correlation 0 (sealed",)}),
    Entry("h2h_r1_granger_best", "results/head_to_head.json", h2h(R1, "granger"), "int",
          {"README.md": ("Granger {}, correlation 0 (sealed",)}),
    Entry("h2h_r1_twin_cut", "results/head_to_head.json", h2h(R1, "causaltwin", "mean_real_cut_pct"), "0f",
          {"README.md": ("average real cut in failure probability {}%",),
           "deck": ("21% vs {}% average real cut", "on simulated plants, {}% average cut")}),
    Entry("h2h_r1_shap_cut", "results/head_to_head.json", h2h(R1, "shap", "mean_real_cut_pct"), "0f",
          {"deck": ("{}% vs 46% average real cut", "46% average cut vs {}% (SHAP)")}),
    Entry("h2h_r1_shap_worse", "results/head_to_head.json", h2h(R1, "shap", "worse_than_doing_nothing"), "int",
          {"deck": ("SHAP made failures worse on {} of 200",)}),
    Entry("sealed_r1_shap", "results/head_to_head_sealed.json", h2h(R1, "shap"), "int",
          {"README.md": ("(sealed: {}, 8, 0)",)}),
    Entry("sealed_r1_twin", "results/head_to_head_sealed.json", h2h(R1, "causaltwin"), "int",
          {"README.md": ("(sealed: {} / 200)",)}),
    # ---- 200 different plants ----
    Entry("plants_r1_twin", "results/head_to_head_plants.json", h2h("regime 1", "causaltwin"), "int",
          {"README.md": ("| {} / 200; with the confounder hidden",),
           "deck": ("{} / 200 (152 with a hidden confounder)", "Evidence {} / 200 tile")}),
    Entry("plants_hidden_twin", "results/head_to_head_plants.json", h2h(HID, "causaltwin"), "int",
          {"README.md": ("with the confounder hidden {} / 200",),
           "deck": ("196 / 200 ({} with a hidden confounder)",)}),
    Entry("plants_r1_granger", "results/head_to_head_plants.json", h2h("regime 1", "granger"), "int",
          {"README.md": ("SHAP 65, Granger {}, correlation 37",), "deck": ("Granger {}, SHAP 65",)}),
    Entry("plants_r1_shap", "results/head_to_head_plants.json", h2h("regime 1", "shap"), "int",
          {"README.md": ("SHAP {}, Granger 96, correlation 37",), "deck": ("Granger 96, SHAP {}",)}),
    Entry("plants_r2_twin", "results/head_to_head_plants.json", h2h("regime 2", "causaltwin"), "int",
          {"README.md": ("| {} / 200 | Granger 171 / 200 |",)}),
    # ---- plant-change alarm ----
    Entry("alarm_caught", "results/stale_fix.json", lambda d: d["summary"]["twin_alarm"]["detected_after_change"], "int",
          {"README.md": ("| {} caught, mechanism named on 98",),
           "deck": ("{} / 100 plant changes caught",)}),
    Entry("alarm_named", "results/stale_fix.json", lambda d: d["summary"]["equation_blamed"]["motor_temp"], "int",
          {"README.md": ("caught, mechanism named on {};",), "deck": ("the changed equation named in {}",)}),
    Entry("alarm_delay", "results/stale_fix.json", lambda d: d["summary"]["twin_alarm"]["delay_steps_median"], "0f",
          {"README.md": ("(median {} steps later)",), "deck": ("caught, median {} steps later",)}),
    Entry("alarm_false", "results/stale_fix.json", lambda d: d["summary"]["twin_alarm"]["false_alarm_unchanged_machines"], "int",
          {"README.md": ("98; {} false alarms in 100 unchanged machines",),
           "deck": ("{} / 100 false alarms on runs where nothing changed",)}),
    Entry("alarm_levels", "results/alarm_baselines.json",
          lambda d: d["results"]["full-size change (stale_fix seeds)"]["levels_window"]["caught"], "int",
          {"README.md": ("| per-sensor level monitor {} (post-hoc",),
           "deck": ("{} / 100 caught by a per-sensor level monitor",)}),
    Entry("alarm_half", "results/alarm_baselines.json",
          lambda d: d["results"]["half-size change (stress round 3 seeds)"]["twin_window"]["caught"], "int",
          {"README.md": ("| {} / 100; cumulative option",),
           "deck": ("Half-size changes: only {} of 100 caught", "caught only {} of 100 times")}),
    # ---- next experiment ----
    Entry("curve_focused", "results/experiment_curve.json", curve_last("decision-focused"), "1f",
          {"README.md": ("| {} pts from target after 6,000 steps",),
           "deck": ("{} pts from target after 6,000 test steps",)}),
    Entry("curve_rr", "results/experiment_curve.json", curve_last("round-robin"), "1f",
          {"README.md": ("| round-robin {}, random",), "deck": ("vs {} testing every lever",)}),
    Entry("curve_random", "results/experiment_curve.json", curve_last("random"), "1f",
          {"README.md": ("round-robin 7.1, random {} |",), "deck": ("and {} at random",)}),
    Entry("curve_start", "results/experiment_curve.json", curve_last("no experiments"), "1f",
          {"deck": ("(start: {})",)}),
    Entry("switchback_refuted", "results/stress_experiment.json",
          lambda d: d["summary"]["decoy_verdicts"]["no effect"], "int",
          {"README.md": ("rule out the decoy ({} / 10, never wrongly confirmed)",),
           "deck": ("{} / 10 runs where a short switchback test",)}),
    Entry("switchback_cut_before", "results/stress_experiment.json",
          lambda d: d["summary"]["mean_real_cut_before"], "pct",
          {"README.md": ("| real cut {}% → 40% after experiments",),
           "deck": ("rose from {}% to 40%",)}),
    Entry("switchback_cut_after", "results/stress_experiment.json",
          lambda d: d["summary"]["mean_real_cut_after"], "pct",
          {"README.md": ("| real cut 36% → {}% after experiments",),
           "deck": ("rose from 36% to {}%",)}),
    # ---- outside benchmarks ----
    Entry("ai4i_fixed", "results/ai4i.json", lambda d: d["verification_on_published_rules"]["no_tool_change"]["fixed_under_published_rules"], "int",
          {"README.md": ("| {} / 287 at-risk rows fixed on the published rules",),
           "deck": ("{} / 287 at-risk rows fixed",)}),
    Entry("ai4i_naive", "results/ai4i.json", lambda d: d["naive_correlation_policy"]["fixed"], "int",
          {"README.md": ("\"reduce torque 10%\": {} / 287",), "deck": ("\"Reduce torque 10%\": {}",)}),
    Entry("tep_top3", "results/tep.json", lambda d: d["splits"]["test"]["summary"]["causal"]["top3"], "int",
          {"README.md": ("| {} / 12 (5 ranked first)",), "deck": ("12 faults {} / 12 First-alarm",)}),
    Entry("tep_first_alarm_top3", "results/tep.json", lambda d: d["splits"]["test"]["summary"]["first_alarm"]["top3"], "int",
          {"README.md": ("| first alarm {} / 12 (5 first)",), "deck": ("First-alarm rule {} / 12",)}),
    Entry("tep_loudest_top3", "results/tep.json", lambda d: d["splits"]["test"]["summary"]["loudest"]["top3"], "int",
          {"README.md": ("loudest symptom {} / 12 |",)}),
    Entry("chambers_lever", "results/chambers.json", lambda d: d["effect_summary"]["twin_M2"]["I3_best_lever"], "pct",
          {"README.md": ("Same rig, 5 real single-lever experiments | {}% |",),
           "deck": ("(pre-registered, run once) {}% Plain correlation 79%",)}),
    Entry("chambers_corr_lever", "results/chambers.json", lambda d: d["effect_summary"]["corr_slope"]["I3_best_lever"], "pct",
          {"README.md": ("| plain correlation {}%, all-sensor regression 70%",),
           "deck": ("59% Plain correlation {}%",)}),
    Entry("chambers_f1", "results/chambers.json", lambda d: d["graph_summary"]["twin_M2"]["f1"], "2f",
          {"README.md": ("| F1 {} (precision 0.25, recall 0.36)",)}),
    Entry("chambers_lt_corr_lever", "results/chambers_lt.json", lambda d: d["effect_summary"]["corr_slope"]["I3_best_lever"], "pct",
          {"README.md": ("| correlation {}%, all-sensor regression 73%",),
           "deck": ("0% Plain correlation {}%",)}),
    Entry("chambers_lt_variant_lever", "results/chambers_lt.json", lambda d: d["effect_summary"]["same_step_variant_C"]["I3_best_lever"], "pct",
          {"README.md": ("| app twin 0%; variant {}% |",)}),
    # ---- checks on the fix ----
    Entry("stress_inside", "results/stress_method.json", stress_inside, "int",
          {"README.md": ("the simulator outcome fell inside it on {} of 49",),
           "deck": ()}),
    Entry("stress_checked", "results/stress_method.json", stress_checked, "int",
          {"README.md": ("inside it on 47 of {} checked",)}),
    Entry("refute_real_pass", "results/fix_checks.json", lambda d: d["summary"]["real_levers_survived"][0], "int",
          {"README.md": ("| {} / 150, 49 / 50 |",), "deck": ("{} of 150 real setpoints pass",)}),
    Entry("refute_fluke", "results/fix_checks.json", lambda d: d["summary"]["fluke_link_flagged"], "int",
          {"README.md": ("| 150 / 150, {} / 50 |",), "deck": ("{} of 50 fluke links caught",)}),
    Entry("cf_pred", "results/counterfactual.json", lambda d: d["summary"]["load"]["mean_predicted_p_avoided"], "pct",
          {"README.md": ("predicted {}%, actual 49%",), "deck": ("(pred. {}%, sim. 49%)",)}),
    Entry("cf_actual", "results/counterfactual.json", lambda d: d["summary"]["load"]["actually_avoided_rate"], "pct",
          {"README.md": ("predicted 48%, actual {}%",), "deck": ("(pred. 48%, sim. {}%)",)}),
    Entry("rec_before", "results/recommendations.json", lambda d: first_rec(d)["p_fail_before"], "pct1",
          {"README.md": ("({}% → 9.4%)",), "deck": ("Predicted risk {}% →", "{}% of steps end in a failure")}),
    Entry("rec_after", "results/recommendations.json", lambda d: first_rec(d)["p_fail_after"], "pct1",
          {"README.md": ("(18.9% → {}%)",), "deck": ("18.9% → {}%",)}),
    # ---- NASA C-MAPSS sealed sets ----
    Entry("cm_fd003_ours", "results/cmapss_v2.json", lambda d: cm(d, "A:", "ours"), "int",
          {"README.md": ("FD003 {} / 83",), "deck": ("FD003 {} vs 83",)}),
    Entry("cm_fd003_base", "results/cmapss_v2.json", lambda d: cm(d, "A:", "baseline"), "int",
          {"README.md": ("FD003 75 / {}",), "deck": ("FD003 75 vs {}",)}),
    Entry("cm_fd001_ours", "results/cmapss_v2.json", lambda d: cm(d, "B:", "ours"), "int",
          {"README.md": ("FD001 test {} / 77",), "deck": ("FD001 {} vs 77",)}),
    Entry("cm_fd001_base", "results/cmapss_v2.json", lambda d: cm(d, "B:", "baseline"), "int",
          {"README.md": ("FD001 test 76 / {}",), "deck": ("FD001 76 vs {}",)}),
    Entry("cm_fd004_ours", "results/cmapss_multi.json", lambda d: cm(d, "C:", "ours"), "int",
          {"README.md": ("FD004 {} / 208",), "deck": ("FD004 {} vs 208",)}),
    Entry("cm_fd004_strong", "results/cmapss_multi.json", lambda d: cm(d, "C:", "strong"), "int",
          {"README.md": ("FD004 241 / {}",), "deck": ("FD004 241 vs {}",)}),
    Entry("cm_fd002_ours", "results/cmapss_multi.json", lambda d: cm(d, "D:", "ours"), "int",
          {"README.md": ("FD002 test {} / 173",), "deck": ("FD002 {} vs 173",)}),
    Entry("cm_fd002_strong", "results/cmapss_multi.json", lambda d: cm(d, "D:", "strong"), "int",
          {"README.md": ("FD002 test 152 / {}",), "deck": ("FD002 152 vs {}",)}),
    # ---- scaling ----
    Entry("scale_100_minutes", "results/scaling.json", lambda d: d["by_size"]["100"]["pcmci_s"] / 60, "0f",
          {"README.md": ("discovery (one core) | n/a | n/a | n/a | 0.5 ms / 65 ms / {} min",),
           "deck": ("{} minutes at 100 sensors", "100 sensors: discovery {} min")}),
    Entry("scale_100_fdr_precision", "results/scaling.json", lambda d: d["by_size"]["100"]["precision_fdr"], "2f",
          {"README.md": ("precision {} with FDR control",), "deck": ("{} link precision at 100 sensors",)}),
    Entry("scale_100_raw_precision", "results/scaling.json", lambda d: d["by_size"]["100"]["precision"], "2f",
          {"deck": ("control ({} without)",)}),
    Entry("scale_peak_mb", "results/scaling.json", lambda d: d["peak_memory_mb"], "0f",
          {"README.md": ("Peak memory of the whole run: {} MB",), "deck": ("{} MB peak for the 100-sensor run",)}),
    # ---- scrambled-clock control ----
    Entry("scramble_r1_mean", "results/scrambled_clock.json", lambda d: d["regimes"][0]["scrambled"]["f1_mean"], "2f",
          {"README.md": ("mean link F1 {} / 0.04",)}),
    Entry("scramble_r2_mean", "results/scrambled_clock.json", lambda d: d["regimes"][1]["scrambled"]["f1_mean"], "2f",
          {"README.md": ("mean link F1 0.03 / {}",)}),
    Entry("scramble_r1_real", "results/scrambled_clock.json", lambda d: d["regimes"][0]["real"]["f1"], "2f",
          {"README.md": ("real link F1 {} / 0.95",)}),
    Entry("scramble_r1_max", "results/scrambled_clock.json", lambda d: d["regimes"][0]["scrambled"]["f1_max"], "2f",
          {"README.md": ("best draw {} / 0.20",)}),
    Entry("scramble_r2_max", "results/scrambled_clock.json", lambda d: d["regimes"][1]["scrambled"]["f1_max"], "2f",
          {"README.md": ("best draw 0.22 / {}",)}),
]
