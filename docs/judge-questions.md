# Hard questions about CausalTwin, answered from our own results

These are the questions we asked ourselves while building it. Each answer points to the file that backs it. Every number here also appears in the README, where `python scripts/check_numbers.py` re-reads it from `results/*.json`.

**1. Isn't this just correlation with extra steps?**
On the simulated plant, the sensor most correlated with failures is the cooling fan, which has no effect. Lagged correlation picks it on all 200 noise replicates and cuts failures by 0%; CausalTwin's pick cuts them by 46% on average (`results/head_to_head.json`). To check that the graph comes from timing between sensors and not from each sensor's own shape, we scrambled the clock of every sensor: the same engine's link F1 falls from 0.89 to 0.03 (pre-registered, `docs/scrambled-clock-preregistration.md`, `results/scrambled_clock.json`).

**2. Your clean wins are on a simulator you wrote. Why should we believe any of it?**
You should believe exactly what the README's win/tie/lose table says, and no more. The simulator has a known answer, which is the only way to score "did it pick the right change". We reduced the home advantage three ways: 200 different plants with randomised coefficients (196 / 200, pre-registered and run once), a sealed re-run with the method frozen at commit `421f126` (200 / 200), and outside data. Outside our simulator the record is mixed and the README says so: a tie on Tennessee Eastman, losses or splits on NASA C-MAPSS, and losses on two real lab rigs.

**3. Why did you lose on real lab hardware?**
On the Causal Chambers wind tunnel the levers were moved at random, so plain correlation is already causal there; it picked the right lever 79% of the time against our 59%. On the light tunnel the light responds within the same logging step, which our app's twin does not model (it only learns links with a delay), so it found almost nothing (0%). Both tests were written down before the single run (`docs/causal-chambers-preregistration.md`, `docs/causal-chambers-light-tunnel-preregistration.md`).

**4. Is AI4I 2020 real factory data?**
No. It is a synthetic dataset whose generator rules are published. We use it to check that the twin recovers known failure thresholds and fixes rows under those rules (282 / 287 at-risk rows, against 109 for "reduce torque 10%"). It is not evidence about a real plant.

**5. What happens when the true cause is not measured?**
On 200 different plants with the confounder hidden, the right lever drops from 196 to 152. The app then proposes a switchback test: it ruled out the look-alike sensor on 8 of 10 machines and never wrongly confirmed it, but it barely improved the size of the fix (real cut 36% to 40% against a 50% target). A slow, delayed hidden cause is a known miss: with the slow ambient-temperature confounder hidden, the twin's pick was wrong on 26 of 100 plants and no structure check fired on any of them (README, "What they miss"; red-team scripts in `scripts/redteam/`).

**6. How honest is the 90% range?**
The simulator outcome fell inside it on 47 of 49 checked stress-test runs. It only covers noise in the data. If the twin's structure is wrong, the range can be tight and wrong, which is why the structure checks run beside it.

**7. What does the stale-fix alarm actually catch?**
A change in a relationship, such as the coolant losing half its effect. It caught 99 of 100 such changes (median 149 steps), named the changed equation in 98, with 5 false alarms in 100 unchanged runs. A per-sensor level monitor caught 8. It is weak on changes half that size (37 / 100), and on NASA engine wear a plain level monitor is as good or better, because wear moves sensors along the relationships the twin already knows.

**8. Does a language model make any decision?**
No. Discovery, the twin, the fix and every check are statistics and linear equations. The optional Twin Analyst only phrases answers from seven read-only twin tools, and every number in its reply is matched against the tool output; without an API key it falls back to templates.

**9. Did you tune on the test sets?**
The sealed and pre-registered runs were each run once, with the protocol committed before the run (`docs/*-preregistration.md`, git history shows the order). Where we changed something after seeing a result, the README labels it post hoc.

**10. How do we know the numbers in the README and deck are not stale?**
`python scripts/check_numbers.py` re-reads 61 quoted numbers from `results/*.json` and fails if any differs (`--deck` checks the submission deck too). It runs in the test suite (`tests/test_ledger.py`).

**11. Does it scale?**
Live decisions do: what-if and smallest fix stay under 0.1 s at 100 sensors. Discovery is the limit: 19 minutes at 100 sensors on one core, with link precision 0.97 once false-discovery-rate control is on. Hosting is the other limit: the free Render tier serves roughly 5 to 20 people and takes 1 to 2 minutes to wake up.

**12. What would a real plant need to provide?**
Sensor logs at a steady interval in which the setpoints actually moved (if a lever never moved, the logs cannot confirm its effect and the app says so), a failure or KPI signal, and permission to run a short switchback test when the data cannot decide. Until it has been tried on a real plant, treat it as a decision aid with its evidence shown, not an autopilot.

**13. Was this built during the hackathon?**
Yes. The repository history starts on 1 Dec 2026. Claude Code was used as an AI coding assistant, as disclosed in the README.
