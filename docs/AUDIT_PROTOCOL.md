# Audit protocol

A checklist for deciding whether a reported gain in a paired model comparison (frame selector, injected evidence, router, or any other single design choice) can be credited to that choice. Each step names the experiment in the paper that motivated it and the function in this repository that implements it.

## 1. Change one decision

Fix the backbone, frame budget `K`, prompt, grader and item set. Vary one decision only, and write down what still differs between the arms (candidate pool, anchors, development subset). In the paper, cascade vs. uniform still differs in candidate pool and uniform anchors, so it compares pipelines, not selection rules alone.

## 2. Use the full item set and paired statistics

Score both arms on the same items and build the 2x2 table. Only discordant pairs (`b`, `c`) carry information.

- Exact McNemar test and paired bootstrap interval: `mcnemar_exact_p`, `bootstrap_ci` in [`scripts/stats_analysis.py`](../scripts/stats_analysis.py).
- If the items come in groups (three questions per video), resample the groups as well; the paper's video-clustered SE is at most 1.02x the item-level SE.
- Example from the paper: `b=22`, `c=15`, `n=200` gives +3.5 pt, exact `p=0.32`.

## 3. Compute the minimum detectable effect before trusting a small set

`mde_paired` gives the smallest paired difference the set can detect at 80% power. At `n=200` it is 8.3 to 10.4 pt for the paper's contrasts, larger than the +1 to +5 pt typically reported. A non-significant result below the MDE is uninformative.

## 4. Test equivalence to claim "no difference"

A non-significant p-value does not show equality. Choose a margin `delta` in advance and require the 90% interval to lie inside `(-delta, +delta)`: `tost_equivalent`. The paper uses 5 pt and also reports 3 pt, where no selector passes.

## 5. Check subset stability

Draw many random subsets of the size you plan to report and count how often the sign of the effect flips: [`scripts/subset_stability.py`](../scripts/subset_stability.py). In the paper, 35.8% of 20,000 random 200-item subsets flip the sign of the full-set effect.

## 6. Verify each arm changes what it claims

Log, per arm and per item, whether the intervention happened.

- Number of items that received injected text, and its length. The paper's anomaly-domain "+ASR" arms injected nothing: no transcript existed, the injected length was zero for all 400 questions, and there were 0 discordant pairs against the plain cascade. Their +4.0 and +3.5 pt over uniform were therefore the cascade's frame-selection effect, not ASR.
- Whether every planned tool ran. A shot-boundary proposer was skipped because its package was not installed, and nothing failed. The router now warns.
- Whether an LLM planner executed the plan it wrote (it swapped aligners in 113 of 200 plans).

An arm with zero discordant pairs against its baseline did not run its intervention.

## 7. Control placement and format

Where injected text sits in the prompt changes the result. Fix one layout and, if a placement is varied, label it post hoc and unadjusted. Appended ASR text lowered XD-Violence accuracy by 10 pt; the same text before the question did not.

## 8. Separate the model from the mechanism

When an arm also swaps the model, run the same model with the mechanism removed. In the paper, routing MUSIC-AVQA questions to an audio-visual expert (VideoLLaMA2-AV) raised accuracy by +15.1 pt over an audio-blind model (Qwen2-VL-7B). The same expert with the soundtrack replaced by silence kept 92% of that gain, so only about 1.3 pt is attributable to audio. A mismatched soundtrack is a useful third arm: it scored 3.4 pt below silence, which shows the expert does use audio even though most of the gain comes with the model.

## 9. Use a fair baseline

Test baselines that could be weak by construction. At `K=1`, a middle-frame uniform baseline beat a first-frame one by 5.1 pt, enough to produce an apparent gain.

## 10. Report scope

State which parts of a port are reimplemented, which contrasts were chosen after seeing results, and what was not tested. See [CAVEATS.md](CAVEATS.md).

## Minimal workflow

```bash
python scripts/stats_analysis.py       # paired tests, intervals, equivalence, MDE
python scripts/subset_stability.py     # sign-flip rate over random subsets
python scripts/replay_paper_stats.py   # recompute every number in the paper
```
