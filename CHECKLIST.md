# VideoRouteAudit Checklist

**Version 1.0 (2026-12-20)** · Shih-Yao Lin · [changes](CHANGELOG.md) · [suggest a change](https://github.com/mikeslin-ir/long-video-qa-audit/issues/new?template=checklist-suggestion.yml)

Six checks to run before you credit a gain to a new frame selector, injected evidence, router, or any other single design choice. They summarize what our audit of long-video QA found ([WACV 2027 paper](#how-to-cite)). Each check names the experiment that motivated it and the code that implements it. We think they apply to other paired model comparisons, but we have only tested them on long-video QA.

| # | Check | Example from the paper |
|---|---|---|
| 1 | Change one decision | cascade vs. uniform still differs in candidate pool and anchors |
| 2 | Paired test on the full set | 22 vs. 15 discordant items, n=200: +3.5 pt, p=0.32 |
| 3 | Know your detectable effect | n=200 detects only gains above 8–10 pt |
| 4 | Use equivalence to claim "same" | all five selectors within ±5 pt of uniform, none within ±3 |
| 5 | Check each arm really ran | the "+ASR" arms injected text into 0 of 400 items |
| 6 | Separate model from mechanism | the audio expert kept 92% of its gain with the sound silenced |

Further checks 7–10 are below.

## Run it on your own comparison

Give `audit_gain.py` one file per arm with an item id and a 0/1 correct value (CSV or JSONL). It computes checks 2–4 and 7, flags an arm that changed no answers, and lists the checks you answer by hand.

```bash
python audit_gain.py baseline.csv variant.csv                       # columns: id, correct
python audit_gain.py base.jsonl var.jsonl --id-col qid --correct-col ok --group-col video_id
```

Use `--group-col` when items share a source (several questions per video), `--margin` to set the equivalence margin in points (default 5), and `--subset` for the subset size in check 7 (default 200). The script needs only `numpy` and `scipy`. On the paper's full-bucket cascade vs. uniform contrast it reports +1.2 pt, 95% CI [−1.7, +4.1], equivalent within ±5 pt.

For coding agents (GitHub Copilot, Claude Code and others that read `SKILL.md` files), the same checklist is packaged as a skill in [`agent-skills/videorouteaudit-checklist/`](agent-skills/videorouteaudit-checklist/SKILL.md). Copy that folder into your agent's skills directory, for example `~/.copilot/skills/`, `~/.claude/skills/`, or `.github/skills/` in your own repository.

## Core checks

### 1. Change one decision

Fix the backbone, frame budget `K`, prompt, grader and item set. Vary one decision only, and write down what still differs between the arms (candidate pool, anchors, development subset). In the paper, cascade vs. uniform still differs in candidate pool and uniform anchors, so it compares pipelines, not selection rules alone.

### 2. Paired test on the full set

Score both arms on the same items and build the 2x2 table. Only discordant items (one arm right, the other wrong) carry information. Use the exact McNemar test and a paired bootstrap interval. If items come in groups (three questions per video), resample the groups; in the paper the video-clustered SE is at most 1.02x the item-level SE.

Example: 22 items only the variant answers correctly, 15 only the baseline, `n=200`: +3.5 pt, exact `p=0.32`. Not significant.

### 3. Know your detectable effect

The minimum detectable effect (MDE) is the smallest paired difference the item count can detect at 80% power: `(z_{1-α/2} + z_{1-β}) * sqrt(q / n)`, where `q` is the discordance rate. At `n=200` it is 8.3 to 10.4 pt for the paper's contrasts, larger than the +1 to +5 pt typically reported. A non-significant result below the MDE says nothing either way.

### 4. Use equivalence to claim "same"

A non-significant p-value does not show that two methods are equal. Choose a margin `δ` in advance and require the 90% interval to lie inside `(−δ, +δ)` (two one-sided tests). The paper uses 5 pt, and also reports 3 pt, where no selector passes.

### 5. Check each arm really ran

Log, per arm and per item, whether the intervention happened.

- Count the items that received injected text, and its length. In the paper, the anomaly-domain "+ASR" arms injected nothing: no transcript existed, the injected length was zero for all 400 questions, and there were 0 discordant items against the plain cascade. Their +4.0 and +3.5 pt over uniform were the cascade's frame-selection effect, not ASR.
- Confirm that every planned tool ran. A shot-boundary proposer was skipped because its package was not installed, and nothing failed. The router now warns.
- Confirm that an LLM planner executed the plan it wrote. Ours swapped aligners in 113 of 200 plans.

An arm with zero discordant items against its baseline did not run its intervention.

### 6. Separate model from mechanism

When an arm also swaps the model, run the same model with the mechanism removed. In the paper, routing MUSIC-AVQA questions to an audio-visual expert (VideoLLaMA2-AV) raised accuracy by +15.1 pt over an audio-blind model (Qwen2-VL-7B). The same expert with its soundtrack replaced by silence kept 92% of that gain, so only about 1.3 pt is attributable to audio. A mismatched soundtrack is a useful third arm: it scored 3.4 pt below silence, which shows the expert does use audio even though most of the gain comes with the model.

## Further checks

### 7. Check subset stability

Draw many random subsets of the size you plan to report and count how often the sign of the effect flips. In the paper, 35.8% of 20,000 random 200-item subsets flip the sign of the full-set effect (`scripts/subset_stability.py`).

### 8. Control placement and format

Where injected text sits in the prompt changes the result. Fix one layout and, if a placement is varied, label it post hoc and unadjusted. Appended ASR text lowered XD-Violence accuracy by 10 pt; the same text before the question did not.

### 9. Use a fair baseline

Test baselines that could be weak by construction. At `K=1`, a middle-frame uniform baseline beat a first-frame one by 5.1 pt, enough to produce an apparent gain.

### 10. Report scope

State which parts of a port are reimplemented, which contrasts were chosen after seeing results, and what was not tested. See [docs/CAVEATS.md](docs/CAVEATS.md).

## Reporting rules

- Say "equivalent within ±δ", not "no effect", and only when check 4 passes.
- Below the MDE, say "not established", not "no effect".
- Quote the paired difference with its interval and the discordant counts, not only the two accuracies.
- Do not attribute a gain to a mechanism without check 6.

## Suggestions and updates

This checklist is a living document. If a check is missing, unclear, or wrong for your setting, [open a suggestion](https://github.com/mikeslin-ir/long-video-qa-audit/issues/new?template=checklist-suggestion.yml) or email mikeslin.research@gmail.com. Accepted changes are listed in [CHANGELOG.md](CHANGELOG.md) with the version number.

## How to cite

Please cite the paper and give the checklist version you used, for example "VideoRouteAudit Checklist v1.0".

```bibtex
@inproceedings{lin2027longvideoaudit,
  author    = {Lin, Shih-Yao},
  title     = {Where Do Reported Long-Video {QA} Gains Come From? A Controlled Audit of Frame Selection, Evidence Injection, and Expert Routing},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
}
```

## License

The text of this checklist is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may copy and adapt it with attribution to "VideoRouteAudit Checklist, Shih-Yao Lin". The code, including `audit_gain.py`, is under the MIT [LICENSE](LICENSE).
