# VideoRouteAudit Checklist

*Attributing reported gains in AI systems*

**Version 1.0.1 (2026-12-20)** · Shih-Yao Lin · [changes](CHANGELOG.md) · [suggest a change](https://github.com/mikeslin-ir/long-video-qa-audit/issues/new?template=checklist-suggestion.yml)

Six checks to run before you credit a gain to a new frame selector, injected evidence, router, or any other single design choice. They summarize what our audit of long-video QA found ([WACV 2027 paper](#how-to-cite)). Each check names the experiment that motivated it and the code that implements it. The statistical checks use established methods (see [Related guidance](#related-guidance)); what the audit adds is checking that each intervention actually ran and separating a better model from a better mechanism. We think the checks apply to other paired model comparisons, such as retrieval, tool calling or routing, but we have only tested them on long-video QA. Completing the checklist does not guarantee that a gain is causal.

| # | Check | Example from the paper |
|---|---|---|
| 1 | Change one decision | cascade vs. uniform still differs in candidate pool and anchors |
| 2 | Paired test on the full set | 22 vs. 15 discordant items, n=200: +3.5 pt, p=0.32 |
| 3 | Know your detectable effect | at n=200 the detectable effect was 8–10 pt |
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

Use `--group-col` when items share a source (several questions per video), `--margin` to set the equivalence margin in points (default 5), and `--subset` for the subset size in check 7 (default 200). Correctness must be 0/1 or true/false and each id must appear once per file; anything else stops with an error rather than being read as 0. The script needs only `numpy` and `scipy`. On the paper's full-bucket cascade vs. uniform contrast it reports +1.2 pt, 95% CI [−1.7, +4.1], equivalent within ±5 pt.

For coding agents (GitHub Copilot, Claude Code and others that read `SKILL.md` files), the same checklist is packaged as a skill in [`agent-skills/videorouteaudit-checklist/`](agent-skills/videorouteaudit-checklist/SKILL.md). Copy that folder into your agent's skills directory, for example `~/.copilot/skills/`, `~/.claude/skills/`, or `.github/skills/` in your own repository.

## Core checks

### 1. Change one decision

Fix the backbone, frame budget `K`, prompt, grader and item set. Vary one decision only, and write down what still differs between the arms (candidate pool, anchors, development subset). In the paper, cascade vs. uniform still differs in candidate pool and uniform anchors, so it compares pipelines, not selection rules alone.

### 2. Paired test on the full set

Score both arms on the same items and build the 2x2 table. For 0/1 correctness, the paired difference is `(b − c) / n` and the exact McNemar test uses only the discordant items `b` and `c` (one arm right, the other wrong); concordant items still set `n`. Report the paired difference with a paired bootstrap interval. If items come in groups (three questions per video), resample whole groups; in the paper the video-clustered SE is at most 1.02x the item-level SE.

Example: 22 items only the variant answers correctly, 15 only the baseline, `n=200`: +3.5 pt, exact `p=0.32`. Not significant.

### 3. Know your detectable effect

The minimum detectable effect (MDE) is the smallest paired difference the item count can detect: `(z_{1-α/2} + z_{1-β}) * sqrt(q / n)`. It depends on the significance level `α`, the power `1 − β` (80% here), the item count `n` and the discordance rate `q`. Before a study, compute it with an assumed `q` to choose `n` (prospective). After a study, computing it with the observed `q` is a sensitivity analysis, which is what `audit_gain.py` reports. At `n=200` it was 8.3 to 10.4 pt for the paper's contrasts, larger than the +1 to +5 pt typically reported. A non-significant result for an effect smaller than the MDE is inconclusive, not evidence of no effect.

### 4. Use equivalence to claim "same"

A non-significant p-value does not show that two methods are equal, and failing to show equivalence does not show a meaningful difference. Justify a margin `δ` on scientific grounds and fix it before looking at results. Equivalence at level `α = 0.05` holds when the 90% interval lies inside `(−δ, +δ)`, which is the two one-sided tests (TOST) rule; `audit_gain.py` uses a 90% paired bootstrap interval. The paper uses 5 pt, the top of the range of gains reported in this literature, and also reports 3 pt, where no selector passes.

### 5. Check each arm really ran

Separate three questions: was the intervention **executed** (did the code path run), what was its **coverage** (on how many items did it change the input), and was it **effective** (did outcomes change)? Log the first two per arm and per item, for example tool invocations and exit status, whether the evidence existed, the number of injected tokens or characters, and an execution trace.

- Count the items that received injected text, and its length. In the paper, the anomaly-domain "+ASR" arms injected nothing: no transcript existed, the injected length was zero for all 400 questions, and there were 0 discordant items against the plain cascade. Their +4.0 and +3.5 pt over uniform were the cascade's frame-selection effect, not ASR.
- Confirm that every planned tool ran. A shot-boundary proposer was skipped because its package was not installed, and nothing failed. The router now warns.
- Confirm that an LLM planner executed the plan it wrote. Ours swapped aligners in 113 of 200 plans.

An arm with zero discordant items against its baseline warrants verification that the intervention was actually executed. Identical outcomes alone do not establish whether it ran; in the paper the "+ASR" failure was confirmed by the logged injection length (zero for all 400 questions) and the missing transcripts.

### 6. Separate model from mechanism

When an arm also swaps the model, run the same model with the mechanism removed. In the paper, routing MUSIC-AVQA questions to an audio-visual expert (VideoLLaMA2-AV) raised accuracy by +15.1 pt over an audio-blind model (Qwen2-VL-7B). The same expert with its soundtrack replaced by silence kept 92% of that gain (silencing removed 1.3 pt), which suggests that most of the gain does not depend on the audio. A mismatched soundtrack is a useful third arm: it scored 3.4 pt below silence, which shows the expert does use audio. These controls are not a causal decomposition of the model: silence and mismatched audio are themselves inputs the model may treat differently from "no audio information".

## Further checks

### 7. Check subset stability

Draw many random subsets of the size you plan to report and count how often the sign of the effect flips. In the paper, 35.8% of 20,000 random 200-item subsets flipped the sign of the full-set cascade vs. uniform effect (`scripts/subset_stability.py`). The rate is specific to that comparison, item set and subset size, not a general probability. The check measures sensitivity to sample selection; it does not replace the paired test.

### 8. Control placement and format

Where injected text sits in the prompt changes the result. Fix one layout. If placements are compared, say whether the comparison was planned before seeing results (confirmatory) or chosen afterwards (exploratory), and adjust for multiple comparisons or label the results unadjusted. In the paper, placement was varied after the anomaly results and is reported as post hoc and unadjusted: appended ASR text lowered XD-Violence accuracy by 10 pt; the same text before the question did not.

### 9. Use a fair baseline

Use strong baselines matched to the method in input budget (frames, tokens), candidate pool, backbone, prompt format, tool access, inference cost and tuning effort, and say whether the comparison is between mechanisms or between whole pipelines. Test baselines that could be weak by construction. At `K=1`, a middle-frame uniform baseline beat a first-frame one by 5.1 pt, enough to produce an apparent gain.

### 10. Report scope

State which parts of a port are reimplemented, which contrasts were chosen after seeing results, and what was not tested. See [docs/CAVEATS.md](docs/CAVEATS.md).

## Reporting rules

- Say "equivalent within ±δ", not "no effect", and only when check 4 passes.
- Below the MDE, say "inconclusive", not "no effect".
- Quote the paired difference with its interval and the discordant counts, not only the two accuracies.
- Do not attribute a gain to a mechanism without check 6.

## Related guidance

The statistical checks follow established practice; we recommend these for depth:

- R. Dror, G. Baumer, S. Shlomov, R. Reichart. *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL 2018.
- D. Card, P. Henderson, U. Khandelwal, R. Jia, K. Mahowald, D. Jurafsky. *With Little Power Comes Great Responsibility.* EMNLP 2020 (statistical power and MDE in NLP evaluation).
- E. Miller. *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations.* arXiv:2411.00640, 2024 (paired and clustered standard errors).
- D. Lakens. *Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses.* Social Psychological and Personality Science, 2017 (TOST).

## Suggestions and updates

This checklist is a living document. If a check is missing, unclear, or wrong for your setting, [open a suggestion](https://github.com/mikeslin-ir/long-video-qa-audit/issues/new?template=checklist-suggestion.yml) or email mikeslin.research@gmail.com. Accepted changes are listed in [CHANGELOG.md](CHANGELOG.md) with the version number.

## How to cite

Please cite the paper ([arXiv:2611.07329](https://arxiv.org/abs/2611.07329)) and give the checklist version you used, for example "VideoRouteAudit Checklist v1.0.1".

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
