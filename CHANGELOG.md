# Changelog

Versions of the [VideoRouteAudit Checklist](CHECKLIST.md), its agent skill and `audit_gain.py`. Suggestions: [open an issue](https://github.com/mikeslin-ir/long-video-qa-audit/issues/new?template=checklist-suggestion.yml).

## 1.0.1 (2026-12-20)

- Check 3: a non-significant result below the MDE is *inconclusive*, not uninformative; MDE depends on α, power, n and the discordance rate; prospective planning vs. sensitivity analysis.
- Check 4: justify and fix the margin in advance; failing to show equivalence does not show a difference.
- Check 5: zero discordant items warrants verification, it does not prove the intervention did not run; execution vs. coverage vs. effectiveness, with examples of logs.
- Check 6: the silence control suggests, but does not causally decompose; control inputs can shift the model.
- Checks 2, 7, 8, 9: discordant-pair wording, subset stability is comparison-specific, post hoc only when chosen after results, budget-matched baselines.
- New "Related guidance" section citing established statistical guidance.
- `audit_gain.py`: correctness values that are not 0/1 or true/false, duplicate ids, missing columns and group mismatches now stop with an error instead of being read silently; below-MDE verdicts read "Inconclusive".
- Issue template: new "Case study" type for applying the checklist outside long-video QA.

## 1.0 (2026-12-20)

- First release: six core checks and four further checks drawn from the WACV 2027 audit.
- `audit_gain.py`: paired McNemar test, paired or group bootstrap interval, minimum detectable effect, equivalence test and subset stability for two prediction files.
- Agent skill in `agent-skills/videorouteaudit-checklist/`.
