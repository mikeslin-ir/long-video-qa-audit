---
name: videorouteaudit-checklist
description: >-
  Check whether a reported gain in a paired ML comparison (frame selector,
  retrieval step, prompt change, injected evidence, router, model swap) is
  reliable and attributable, using the VideoRouteAudit Checklist v1.0. Use when
  designing, running, reviewing, or writing up an experiment that compares two
  systems on the same items, when a claim reads "A improves over B", or when a
  result rests on a small subset.
---

# VideoRouteAudit Checklist (v1.0)

Source: https://github.com/mikeslin-ir/long-video-qa-audit/blob/main/CHECKLIST.md
(Shih-Yao Lin, WACV 2027; text CC BY 4.0).

## Procedure

1. Get per-item 0/1 correctness for both arms on the same items. If the
   long-video-qa-audit repository is available, run
   `python audit_gain.py baseline.csv variant.csv [--group-col <source id>]`;
   it computes checks 2, 3, 4 and 7. Otherwise compute them as described below.
2. Answer every check below as pass, fail, or not tested, with the evidence.
3. Write the conclusion using the reporting rules.

## Core checks

1. **Change one decision.** List what is fixed (backbone, budget, prompt,
   grader, items) and what still differs (pool, anchors, development subset).
   Name what the contrast actually compares.
2. **Paired test on the full set.** Count discordant items (variant-only right,
   baseline-only right). Exact McNemar test and a paired bootstrap interval;
   resample whole groups when items share a source.
3. **Know your detectable effect.** MDE = (z_{1-α/2} + z_{1-β}) · sqrt(q/n) with
   q the discordance rate (80% power, α = 0.05). A difference below the MDE is
   uninformative.
4. **Use equivalence to claim "same".** Fix a margin δ first; equivalent only if
   the 90% interval lies inside (−δ, +δ).
5. **Check each arm really ran.** Count items that received the intervention;
   confirm each planned tool ran. Zero discordant items against the baseline
   means the intervention did not run.
6. **Separate model from mechanism.** If the variant swaps the model, rerun that
   model with the mechanism removed (e.g. silenced or mismatched audio) and
   report the share of the gain that remains.

## Further checks

7. **Subset stability.** Fraction of random subsets of the reported size whose
   effect flips sign.
8. **Placement and format.** Fix the prompt layout; label placement variants
   post hoc and unadjusted.
9. **Fair baseline.** Look for baselines weak by construction (e.g. first-frame
   instead of middle-frame uniform sampling).
10. **Scope.** State what is reimplemented, what was chosen after seeing results,
    and what was not tested.

## Reporting rules

- "Equivalent within ±δ" only when check 4 passes; otherwise never "no effect".
- Below the MDE: "not established".
- Quote the paired difference with its interval and the discordant counts.
- Do not attribute a gain to a mechanism without check 6.
- Do not describe an original system's results when only a port of its rule was run.
