"""Audit one paired comparison against the VideoRouteAudit Checklist (CHECKLIST.md).

    python audit_gain.py baseline.csv variant.csv [--group-col video_id] [--margin 5] [--subset 200]

Each file holds one row per item with an id and a 0/1 correctness value (CSV or
JSONL; set the field names with --id-col and --correct-col). Items are paired by
id. The report computes checks 2-4 and 7 of the checklist, flags an arm that
changed no answers (check 5), and lists the checks that need a human answer.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from audit_stats import discordant, mcnemar_exact_p, paired_bootstrap_ci

CHECKLIST_VERSION = "1.0.1"

MANUAL_CHECKS = [
    ("1", "Change one decision", "List what still differs between the arms (candidate pool, anchors, development subset)."),
    ("5", "Check each arm really ran", "Was the intervention executed, on how many items (coverage), and did every planned tool run? Cite logs."),
    ("6", "Separate model from mechanism", "If the variant also swaps the model, rerun that model with the mechanism removed."),
    ("8", "Control placement and format", "Is the prompt layout fixed? Were placement variants planned in advance, or chosen after seeing results (then label them exploratory)?"),
    ("9", "Use a fair baseline", "Could the baseline be weak by construction (e.g. first frame instead of middle frame)?"),
    ("10", "Report scope", "What is reimplemented, chosen after seeing results, or untested?"),
]


@dataclass
class Report:
    n: int
    dropped: int
    acc_base: float
    acc_variant: float
    gain: int
    loss: int
    delta: float
    ci95: tuple[float, float]
    p_mcnemar: float
    mde80: float
    margin: float
    ci90: tuple[float, float]
    equivalent: bool
    clustered: bool
    subset: int | None = None
    sign_flip_pct: float | None = None
    subset_range95: tuple[float, float] | None = None
    warnings: list[str] = field(default_factory=list)
    verdict: str = ""


TRUE = {"1", "1.0", "true", "yes", "y", "t", "correct"}
FALSE = {"0", "0.0", "false", "no", "n", "f", "incorrect", "wrong"}


def parse_correct(v, where: str) -> int:
    """Accept only unambiguous 0/1 values; anything else is an error, never a silent 0."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    if isinstance(v, str) and v.strip().lower() in TRUE | FALSE:
        return int(v.strip().lower() in TRUE)
    raise ValueError(f"{where}: correctness value {v!r} is not 0/1 or true/false")


def load(path: Path, id_col: str, correct_col: str, group_col: str | None) -> dict[str, tuple[int, str | None]]:
    if path.suffix in (".jsonl", ".json"):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: no rows")
    for col in filter(None, (id_col, correct_col, group_col)):
        if col not in rows[0]:
            raise ValueError(f"{path}: missing column {col!r} (found {sorted(rows[0])})")
    out = {}
    for line, r in enumerate(rows, start=2 if path.suffix not in (".jsonl", ".json") else 1):
        key = str(r[id_col])
        if key in out:
            raise ValueError(f"{path}: duplicate id {key!r} (row {line}); each item must appear once")
        out[key] = (parse_correct(r[correct_col], f"{path} row {line}"), str(r[group_col]) if group_col else None)
    return out


def pair(base: dict, variant: dict) -> tuple[np.ndarray, np.ndarray, list | None, int]:
    ids = sorted(set(base) & set(variant))
    dropped = len(set(base) ^ set(variant))
    clash = [i for i in ids if base[i][1] != variant[i][1]]
    if clash:
        raise ValueError(f"{len(clash)} items have different groups in the two files, e.g. {clash[0]!r}")
    a = np.array([base[i][0] for i in ids], dtype=int)
    b = np.array([variant[i][0] for i in ids], dtype=int)
    groups = [base[i][1] for i in ids]
    return a, b, (groups if groups and groups[0] is not None else None), dropped


def cluster_bootstrap_ci(diff: np.ndarray, groups: list, reps: int, seed: int, level: float) -> tuple[float, float]:
    """Resample whole groups (e.g. videos with several questions each)."""
    keys = sorted(set(groups))
    index = {k: i for i, k in enumerate(keys)}
    g = np.array([index[x] for x in groups])
    sums = np.bincount(g, weights=diff, minlength=len(keys))
    counts = np.bincount(g, minlength=len(keys))
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(reps, len(keys)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1) * 100.0
    lo, hi = np.percentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def mde_paired(a: np.ndarray, b: np.ndarray, power: float = 0.80, alpha: float = 0.05) -> float:
    """Smallest paired difference (points) detectable at this n, from the observed discordance rate.

    This is a sensitivity analysis on the data at hand. For planning a new study, use an assumed
    discordance rate instead of the observed one.
    """
    gain, loss = discordant(a, b)
    q = max((gain + loss) / len(a), 1e-6)
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(q / len(a)) * 100.0)


def subset_stability(a: np.ndarray, b: np.ndarray, size: int, draws: int, seed: int) -> tuple[float | None, tuple[float, float]]:
    """Share of random size-item subsets whose effect has the opposite sign to the full set
    (None when the full-set effect is exactly zero), and the central 95% range of subset effects.

    The rate is specific to this comparison, item set and subset size; it measures sensitivity to
    sample selection and does not replace the paired test.
    """
    rng = np.random.default_rng(seed)
    d = (b - a).astype(float)
    full = d.mean()
    deltas = np.array([d[rng.choice(len(d), size=size, replace=False)].mean() for _ in range(draws)]) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    flip = None if full == 0 else 100.0 * float(np.mean(np.sign(deltas) != np.sign(full)))
    return flip, (float(lo), float(hi))


def audit(a, b, groups=None, margin: float = 5.0, subset: int | None = 200, draws: int = 10_000,
          reps: int = 10_000, seed: int = 0, dropped: int = 0) -> Report:
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    diff = (b - a).astype(float)
    gain, loss = discordant(a, b)
    if groups is not None:
        delta = float(diff.mean() * 100.0)
        ci95 = cluster_bootstrap_ci(diff, groups, reps, seed, 0.95)
        ci90 = cluster_bootstrap_ci(diff, groups, reps, seed, 0.90)
    else:
        delta, *ci95 = paired_bootstrap_ci(diff, reps=reps, seed=seed, level=0.95)
        _, *ci90 = paired_bootstrap_ci(diff, reps=reps, seed=seed, level=0.90)
    r = Report(n=len(a), dropped=dropped, acc_base=100.0 * a.mean(), acc_variant=100.0 * b.mean(),
               gain=gain, loss=loss, delta=delta, ci95=tuple(ci95), p_mcnemar=mcnemar_exact_p(gain, loss),
               mde80=mde_paired(a, b), margin=margin, ci90=tuple(ci90),
               equivalent=bool(ci90[0] > -margin and ci90[1] < margin), clustered=groups is not None)
    if subset and len(a) > subset:
        r.subset = subset
        r.sign_flip_pct, r.subset_range95 = subset_stability(a, b, subset, draws, seed)
    if gain + loss == 0:
        r.warnings.append("0 discordant items: the variant changed no answer. Verify from logs that the intervention was executed (check 5); identical outcomes alone do not show whether it ran.")
    if dropped:
        r.warnings.append(f"{dropped} items appear in only one file and were dropped; arms must share the item set (check 1).")
    if r.p_mcnemar < 0.05 and (r.ci95[0] > 0 or r.ci95[1] < 0):
        r.verdict = f"Difference established ({r.delta:+.1f} pt). Attribute it only after checks 1, 5 and 6."
    elif r.equivalent:
        r.verdict = f"Equivalent within ±{margin:g} pt: a larger effect is ruled out, a smaller one is not."
    elif abs(r.delta) < r.mde80:
        r.verdict = (f"Inconclusive: {r.delta:+.1f} pt is below the {r.mde80:.1f} pt this n can detect at 80% power. "
                     "This is not evidence of no effect.")
    else:
        r.verdict = "Inconclusive: no difference established and equivalence not shown. More items are needed."
    return r


def format_report(r: Report) -> str:
    lines = [f"VideoRouteAudit Checklist v{CHECKLIST_VERSION} report", "",
             f"items paired: {r.n}" + (f"  (dropped {r.dropped})" if r.dropped else ""),
             f"accuracy: baseline {r.acc_base:.1f}%  variant {r.acc_variant:.1f}%", "",
             "[2] paired test on the full set",
             f"    variant-only right {r.gain}, baseline-only right {r.loss}",
             f"    delta {r.delta:+.1f} pt, 95% CI [{r.ci95[0]:+.1f}, {r.ci95[1]:+.1f}]"
             + (" (resampling groups)" if r.clustered else "") + f", exact McNemar p={r.p_mcnemar:.3g}",
             "[3] minimum detectable effect (80% power, alpha 0.05; sensitivity analysis from the observed discordance)",
             f"    {r.mde80:.1f} pt at n={r.n}",
             f"[4] equivalence within ±{r.margin:g} pt",
             f"    90% CI [{r.ci90[0]:+.1f}, {r.ci90[1]:+.1f}] -> {'equivalent' if r.equivalent else 'not shown'}"]
    if r.subset:
        flip = ("full-set effect is 0" if r.sign_flip_pct is None
                else f"sign flips in {r.sign_flip_pct:.1f}% of draws")
        lines += [f"[7] subset stability ({r.subset}-item subsets)",
                  f"    {flip}; 95% of subset effects in [{r.subset_range95[0]:+.1f}, {r.subset_range95[1]:+.1f}] pt"]
    lines += ["", "verdict: " + r.verdict]
    if r.warnings:
        lines += ["", *("warning: " + w for w in r.warnings)]
    lines += ["", "answer by hand:"] + [f"[{k}] {name}: {q}" for k, name, q in MANUAL_CHECKS]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("baseline", type=Path)
    ap.add_argument("variant", type=Path)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--correct-col", default="correct")
    ap.add_argument("--group-col", default=None, help="resample whole groups, e.g. a video id")
    ap.add_argument("--margin", type=float, default=5.0, help="equivalence margin in points")
    ap.add_argument("--subset", type=int, default=200, help="subset size for the stability check (0 to skip)")
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    try:
        base = load(args.baseline, args.id_col, args.correct_col, args.group_col)
        variant = load(args.variant, args.id_col, args.correct_col, args.group_col)
        a, b, groups, dropped = pair(base, variant)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if len(a) == 0:
        print("no shared item ids", file=sys.stderr)
        return 2
    r = audit(a, b, groups, margin=args.margin, subset=args.subset or None, draws=args.draws,
              seed=args.seed, dropped=dropped)
    print(json.dumps(asdict(r), indent=2) if args.json else format_report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
