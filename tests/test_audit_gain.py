from __future__ import annotations

import json

import numpy as np
import pytest

import audit_gain as ag
import audit_predictions as ap


def _arms(both_right: int, gain: int, loss: int, both_wrong: int):
    base = [1] * both_right + [0] * gain + [1] * loss + [0] * both_wrong
    variant = [1] * both_right + [1] * gain + [0] * loss + [0] * both_wrong
    return np.array(base), np.array(variant)


def test_worked_example_from_the_talk():
    # 22 items only the variant gets right, 15 only the baseline, n=200: +3.5 pt, p=0.32.
    a, b = _arms(100, 22, 15, 63)
    r = ag.audit(a, b, subset=None, reps=2000)
    assert (r.gain, r.loss) == (22, 15)
    assert r.delta == pytest.approx(3.5)
    assert r.p_mcnemar == pytest.approx(0.324, abs=1e-3)
    assert r.mde80 == pytest.approx(8.5, abs=0.1)
    assert r.verdict.startswith("Inconclusive")


def test_arm_that_changed_nothing_is_flagged():
    a, _ = _arms(150, 0, 0, 50)
    r = ag.audit(a, a.copy(), subset=None, reps=500)
    assert r.gain == r.loss == 0
    assert any("changed no answer" in w for w in r.warnings)


def test_reproduces_paper_full_bucket_contrast():
    base = ap.load_correct("trackB_long_n900_k8_uniform")
    var = ap.load_correct("trackB_long_n900_k8_cascade_f0p5")
    ids = sorted(set(base) & set(var))
    a = np.array([base[i] for i in ids]); b = np.array([var[i] for i in ids])
    r = ag.audit(a, b, subset=200, draws=20_000, reps=2000)
    assert r.n == 900
    assert r.delta == pytest.approx(1.2, abs=0.05)
    assert r.equivalent  # within ±5 pt, as in F1
    assert r.sign_flip_pct == pytest.approx(35.8, abs=1.5)  # F2, different random stream


def test_cli_reads_jsonl_and_resamples_groups(tmp_path, capsys):
    a, b = _arms(60, 12, 4, 24)
    for name, arm in (("a", a), ("b", b)):
        rows = [{"qid": f"q{i}", "ok": int(v), "video": f"v{i // 3}"} for i, v in enumerate(arm)]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    code = ag.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--id-col", "qid",
                    "--correct-col", "ok", "--group-col", "video", "--subset", "0", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["clustered"] and out["n"] == 100
    assert out["delta"] == pytest.approx(8.0)


@pytest.mark.parametrize("bad", ["A", "0.5", "", "2"])
def test_ambiguous_correctness_is_an_error_not_a_zero(tmp_path, bad):
    (tmp_path / "a.csv").write_text(f"id,correct\nq1,{bad}\nq2,1\n")
    with pytest.raises(ValueError, match="not 0/1"):
        ag.load(tmp_path / "a.csv", "id", "correct", None)


def test_duplicate_ids_are_rejected(tmp_path):
    (tmp_path / "a.csv").write_text("id,correct\nq1,1\nq1,0\n")
    with pytest.raises(ValueError, match="duplicate id"):
        ag.load(tmp_path / "a.csv", "id", "correct", None)
