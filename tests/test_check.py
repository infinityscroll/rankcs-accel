"""Exercise the adoption check and fail closed on ambiguous comparisons."""

import json
import numpy as np
import pytest

from rankcs_accel import check


def test_handoff_csv(tmp_path, capsys):
    path = tmp_path / "private.csv"
    path.write_text(
        "\ufeffitem,secret-model,rival\nx01,1,0\nx02,0.8,0.1\n", encoding="utf-8"
    )
    assert check.main(["--csv", str(path), "--repeats", "2"]) == 0
    text = capsys.readouterr().out
    report = json.loads(text)
    for token in ("private.csv", "secret-model", "x01", "rival"):
        assert token not in text
    assert report["looks"] == 2 and report["decisions_per_run"] == 4
    assert report["status"] == "match"
    first, second = report["runs"]
    assert next(iter(first)) == "ilp" and next(iter(second)) == "fast-ilp"
    assert all(x["speedup_including_updates"] > 0 for x in report["runs"])


@pytest.mark.parametrize(
    "content",
    [
        "name,model\nx,1",
        "item,A,B\nsame,1,0\nsame,0,1",
        "a,a\n1,0",
        "id,a\n1,1",
        "id,a,b\n,0,0",
        "a,b\n0,nan",
        "a,b\ninf,0",
        "a,b\n1.1,1",
        "a,b\n1,0,0",
        "a,b\n1,",
        "a,b\n",
        "",
        "a,b\n0.0\n",
    ],
)
def test_strict_csv(content, tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        check.read_csv(path)


@pytest.mark.parametrize("attention", ["failed", "mismatch", "unresolved"])
def test_any_ambiguous_case_suppresses_speedup(monkeypatch, attention):
    def mock_run(solver, evidence, alpha):
        fast = solver == check.FastExactCertifier
        masks = np.zeros_like(evidence, dtype=bool)
        masks[1, 0, 1] = fast and attention == "mismatch"
        return masks, {
            "solver_seconds": 1.0,
            "ilp_solves": 0,
            "failed": fast and attention == "failed",
            "unresolved": int(fast and attention == "unresolved"),
        }

    monkeypatch.setattr(check, "_run", mock_run)
    result = check.compare(np.zeros((3, 2)), looks=3)
    assert result["status"] == "inspect"
    row = result["runs"][0]
    assert row["speedup_including_updates"] is None
    assert row["first_different_item_count"] == (2 if attention == "mismatch" else None)


def test_demo(capsys):
    assert check.main(["--demo"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["decisions_per_run"] == 900 and r["runs"][0]["mismatches"] == 0
    assert r["input"] == "synthetic"


@pytest.mark.parametrize(
    "kw", [dict(alpha=1), dict(alpha=0), dict(looks=0), dict(repeats=-1)]
)
def test_limits(kw):
    with pytest.raises(ValueError):
        check.compare([[0, 1]], **kw)
