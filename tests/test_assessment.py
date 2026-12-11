"""The assessment itself has to be trustworthy, or it only launders the result.

Two things are tested here. First, that the paired statistic answers the question the
marginal intervals cannot — including the case that motivated it, where two rounds
differ but their own intervals overlap almost entirely. Second, that the per-subject
predictions survive a fit and come back aligned, since the pairing is only valid if
the two rounds really did score the same subjects in the same order.
"""

import numpy as np
import pandas as pd
import pytest

from oadr_cpep import common_utils as cu
from oadr_cpep import rounds


# ------------------------------------------------------------ the paired statistic
def test_paired_delta_is_zero_when_nothing_changed():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    p = y + rng.normal(scale=0.5, size=40)
    d, lo, hi, frac = cu.paired_r2_delta_ci(y, p, p, 500, 1)
    assert d == pytest.approx(0.0, abs=1e-12)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0, abs=1e-12)
    assert frac == 0.0


def test_paired_delta_matches_the_difference_of_the_two_r2():
    """The point estimate is not a new quantity -- it is r2(after) - r2(before)."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=30)
    before, after = y + rng.normal(scale=1.0, size=30), y + rng.normal(scale=0.3, size=30)
    d, _, _, _ = cu.paired_r2_delta_ci(y, before, after, 200, 2)
    assert d == pytest.approx(cu.r2(y, after) - cu.r2(y, before), abs=1e-12)


def test_paired_interval_is_narrower_than_the_marginal_ones():
    """The whole reason the paired form exists, stated as a test.

    On a small cohort the two marginal intervals are wide enough to overlap almost
    completely even when every subject improved. If this ever stops holding, the
    round table's headline number has quietly changed meaning.
    """
    rng = np.random.default_rng(3)
    y = rng.normal(size=12)
    before = y + rng.normal(scale=0.8, size=12)
    after = before * 0.5 + y * 0.5          # strictly closer to y, subject by subject
    assert np.all(np.abs(y - after) <= np.abs(y - before) + 1e-12)

    b_lo, b_hi = cu.bootstrap_r2_ci(y, before, 2000, 7)
    a_lo, a_hi = cu.bootstrap_r2_ci(y, after, 2000, 7)
    marginal_overlap = min(b_hi, a_hi) - max(b_lo, a_lo)
    assert marginal_overlap > 0, "the marginal intervals should overlap -- that is the problem"

    d, lo, hi, frac = cu.paired_r2_delta_ci(y, before, after, 2000, 7)
    assert d > 0 and lo > 0, "every subject improved, so the paired interval should exclude zero"
    assert (hi - lo) < (b_hi - b_lo), "the paired interval should be the narrower one"
    assert frac == 1.0


def test_paired_delta_ignores_rows_either_round_could_not_predict():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    before = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    after = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    d, lo, hi, _ = cu.paired_r2_delta_ci(y, before, after, 100, 0)
    assert np.isfinite(d) and np.isfinite(lo) and np.isfinite(hi)


# ------------------------------------------------- the round table over those files
def _pred_frame(site, iteration, y, oof, init=""):
    return pd.DataFrame({"y_true": y, "oof_pred": oof, "train_pred": oof,
                         "site": site, "panel": "B", "method": "ridge",
                         "iteration": iteration, "init_vector": init})


def _write(tmp_path, name, frame):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return str(path)


def test_round_metrics_pairs_each_round_with_the_one_before(tmp_path):
    rng = np.random.default_rng(5)
    y = rng.normal(size=25)
    r1 = y + rng.normal(scale=0.7, size=25)
    r2 = r1 * 0.4 + y * 0.6
    files = [_write(tmp_path, "a_iter1.csv", _pred_frame("S1", 1, y, r1)),
             _write(tmp_path, "a_iter2.csv", _pred_frame("S1", 2, y, r2, "agg_iter2.json"))]
    out, summary = rounds.round_metrics(files, outdir=str(tmp_path), n_boot=300, seed=9)

    first, second = out.iloc[0], out.iloc[1]
    assert pd.isna(first["delta_r2"]), "the first round has nothing to pair with"
    assert second["compared_with"] == 1
    assert second["delta_r2"] > 0 and second["verdict"] == "improved"
    assert second["init_vector"] == "agg_iter2.json"
    assert first["init_vector"] == "", "a cold start is 'from nothing', not 'from nan'"
    assert len(summary) == 2 and set(summary["n_sites"]) == {1}


def test_round_metrics_keeps_the_same_columns_when_nothing_paired(tmp_path):
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    one = [_write(tmp_path, "only.csv", _pred_frame("S1", 1, y, y * 0.9))]
    out, summary = rounds.round_metrics(one, outdir=str(tmp_path), n_boot=100, seed=1)
    assert list(out.columns) == rounds.COLUMNS
    assert list(summary.columns) == rounds.SUMMARY_COLUMNS


def test_round_metrics_refuses_the_same_round_twice(tmp_path):
    """Counting a round twice halves every interval, which flatters the run."""
    y = np.arange(8, dtype=float)
    f = _pred_frame("S1", 1, y, y * 0.8)
    files = [_write(tmp_path, "one.csv", f), _write(tmp_path, "again.csv", f)]
    with pytest.raises(SystemExit, match="more than one file"):
        rounds.round_metrics(files, outdir=str(tmp_path), n_boot=50, seed=1)


def test_round_metrics_refuses_to_pair_two_different_populations(tmp_path):
    """A trim threshold or feature list that moved between rounds changes who is in."""
    y = np.arange(12, dtype=float)
    files = [_write(tmp_path, "r1.csv", _pred_frame("S1", 1, y, y * 0.8)),
             _write(tmp_path, "r2.csv", _pred_frame("S1", 2, y[:9], y[:9] * 0.9))]
    out, _ = rounds.round_metrics(files, outdir=str(tmp_path), n_boot=50, seed=1)
    second = out.iloc[1]
    assert pd.isna(second["delta_r2"]), "no number is better than a wrong one"
    assert "not comparable" in second["paired_note"]


def test_round_metrics_reports_spread_not_just_the_mean(tmp_path):
    """The failure mode: the mean rises while one site gets worse."""
    y = np.linspace(0, 1, 30)
    big_1, big_2 = y + 0.30, y + 0.05          # the large site improves a lot
    small_1, small_2 = y + 0.05, y + 0.20      # the small site gets worse
    files = [_write(tmp_path, "b1.csv", _pred_frame("BIG", 1, y, big_1)),
             _write(tmp_path, "b2.csv", _pred_frame("BIG", 2, y, big_2)),
             _write(tmp_path, "s1.csv", _pred_frame("SMALL", 1, y, small_1)),
             _write(tmp_path, "s2.csv", _pred_frame("SMALL", 2, y, small_2))]
    _, summary = rounds.round_metrics(files, outdir=str(tmp_path), n_boot=200, seed=4)
    r2 = summary[summary["iteration"] == 2].iloc[0]
    assert r2["delta_r2_mean"] > 0, "the mean improved"
    assert r2["n_sites_degraded"] == 1, "and yet a site got worse -- the mean hides it"
    assert r2["delta_r2_min"] < 0 < r2["delta_r2_max"]


def test_round_metrics_refuses_a_metrics_csv_in_place_of_predictions(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame([{"site": "S1", "panel": "B", "method": "ridge", "r2": 0.3}]).to_csv(path, index=False)
    with pytest.raises(SystemExit, match="per-subject predictions"):
        rounds.round_metrics([str(path)], outdir=str(tmp_path))


# ------------------------------------- the seam between what fit writes and rounds reads
def test_fit_writes_exactly_what_rounds_reads(tmp_path):
    """The two modules agree on the file, pinned here rather than discovered in a run.

    ``fit`` owns the writer and ``rounds`` owns the reader; nothing else couples them,
    so a column renamed on one side would surface as an empty round table at the end
    of a federated run rather than as a failure here.
    """
    from oadr_cpep.fit import _write_oof_predictions

    y = np.array([1.0, 2.0, 3.0, 4.0])
    oof, train = y * 0.8, y * 0.95
    path = tmp_path / "s_ridge_fit_predictions.csv"
    _write_oof_predictions(str(path), y, oof, train, "SDY524", "B", "ridge", 2,
                           "/some/where/federated_panelB_ridge_iter2.json")

    df = rounds._load([str(path)])
    assert not [c for c in rounds.REQUIRED if c not in df.columns]
    assert np.allclose(df["y_true"], y)
    assert np.allclose(df["oof_pred"], oof) and np.allclose(df["train_pred"], train)
    # the aggregate is named, not pathed: the site's directory layout is not provenance
    assert df["init_vector"].iloc[0] == "federated_panelB_ridge_iter2.json"


def test_predictions_file_carries_no_identifier(tmp_path):
    """Subject-level and so it stays at the site -- but it must not even hold an id.

    The file is written beside the payloads and could be mapped into a federated
    output by a careless glob. Keeping it free of subject ids and counts means that
    mistake leaks predictions, not people.
    """
    from oadr_cpep.fit import _write_oof_predictions

    path = tmp_path / "s_rf_fit_predictions.csv"
    _write_oof_predictions(str(path), np.arange(5.0), np.arange(5.0), np.arange(5.0),
                           "SDY569", "B", "rf", 1, None)
    cols = set(pd.read_csv(path).columns)
    assert cols == {"y_true", "oof_pred", "train_pred", "site", "panel",
                    "method", "iteration", "init_vector"}
    assert not {c for c in cols if "subject" in c.lower() or "id" == c.lower()}
