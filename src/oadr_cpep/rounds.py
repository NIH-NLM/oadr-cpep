"""Round-over-round assessment: did the federation actually help?

The feedback arrow in the ADAPTS diagram now carries coefficients that each site
consumes, so a round can improve on the one before it. That makes a new claim
possible — and a new way to be wrong.

The wrong way is the easy one. Each round writes a bootstrap confidence interval for
its own R-squared, so the obvious move is to put two rounds side by side and look at
whether the intervals overlap. On these cohorts they always overlap: a marginal
interval carries the whole variance of a small sample, and at SDY569's ten subjects it
spans more than a unit of R-squared. Two rounds can differ by a quarter of a unit and
still produce intervals that sit almost on top of each other. Reading that as "no
change" is wrong, and reading the two point estimates as a change is equally wrong.

Successive rounds score the same subjects with the same folds, so the comparison is
paired by construction. ``paired_r2_delta_ci`` keeps that pairing instead of throwing
it away; this module is the bookkeeping that feeds it, and the place where the result
is written down with its spread rather than its mean alone.

Two signals are reported beside the improvement, because federated overfitting does
not look like the single-site kind:

* **The train-versus-held-out gap**, per round. A model that is learning narrows it or
  holds it; a model that is memorising the round it was handed widens it.
* **The cross-site spread**, not just the cross-site mean. The failure mode here is an
  aggregate that helps the largest site while hurting the small ones: the mean rises,
  the spread widens, and a table of means alone reports a success.

Nothing in here reads a payload or a model. It reads the per-subject predictions each
fit now leaves behind, which stay at the site — so this runs where the data is, and
only its output is fit to travel.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import common_utils as cu
from .logging_config import setup_logger

logger = setup_logger("oadr_cpep")

KEY = ["site", "panel", "method"]
REQUIRED = ["y_true", "oof_pred", "train_pred", "site", "panel", "method", "iteration"]

# Fixed, so the two tables have the same columns whatever the run contained. A schema
# that appears and disappears with the data — no paired columns when nothing paired —
# is one a reader or a plotting script has to guess at, and a missing column reads as
# a missing feature rather than a missing comparison.
COLUMNS = ["site", "panel", "method", "iteration", "n_subjects", "init_vector",
           "r2_oof", "r2_oof_lo", "r2_oof_hi", "r2_train", "train_oof_gap",
           "c_index_oof", "compared_with", "delta_r2", "delta_r2_lo", "delta_r2_hi",
           "fraction_resamples_improved", "verdict", "paired_note", "source_file"]
SUMMARY_COLUMNS = ["panel", "method", "iteration", "n_sites", "r2_oof_mean",
                   "r2_oof_sd", "r2_oof_min", "r2_oof_max", "train_oof_gap_mean",
                   "train_oof_gap_max", "n_sites_paired", "delta_r2_mean",
                   "delta_r2_sd", "delta_r2_min", "delta_r2_max", "n_sites_improved",
                   "n_sites_degraded"]


def _load(paths):
    """Read the prediction files into one frame, keeping the source filename.

    Explicit files, repeated — no globs and no directory walk, matching every other
    step in this package. Under Nextflow the files arrive staged by name, and a step
    that resolved its own inputs would be reading outside its work directory.
    Duplicates are dropped so a round named twice is not counted twice.
    """
    frames = []
    for path in sorted(dict.fromkeys(paths)):
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise SystemExit(
                f"{path} is missing {missing}. A prediction file is written by "
                f"fit-ridge / fit-lasso / fit-rf as *_fit_predictions.csv; a metrics "
                f"or vector CSV will not do, because neither keeps the per-subject "
                f"predictions a paired comparison needs.")
        # An empty init_vector comes back from the CSV as NaN, which is truthy and
        # would print as "from nan" where the honest answer is "from nothing".
        df["init_vector"] = (df["init_vector"] if "init_vector" in df.columns else "")
        df["init_vector"] = df["init_vector"].fillna("").astype(str)
        # The path as given, not its basename: every round writes the same filename in
        # a different directory, so a basename makes two rounds indistinguishable in
        # the provenance column and undercounts the inputs.
        df["source_file"] = path
        frames.append(df)
    if not frames:
        raise SystemExit("no prediction files to read: nothing to assess.")
    return pd.concat(frames, ignore_index=True)


def _reject_duplicate_rounds(df):
    """One file per site, panel, method and round — anything else is counted twice.

    ``groupby`` would concatenate two copies of the same round without complaint,
    doubling the subject count and halving the width of every interval. The result
    would look better than the run, which is the one outcome this module exists to
    prevent.
    """
    seen = df.groupby(KEY + ["iteration"])["source_file"].unique()
    dupes = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
    if dupes:
        lines = "\n".join(f"  {k}: {v}" for k, v in dupes.items())
        raise SystemExit(
            f"the same site, method and round arrived in more than one file:\n{lines}\n"
            f"Counting it twice would halve every interval. Pass each round once.")


def _same_subjects(a, b):
    """Do two rounds score the same subjects, in the same order?

    Checked rather than assumed. The rounds are separate runs, and a trim threshold or
    a feature list that changed between them would quietly change the population — in
    which case the paired difference is comparing two cohorts and means nothing.
    """
    if len(a) != len(b):
        return False, f"{len(b)} subjects vs {len(a)} in the previous round"
    if not np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True):
        return False, "same count but different outcome values (row order or population changed)"
    return True, ""


def _verdict(lo, hi):
    """Plain words for what the interval says, so the table cannot be over-read.

    Three outcomes, not four. An interval that spans zero is inconclusive however it
    leans; grading the lean from the interval's asymmetry would dress a judgement up
    as a test. ``fraction_resamples_improved`` carries the lean, where it is a number
    the reader can weigh rather than a word that decides for them.
    """
    if lo > 0:
        return "improved"
    if hi < 0:
        return "degraded"
    return "inconclusive"


def round_metrics(predictions, outdir=".", n_boot=2000, seed=42):
    """Per-round and cross-site assessment -> two CSVs and a log summary.

    ``round_metrics.csv`` is one row per site, panel, method and iteration. Its paired
    columns compare each round with the one before it *at the same site*, which is the
    only comparison the pairing licenses.

    ``round_metrics_summary.csv`` collapses the sites for each round, reporting mean
    and spread together. Where only one site contributed to a round the spread columns
    are empty rather than zero: one site has no spread, and a zero there would read as
    perfect agreement.
    """
    df = _load(predictions)
    _reject_duplicate_rounds(df)
    os.makedirs(outdir, exist_ok=True)

    rows = []
    for (site, panel, method), g in df.groupby(KEY, sort=True):
        prev = None
        for it, r in g.groupby("iteration", sort=True):
            y = r["y_true"].to_numpy(dtype=float)
            oof = r["oof_pred"].to_numpy(dtype=float)
            train = r["train_pred"].to_numpy(dtype=float)
            lo, hi = cu.bootstrap_r2_ci(y, oof, n_boot, seed)
            row = {"site": site, "panel": panel, "method": method, "iteration": int(it),
                   "n_subjects": len(y),
                   "init_vector": (r["init_vector"].iloc[0] or ""),
                   "r2_oof": cu.r2(y, oof), "r2_oof_lo": lo, "r2_oof_hi": hi,
                   "r2_train": cu.r2(y, train),
                   "train_oof_gap": cu.r2(y, train) - cu.r2(y, oof),
                   "c_index_oof": cu.c_index(y, oof),
                   "source_file": r["source_file"].iloc[0]}
            if prev is None:
                row.update({"compared_with": "", "paired_note": "first round — nothing to pair with"})
            else:
                ok, why = _same_subjects(prev["y"], y)
                row["compared_with"] = int(prev["iteration"])
                if not ok:
                    row["paired_note"] = (
                        f"not comparable with iteration {prev['iteration']}: {why}. "
                        f"The paired difference is left blank rather than computed on "
                        f"two different populations.")
                    logger.warning(f"  {site} {method}: iteration {it} {row['paired_note']}")
                else:
                    d, dlo, dhi, frac = cu.paired_r2_delta_ci(y, prev["oof"], oof, n_boot, seed)
                    row.update({"delta_r2": d, "delta_r2_lo": dlo, "delta_r2_hi": dhi,
                                "fraction_resamples_improved": frac,
                                "verdict": _verdict(dlo, dhi), "paired_note": ""})
            rows.append(row)
            prev = {"iteration": it, "y": y, "oof": oof}

    out = pd.DataFrame(rows).reindex(columns=COLUMNS).sort_values(KEY + ["iteration"])
    path = os.path.join(outdir, "round_metrics.csv")
    out.to_csv(path, index=False)
    logger.info(f"Wrote {os.path.basename(path)}  "
                f"({len(out)} site/method/round rows from {df['source_file'].nunique()} files)")

    summary = _summarise(out)
    spath = os.path.join(outdir, "round_metrics_summary.csv")
    summary.to_csv(spath, index=False)
    logger.info(f"Wrote {os.path.basename(spath)}")

    _report(out, summary)
    return out, summary


def _summarise(out):
    """Collapse sites within each panel, method and round — mean *and* spread."""
    rows = []
    for (panel, method, it), g in out.groupby(["panel", "method", "iteration"], sort=True):
        many = len(g) > 1
        row = {"panel": panel, "method": method, "iteration": int(it),
               "n_sites": len(g),
               "r2_oof_mean": g["r2_oof"].mean(),
               "r2_oof_sd": g["r2_oof"].std(ddof=1) if many else np.nan,
               "r2_oof_min": g["r2_oof"].min(), "r2_oof_max": g["r2_oof"].max(),
               "train_oof_gap_mean": g["train_oof_gap"].mean(),
               "train_oof_gap_max": g["train_oof_gap"].max()}
        d = g["delta_r2"].dropna() if "delta_r2" in g.columns else pd.Series(dtype=float)
        if len(d):
            row.update({"n_sites_paired": len(d),
                        "delta_r2_mean": d.mean(),
                        "delta_r2_sd": d.std(ddof=1) if len(d) > 1 else np.nan,
                        "delta_r2_min": d.min(), "delta_r2_max": d.max(),
                        "n_sites_improved": int((d > 0).sum()),
                        # the failure mode worth naming: a mean that rises while the
                        # sites disagree more than they did, which is the aggregate
                        # helping the large site at the small sites' expense
                        "n_sites_degraded": int((d < 0).sum())})
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)


def _report(out, summary):
    """Say it in words as well as columns — the table is easy to over-read."""
    for _, r in out.iterrows():
        line = (f"  {r['site']} {r['method']} iter {r['iteration']}: "
                f"R2(held-out)={r['r2_oof']:+.4f} [{r['r2_oof_lo']:+.3f},{r['r2_oof_hi']:+.3f}]  "
                f"train-held-out gap={r['train_oof_gap']:+.4f}")
        if r.get("init_vector"):
            line += f"  from {r['init_vector']}"
        logger.info(line)
        if not pd.isna(r.get("delta_r2", np.nan)):
            logger.info(f"      paired vs iter {r['compared_with']}: "
                        f"delta R2={r['delta_r2']:+.4f} "
                        f"[{r['delta_r2_lo']:+.3f},{r['delta_r2_hi']:+.3f}], "
                        f"{r['fraction_resamples_improved']:.1%} of resamples improved "
                        f"-> {r['verdict']}")
        elif r.get("paired_note"):
            logger.info(f"      {r['paired_note']}")

    for _, r in summary.iterrows():
        if r["n_sites"] < 2:
            continue
        logger.info(f"  across {int(r['n_sites'])} sites, {r['method']} iter "
                    f"{r['iteration']}: R2 mean={r['r2_oof_mean']:+.4f} "
                    f"sd={r['r2_oof_sd']:.4f} range "
                    f"[{r['r2_oof_min']:+.3f},{r['r2_oof_max']:+.3f}]")
        if not pd.isna(r.get("delta_r2_mean", np.nan)):
            logger.info(f"      paired delta mean={r['delta_r2_mean']:+.4f} "
                        f"sd={r['delta_r2_sd']:.4f}; "
                        f"{int(r['n_sites_improved'])} improved, "
                        f"{int(r['n_sites_degraded'])} degraded")
            if r["n_sites_degraded"] and r["delta_r2_mean"] > 0:
                logger.warning("      the mean improved while at least one site got "
                               "worse: report the spread, not the mean")
