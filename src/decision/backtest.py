"""Backtest of empty/full alerts against real stockouts in the GBFS snapshots.

    python -m src.models.predict 2026-10-15 2026-11-07   # forecasts with archived-forecast weather (first)
    python -m src.decision.backtest
    python -m src.decision.backtest score 2026-11-07 2026-12-01 reports/alerts_nov [forecasts.parquet]
        # frozen levels, no tuning; origins whose 3 h window lacks forecasts are dropped

Origins: whole UTC hours with a snapshot within 5 min (not right after a feed gap). For each renting station:
actual empty = num_bikes_available = 0 in some snapshot in (t0, t0 + 3 h]; actual full = num_docks_available = 0.
A pair is dropped (not counted as "no stockout") when its window has a feed gap > 30 min, a non-renting snapshot,
or ends before t0 + 2 h 45 min. Alert levels are tuned by F1 on origins whose window ends before HOLDOUT, then
scored once on origins from HOLDOUT on. Overlapping windows make pairs correlated: treat counts as indicative.

Citi Bike's own rebalancing changes stock after t0, so some "false alarms" were averted stockouts: precision is a
lower bound. Forecast accuracy on October: python -m src.models.evaluate --live (reports/OCTOBER_REPORT.md).
"""
import json

import duckdb
import numpy as np
import pandas as pd

from src.decision.rebalance import (DEFAULT_LEVELS, LOOKAHEAD_H, STATUS, THRESHOLDS, assess, info_sql,
                                    risk_scores)
from src.models.predict import FORECASTS, P90_SUM

HOLDOUT = pd.Timestamp("2026-10-26", tz="America/New_York").tz_convert("UTC")
GRID = np.arange(0, 8.5, 0.5)  # candidate alert levels
OUT = "reports/backtest_alerts.csv"


def pairs(status: str = STATUS) -> pd.DataFrame:
    return duckdb.sql(f"""
        WITH info AS ({info_sql()}),
        st AS (
            SELECT s.fetched_at, i.station_id, s.num_bikes_available AS bikes, s.num_docks_available AS docks,
                   s.is_renting = 1 AND s.is_installed = 1 AS ok, s.after_outage
            FROM '{status}' s JOIN info i ON i.gbfs_id = s.station_id
        ),
        snaps AS (SELECT DISTINCT fetched_at AS f, after_outage,
                         date_trunc('hour', fetched_at + INTERVAL 5 MINUTE) AS t0 FROM st),
        o AS (
            SELECT t0, arg_min(f, abs(epoch(f) - epoch(t0))) AS f FROM snaps
            WHERE abs(epoch(f) - epoch(t0)) <= 300 AND NOT after_outage GROUP BY t0
        ),
        base AS (
            SELECT o.t0, o.f, st.station_id, st.bikes, st.bikes + st.docks AS slots
            FROM o JOIN st ON st.fetched_at = o.f WHERE st.ok AND st.bikes + st.docks > 0
        )
        SELECT b.t0, b.station_id, b.bikes, b.slots,
               min(s.bikes) = 0 AS actual_empty, min(s.docks) = 0 AS actual_full
        FROM base b JOIN st s ON s.station_id = b.station_id
         AND s.fetched_at > b.f AND s.fetched_at <= b.f + INTERVAL {LOOKAHEAD_H} HOUR
        GROUP BY ALL
        HAVING NOT bool_or(s.after_outage) AND bool_and(s.ok)
           AND max(s.fetched_at) >= b.f + INTERVAL {LOOKAHEAD_H * 60 - 15} MINUTE
    """).df()


def prf(alert, actual) -> dict:
    tp = int((alert & actual).sum())
    p, r = tp / max(int(alert.sum()), 1), tp / max(int(actual.sum()), 1)
    return {"alerts": int(alert.sum()), "stockouts": int(actual.sum()), "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


def main() -> None:
    p = pairs()
    fc = pd.read_parquet(FORECASTS)
    assert fc.ts_utc.min() <= p.t0.min() and fc.ts_utc.max() >= p.t0.max() + pd.Timedelta(hours=LOOKAHEAD_H - 1), \
        "forecasts don't cover the snapshots; rerun src.models.predict"
    with open(P90_SUM) as f:
        corr = json.load(f)
    a = assess(p, fc, corr)
    sc = risk_scores(a)
    tune = (a.t0 + pd.Timedelta(hours=LOOKAHEAD_H)) <= HOLDOUT
    hold = a.t0 >= HOLDOUT
    print(f"pairs: tune {tune.sum():,} ({a.t0[tune].nunique()} origins), hold-out {hold.sum():,} "
          f"({a.t0[hold].nunique()} origins, {a.t0[hold].min()} to {a.t0[hold].max()})")

    rows, best = [], {}
    for kind in ("empty", "full"):
        actual = a[f"actual_{kind}"]
        # stations not at risk now under the default level: what persistence can never catch
        new = sc[f"{kind}_persistence"] > DEFAULT_LEVELS[kind]
        for variant in ("point", "cautious", "persistence"):
            col = kind if variant == "point" else f"{kind}_{variant}"
            f1 = [prf(sc.loc[tune, col] <= lv, actual[tune])["f1"] for lv in GRID]
            best[col] = float(GRID[int(np.argmax(f1))])
            for name, lv in (("default", DEFAULT_LEVELS[kind]), ("tuned", best[col])):
                for split, m in (("tune", tune), ("holdout", hold), ("holdout_not_at_risk_now", hold & new)):
                    rows.append({"kind": kind, "variant": variant, "level_from": name, "level": lv, "split": split,
                                 **prf(sc.loc[m, col] <= lv, actual[m])})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, float_format="%.4f")
    with open(THRESHOLDS, "w") as f:
        json.dump({"levels": {k: best[k] for k in DEFAULT_LEVELS}, "persistence": {k: v for k, v in best.items()
                   if k.endswith("persistence")}, "tuned_on": f"GBFS origins with window ending before {HOLDOUT}",
                   "objective": "F1 per kind and variant"}, f, indent=1)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(out.to_string(index=False, float_format="%.3f"))
    print("tuned levels:", best)


def prf_ci(alert, actual, day, n_boot: int = 4000, seed: int = 0) -> dict:
    """prf() plus 95% intervals for precision and recall, resampling whole local days."""
    g = pd.DataFrame({"tp": alert & actual, "a": alert, "s": actual}).astype(int).groupby(np.asarray(day)).sum()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    tp, al, st = (g[c].to_numpy()[idx].sum(1) for c in ("tp", "a", "s"))
    p, r = tp / np.maximum(al, 1), tp / np.maximum(st, 1)
    return {**prf(alert, actual), "precision_lo": np.quantile(p, 0.025), "precision_hi": np.quantile(p, 0.975),
            "recall_lo": np.quantile(r, 0.025), "recall_hi": np.quantile(r, 0.975)}


def profile_forecasts(t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """The published profile (recent_profile -> profile -> 0) as a forecast frame for assess(); P90 = mean."""
    from src.models.data import FEATURES
    from src.models.evaluate import baseline

    f = duckdb.sql(f"""SELECT station_id, ts_utc, pu_recent_profile, pu_profile, dr_recent_profile, dr_profile
                       FROM {FEATURES} WHERE ts_utc >= '{t0}' AND ts_utc < '{t1}'""").df()
    f["station_id"], f["ts_utc"] = f["station_id"].astype(str), f["ts_utc"].dt.tz_convert("UTC")
    for t, target in (("pu", "pickups"), ("dr", "dropoffs")):
        f[f"{t}_mean"] = f[f"{t}_p90"] = baseline(f, target, "published")
    return f[["station_id", "ts_utc", "pu_mean", "pu_p90", "dr_mean", "dr_p90"]]


def score(start: str, end: str, out: str, forecasts: str = FORECASTS) -> None:
    """Score alerts at the FROZEN levels (models/alert_thresholds.json) on origins in [start, end) local, per
    docs/EVALUATION_PROTOCOL.md. Adds the profile projection (stock projected with the published profile), its
    level tuned by F1 on the same Oct 15-25 origins as the others. Writes <out>.csv and <out>_pr_curves.csv."""
    tz = "America/New_York"
    t0, t1 = (pd.Timestamp(x, tz=tz).tz_convert("UTC") for x in (start, end))
    p = pairs()
    p["t0"] = p["t0"].dt.tz_convert("UTC")
    tune = p[(p.t0 + pd.Timedelta(hours=LOOKAHEAD_H) <= HOLDOUT) & (p.t0 >= "2026-10-15")].reset_index(drop=True)
    p = p[(p.t0 >= t0) & (p.t0 < t1)].reset_index(drop=True)
    fc = pd.read_parquet(forecasts)
    fc["ts_utc"] = pd.to_datetime(fc["ts_utc"], utc=True)
    hours = set(fc.ts_utc.unique())  # issued logs cover only some hours: keep origins whose whole window has forecasts
    ok = np.logical_and.reduce([(p.t0 + pd.Timedelta(hours=h)).isin(hours) for h in range(LOOKAHEAD_H)])
    print(f"origins with forecasts for the whole window: {p.t0[ok].nunique()} of {p.t0.nunique()}")
    p = p[ok].reset_index(drop=True)
    with open(P90_SUM) as f:
        corr = json.load(f)
    with open(THRESHOLDS) as f:
        th = json.load(f)
    lv = {**th["levels"], **th["persistence"]}
    prof_fc = profile_forecasts(tune.t0.min(), p.t0.max() + pd.Timedelta(hours=LOOKAHEAD_H))
    sc = risk_scores(assess(p, fc, corr))
    prof, prof_tune = (risk_scores(assess(x, prof_fc, corr)) for x in (p, tune))
    day = p["t0"].dt.tz_convert(tz).dt.date
    print(f"{len(p):,} pairs, {p.t0.nunique()} origins, {day.nunique()} days; tune {len(tune):,} pairs")

    rows, curves = [], []
    for kind in ("empty", "full"):
        actual = p[f"actual_{kind}"]
        f1 = [prf(prof_tune[kind] <= x, tune[f"actual_{kind}"])["f1"] for x in GRID]
        lv[f"{kind}_profile"] = float(GRID[int(np.argmax(f1))])
        onset = sc[f"{kind}_persistence"] > DEFAULT_LEVELS[kind]
        scores = {"point": sc[kind], "cautious": sc[f"{kind}_cautious"], "current stock": sc[f"{kind}_persistence"],
                  "profile projection": prof[kind]}
        levels = {"point": lv[kind], "cautious": lv[f"{kind}_cautious"],
                  "current stock": lv[f"{kind}_persistence"], "profile projection": lv[f"{kind}_profile"]}
        for method, s in scores.items():
            for subset, m in (("all", np.ones(len(p), bool)), ("onset", onset)):
                rows.append({"kind": kind, "method": method, "level": levels[method], "subset": subset,
                             **prf_ci(s[m] <= levels[method], actual[m], day[m])})
                curves += [{"kind": kind, "method": method, "subset": subset, "level": x,
                            **prf(s[m] <= x, actual[m])} for x in GRID]
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).to_csv(f"{out}_pr_curves.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200):
        print(res.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["score"]:  # score START END OUT [FORECASTS] (local dates, END exclusive)
        score(*sys.argv[2:])
    else:
        main()
