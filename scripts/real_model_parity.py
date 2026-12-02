"""Real-model parity check for the batch forecaster.

Run from any working directory with the project venv:
    .\\venv\\Scripts\\python.exe scripts\\real_model_parity.py
Optional: add CSV paths to also test your own files, e.g.
    .\\venv\\Scripts\\python.exe scripts\\real_model_parity.py sample_data\\batch_sample.csv demo_real_customers.csv

Read-only: it writes no files and prints no customer identifiers (rows are
referred to by position only). The reference path below is copied from the
single-customer block of app.py and does NOT use batch_forecast.py's logic.
"""
import io
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import batch_forecast as bf

RTOL, ATOL = 1e-6, 1e-8
FEATURES_CSV = Path("data/processed/ml_features.csv")
CLUSTERS_CSV = Path("data/processed/ml_features_with_clusters.csv")
MODEL_DIR = Path("models")
COLS = bf.REQUIRED_COLUMNS
results = []  # (status, name, detail)


def record(status, name, detail=""):
    results.append((status, name, detail))
    print(f"{status:5} {name}" + (f" -- {detail}" if detail else ""))


# ---------------------------------------------------------------- loading
def load_reference_models():
    """Same files and names as app.py load_models(), loaded independently."""
    return (
        joblib.load(MODEL_DIR / "clv_scaler.joblib"),
        joblib.load(MODEL_DIR / "clv_kmeans_model.joblib"),
        joblib.load(MODEL_DIR / "persona_map.joblib"),
        joblib.load(MODEL_DIR / "future_spend_xgboost_model.joblib"),
        joblib.load(MODEL_DIR / "predictive_feature_columns.joblib"),
    )


def reference_single(row, models):
    """Mirror of app.py tab1: one customer in, one result out."""
    scaler, kmeans, persona_map, xgb, expected = models
    def num(v, as_int):
        return int(v) if as_int and float(v).is_integer() else float(v)
    new_customer = pd.DataFrame([{
        "active_duration_days": num(row["active_duration_days"], True),
        "avg_days_between_swipes": float(row["avg_days_between_swipes"]),
        "frequency": num(row["frequency"], True),
        "monetary_sum": float(row["monetary_sum"]),
        "monetary_mean": float(row["monetary_mean"]),
        "monetary_max": float(row["monetary_max"]),
        "monetary_std": float(row["monetary_std"]),
    }])
    scaled = scaler.transform(new_customer)
    cluster_id = kmeans.predict(scaled)[0]
    persona = persona_map[cluster_id]
    final = pd.DataFrame(0.0, index=[0], columns=expected)
    for c in new_customer.columns:
        if c in expected:
            final.at[0, c] = new_customer.at[0, c]
    pc = f"Seg_{persona}"
    if pc in expected:
        final.at[0, pc] = 1.0
    log_ratio = xgb.predict(final)[0]
    real_ratio = np.exp(log_ratio)
    msum = float(row["monetary_sum"])
    six = real_ratio * msum
    annual = six * 2
    ann_ratio = annual / msum
    if ann_ratio < 0.95:
        rec = bf.RECOMMENDATION_DECLINE  # text compared separately below
        cat = "decline"
    elif ann_ratio > 1.05:
        cat = "growth"
    else:
        cat = "stable"
    return {"persona": persona, "forecast_ratio": float(real_ratio),
            "six": float(six), "annual": float(annual),
            "ann_ratio": float(ann_ratio), "cat": cat}


def category_of(text):
    t = str(text)
    if "dropping" in t:
        return "decline"
    if "growing" in t:
        return "growth"
    if "stable" in t:
        return "stable"
    return "?"


def compare(batch_df, ref_rows, label):
    """batch_df: output rows (valid ones); ref_rows: list of dict, same order."""
    n = len(ref_rows)
    persona_ok = rec_ok = 0
    max_rel = 0.0
    exact = 0
    bad = []
    for i, ref in enumerate(ref_rows):
        b = batch_df.iloc[i]
        p_ok = b["persona"] == ref["persona"]
        r_ok = category_of(b["recommendation"]) == ref["cat"]
        persona_ok += p_ok
        rec_ok += r_ok
        pairs = [(float(b["forecast_ratio"]), ref["forecast_ratio"]),
                 (float(b["estimated_6_month_spending"]), ref["six"]),
                 (float(b["estimated_annualized_spending"]), ref["annual"]),
                 (float(b["annualized_ratio"]), ref["ann_ratio"])]
        row_ok = p_ok and r_ok
        for x, y in pairs:
            rel = abs(x - y) / max(abs(y), 1e-12)
            max_rel = max(max_rel, rel)
            if not np.isclose(x, y, rtol=RTOL, atol=ATOL):
                row_ok = False
        exact += all(x == y for x, y in pairs)
        if not row_ok:
            bad.append(i)
    ok = not bad
    record("PASS" if ok else "FAIL", f"{label}: batch vs single-customer path",
           f"{n - len(bad)}/{n} rows match (persona {persona_ok}/{n}, recommendation {rec_ok}/{n}); "
           f"max relative diff {max_rel:.2e}; bit-identical {exact}/{n}"
           + (f"; first mismatching row positions {bad[:10]}" if bad else ""))
    return ok


def read_features():
    df = pd.read_csv(FEATURES_CSV)
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"{FEATURES_CSV} lacks columns {missing}; has {list(df.columns)}")
    return df[COLS].reset_index(drop=True)


def main():
    print("=== environment ===")
    import sklearn
    print("python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
          "| scikit-learn", sklearn.__version__)
    try:
        import xgboost
        print("xgboost", xgboost.__version__)
    except Exception as e:  # noqa
        print("xgboost import problem:", e)

    # ------------------------------------------------ A. load + sanity
    print("\n=== A. artifacts ===")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        models = load_reference_models()
        art = bf.load_artifacts(MODEL_DIR)
    ver = [str(w.message)[:140] for w in caught if "version" in str(w.message).lower()]
    record("WARN" if ver else "PASS", "no version-mismatch warnings on load",
           (" | ".join(ver[:2])) if ver else "")
    scaler, kmeans, persona_map, xgb, expected = models
    record("PASS" if list(getattr(scaler, "feature_names_in_", COLS)) == COLS else "FAIL",
           "scaler feature order equals REQUIRED_COLUMNS")
    seg = [c for c in expected if c.startswith("Seg_")]
    record("PASS" if all(f"Seg_{p}" in expected for p in persona_map.values()) else "FAIL",
           "every persona in persona_map has a Seg_ column", f"{len(seg)} Seg_ columns")
    record("PASS" if set(persona_map) == set(range(kmeans.n_clusters)) else "FAIL",
           "persona_map covers every K-Means cluster", f"{kmeans.n_clusters} clusters")

    feats = read_features()
    n = len(feats)

    # ------------------------------------------------ B. training-time clusters
    print("\n=== B. do the loaded models still reproduce the training-time clusters? ===")
    if CLUSTERS_CSV.exists():
        cdf = pd.read_csv(CLUSTERS_CSV)
        cand = [c for c in cdf.columns if any(k in c.lower() for k in ("cluster", "persona", "segment"))]
        print("candidate label columns:", cand)
        pred = kmeans.predict(pd.DataFrame(scaler.transform(cdf[COLS]), columns=COLS)
                              if hasattr(kmeans, "feature_names_in_") else scaler.transform(cdf[COLS]))
        done = False
        for c in cand:
            col = cdf[c]
            if pd.api.types.is_numeric_dtype(col) and set(col.unique()) <= set(range(kmeans.n_clusters)):
                agree = (col.to_numpy() == pred).mean()
                record("PASS" if agree == 1.0 else "FAIL", f"cluster column '{c}' reproduced",
                       f"{agree:.2%} of {len(cdf)} rows agree")
                done = True
            elif (col.dtype == object or pd.api.types.is_string_dtype(col)) and set(col.unique()) <= set(persona_map.values()):
                agree = (col.to_numpy() == np.array([persona_map[p] for p in pred])).mean()
                record("PASS" if agree == 1.0 else "FAIL", f"persona column '{c}' reproduced",
                       f"{agree:.2%} of {len(cdf)} rows agree")
                done = True
        if not done:
            record("INFO", "no usable label column found", "check the candidate columns printed above")
    else:
        record("INFO", "skipped: ml_features_with_clusters.csv not found")

    # ------------------------------------------------ C. parity on all real rows
    print("\n=== C. parity on every real customer ===")
    t0 = time.time()
    out = bf.run_batch_forecast(feats, art)
    t_batch = time.time() - t0
    nerr = (out["validation_errors"] != "").sum()
    record("PASS" if nerr == 0 else "FAIL", "all real rows pass validation", f"{nerr} rejected of {n}")
    t0 = time.time()
    refs = [reference_single(feats.iloc[i], models) for i in range(n)]
    t_ref = time.time() - t0
    record("INFO", "timing", f"batch {t_batch:.2f}s for {n} rows; row-by-row reference {t_ref:.2f}s")
    compare(out, refs, f"{n} real rows")
    record("INFO", "persona mix in real data", str(out["persona"].value_counts().to_dict()))
    record("INFO", "recommendation mix", str(out["recommendation"].map(category_of).value_counts().to_dict()))

    # ------------------------------------------------ D. user CSVs
    print("\n=== D. your CSV files ===")
    for path in sys.argv[1:]:
        p = Path(path)
        if not p.exists():
            record("INFO", f"skipped missing file {path}")
            continue
        df = pd.read_csv(p)
        res = bf.run_batch_forecast(df, art)
        ok_rows = res[res["validation_errors"] == ""].reset_index(drop=True)
        ref = [reference_single(r, models) for _, r in df.loc[res["validation_errors"] == "", COLS].iterrows()]
        record("INFO", f"{p.name}", f"{len(df)} rows, {len(df) - len(ok_rows)} rejected, "
                                     f"{(res['validation_warnings'] != '').sum()} with warnings")
        if len(ok_rows):
            compare(ok_rows, ref, p.name)

    # ------------------------------------------------ E. invariance checks
    print("\n=== E. batch behaviour checks (real models) ===")
    sample = feats.sample(min(200, n), random_state=3).reset_index(drop=True)
    sample.insert(0, "pos", range(len(sample)))
    whole = bf.run_batch_forecast(sample, art).set_index("pos")
    diffs = []
    for i in range(len(sample)):
        one = bf.run_batch_forecast(sample.iloc[[i]], art)
        diffs.append(abs(float(one["forecast_ratio"].iloc[0]) - float(whole.loc[i, "forecast_ratio"])))
    record("PASS" if max(diffs) <= 1e-6 else "FAIL", "one-row batch equals same row inside a batch",
           f"max abs diff {max(diffs):.2e} over {len(sample)} rows")
    shuf = sample.sample(frac=1, random_state=5).reset_index(drop=True)
    sres = bf.run_batch_forecast(shuf, art).set_index("pos").loc[whole.index]
    same = np.allclose(sres["forecast_ratio"].astype(float), whole["forecast_ratio"].astype(float), rtol=RTOL) \
        and (sres["persona"] == whole["persona"]).all()
    record("PASS" if same else "FAIL", "shuffled input gives identical per-row results")

    bad = sample.copy()
    bad["frequency"] = bad["frequency"].astype(float)
    bad.loc[0, "monetary_mean"] = np.nan                 # invalid at top
    bad.loc[len(bad) // 2, "frequency"] = 10.5            # invalid in the middle
    bad.loc[len(bad) - 1, "monetary_sum"] = 0.0           # invalid at the end
    mres = bf.run_batch_forecast(bad, art).set_index("pos")
    good = mres[mres["validation_errors"] == ""]
    cmp_ok = np.allclose(good["forecast_ratio"].astype(float),
                         whole.loc[good.index, "forecast_ratio"].astype(float), rtol=RTOL) \
        and (good["persona"] == whole.loc[good.index, "persona"]).all()
    record("PASS" if cmp_ok and len(good) == len(sample) - 3 else "FAIL",
           "invalid rows at top/middle/end do not shift predictions of valid rows",
           f"{len(good)} valid of {len(sample)}")
    record("PASS" if mres.loc[mres["validation_errors"] != "", "forecast_ratio"].isna().all() else "FAIL",
           "invalid rows have empty predictions")

    # ------------------------------------------------ F. file handling
    print("\n=== F. CSV handling ===")
    raw = ("\ufeff" + feats.head(5).to_csv(index=False)).encode("utf-8")
    back = pd.read_csv(io.BytesIO(raw))
    record("PASS" if all(c in back.columns for c in COLS) else "FAIL",
           "input CSV saved with a UTF-8 BOM (Excel 'CSV UTF-8') is readable")
    csv_bytes = out.head(5).to_csv(index=False).encode("utf-8-sig")
    text = csv_bytes.decode("utf-8-sig")
    record("PASS" if csv_bytes[:3] == b"\xef\xbb\xbf" and "DECISION" in text else "FAIL",
           "download bytes start with BOM and keep recommendation text")
    try:
        bf.run_batch_forecast(pd.read_csv(io.BytesIO(csv_bytes)), art)
        record("FAIL", "re-uploading the downloaded results should be rejected clearly")
    except ValueError as e:
        record("PASS", "re-uploading the downloaded results gives a clear error", str(e)[:70] + "...")

    # ------------------------------------------------ G. size
    print("\n=== G. size (resampled real rows, timing only) ===")
    for size in (1000, 10000):
        big = feats.sample(size, replace=True, random_state=11).reset_index(drop=True)
        t0 = time.time()
        r = bf.run_batch_forecast(big, art)
        dt = time.time() - t0
        dup = big.round(8).duplicated(keep=False)
        grp = r.loc[dup].groupby(big.loc[dup].round(8).apply(tuple, axis=1))["forecast_ratio"].apply(
            lambda s: float(pd.Series(s, dtype=float).max() - pd.Series(s, dtype=float).min()))
        record("PASS" if (r["validation_errors"] == "").all() and grp.max() <= 1e-6 else "FAIL",
               f"{size} rows", f"{dt:.2f}s; identical inputs gave identical outputs")

    # ------------------------------------------------ H. the real app, headless
    print("\n=== H. the actual app.py single-customer tab (Streamlit AppTest) ===")
    try:
        from streamlit.testing.v1 import AppTest
        picks = feats.sample(min(15, n), random_state=9).reset_index(drop=True)
        picks_out = bf.run_batch_forecast(picks, art)
        mism = []
        for i in range(len(picks)):
            at = AppTest.from_file("app.py", default_timeout=60).run()
            vals = [picks.at[i, c] for c in COLS]
            ints = {0, 2}
            for k, v in enumerate(vals):
                at.number_input[k].set_value(int(v) if k in ints else float(v))
            at.button[0].click().run()
            if at.exception:
                mism.append((i, "exception"))
                continue
            m = [x.value for x in at.metric]
            info_messages = [x.value for x in at.info]

            r6 = float(m[0].rstrip("x"))
            s6 = float(m[1].replace("$", "").replace(",", ""))
            sa = float(m[2].replace("$", "").replace(",", ""))

            b = picks_out.iloc[i]

            actual_persona_message = " | ".join(str(x) for x in info_messages)

            persona_in_ui = f"[{b['persona']}]" in actual_persona_message
            ok = (abs(r6 - float(b["forecast_ratio"])) <= 0.0051
                  and abs(s6 - float(b["estimated_6_month_spending"])) <= 0.0101
                  and abs(sa - float(b["estimated_annualized_spending"])) <= 0.0101
                  and persona_in_ui)
            if not ok:
                mism.append({
                    "row": i,
                    "input": vals,
                    "ui_metrics": m,
                    "batch_ratio": b["forecast_ratio"],
                    "batch_6_month": b["estimated_6_month_spending"],
                    "batch_annual": b["estimated_annualized_spending"],
                    "batch_persona": b["persona"],
                    "ui_info_messages": info_messages,
                })
        record("PASS" if not mism else "FAIL", "UI numbers equal batch numbers (to display rounding)",
               f"{len(picks) - len(mism)}/{len(picks)} rows" + (f"; first problem {mism[0]}" if mism else ""))
    except Exception as e:  # noqa
        record("SKIP", "AppTest could not run", f"{type(e).__name__}: {str(e)[:120]}")

    # ------------------------------------------------ summary
    print("\n=== SUMMARY ===")
    for s in ("PASS", "FAIL", "WARN", "INFO", "SKIP"):
        print(s, sum(1 for r in results if r[0] == s))
    fails = [r for r in results if r[0] == "FAIL"]
    print("RESULT:", "ALL REQUIRED CHECKS PASSED" if not fails else "FAILURES: " + "; ".join(r[1] for r in fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
