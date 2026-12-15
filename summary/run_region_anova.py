from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests
from config import require_resolved_paths

CONDITIONS = ["LNM", "MNM", "HNM"]

def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    if len(pvals) == 0:
        return pvals
    order = np.argsort(pvals)
    m = len(pvals)
    out = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        out[idx] = running
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--prefix", default="region100_")
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.run_dir) / "anova"
    require_resolved_paths({"TRAIN_REGION200":Path(args.train),"VAL_REGION200":Path(args.val),"OUTPUT_ROOT":Path(args.run_dir),"OUTPUT_ANOVA":out_dir})
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    if status_path.exists():
        try:
            if json.loads(status_path.read_text(encoding="utf-8")).get("status") == "completed":
                print("ANOVA already completed:", out_dir)
                return
        except Exception:
            pass
    status_path.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    frame = pd.concat([pd.read_excel(args.train), pd.read_excel(args.val)], ignore_index=True)
    prefixes = [p for p in args.prefix.split(",") if p]
    features = [c for c in frame.columns if any(c.startswith(p) for p in prefixes)]
    if not features:
        raise SystemExit(f"No feature columns with prefix {args.prefix}")
    frame = frame[frame["Condition"].isin(CONDITIONS)].copy()
    if "Modality" in frame.columns:
        frame = frame[frame["Modality"].astype(str).str.lower().eq("written")].copy()
    summary = frame.groupby(["Subject", "Condition"], as_index=False)[features].mean()
    complete = summary.groupby("Subject")["Condition"].nunique()
    subjects = complete[complete == len(CONDITIONS)].index
    summary = summary[summary["Subject"].isin(subjects)].copy()

    rows = []
    posthoc = []
    for feat in features:
        data = summary[["Subject", "Condition", feat]].dropna()
        if data["Subject"].nunique() < 2:
            continue
        fit = AnovaRM(data=data, depvar=feat, subject="Subject", within=["Condition"]).fit()
        table = fit.anova_table.reset_index()
        r = table.iloc[0]
        F = float(r["F Value"]); df1 = float(r["Num DF"]); df2 = float(r["Den DF"]); p = float(r["Pr > F"])
        eta = F * df1 / (F * df1 + df2) if (F * df1 + df2) > 0 else np.nan
        rows.append({"Feature": feat, "F_value": F, "NumDF": df1, "DenDF": df2, "p_raw": p, "partial_eta2": eta, "N_subjects": int(data["Subject"].nunique())})
        wide = data.pivot(index="Subject", columns="Condition", values=feat)
        pairs = []; ps = []
        for a, b in itertools.combinations(CONDITIONS, 2):
            if a not in wide.columns or b not in wide.columns:
                continue
            paired = wide[[a, b]].dropna()
            if len(paired) < 2:
                continue
            t, pv = ttest_rel(paired[a], paired[b])
            pairs.append((a, b, t, pv, len(paired))); ps.append(pv)
        if ps:
            corrected = multipletests(ps, method="holm")[1]
            for (a, b, t, pv, n), cp in zip(pairs, corrected):
                posthoc.append({"Feature": feat, "Contrast": f"{a} - {b}", "t_value": t, "p_raw": pv, "p_holm_within_feature": cp, "N_subjects": n})

    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm_across_features"] = holm(res["p_raw"].to_numpy())
    res.to_csv(out_dir / "anova_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(posthoc).to_csv(out_dir / "posthoc_results.csv", index=False, encoding="utf-8-sig")
    audit = {"rows": int(len(frame)), "subjects": int(len(subjects)), "conditions": CONDITIONS, "n_features": len(features), "prefix": args.prefix, "train": args.train, "val": args.val}
    (out_dir / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "completed", **audit}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ANOVA results:", out_dir / "anova_results.csv")

if __name__ == "__main__":
    main()
