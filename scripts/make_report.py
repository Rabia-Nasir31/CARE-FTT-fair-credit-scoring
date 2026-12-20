"""Aggregate raw results into tables (markdown/CSV) and figures (PNG).

    python scripts/make_report.py            # uses every dataset found in results/
"""
from __future__ import annotations

import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fairctt.data import describe, load_dataset  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
OURS = "CARE-FTT (ours)"
CFFTT = "CF-FTT (EO+CF)"
RENAME = {"CF-FTT (ours)": CFFTT}   # name used before CARE-FTT existed
# validated categorical palette (fixed order), text inks and grid
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130, "savefig.bbox": "tight",
})
MODEL_ORDER = ["Logistic Regression", "LogReg + Reweighing", "Fairlearn ExpGrad (EO)", "XGBoost",
               "XGBoost + Reweighing", "LightGBM", "CatBoost", "TabNet", "MLP", "ResNet", "TabM",
               "FT-Transformer", "FT-T + DP reg", "FT-T + EO reg", "FT-T + CF-consistency only",
               "FT-T + Attn-CF only", "FT-T + Recourse-parity only", CFFTT, "CARE w/o EO", "CARE w/o CF",
               "CARE + Attn-CF", OURS]
ABLATION = ["FT-Transformer", "FT-T + EO reg", "FT-T + CF-consistency only", "FT-T + Attn-CF only",
            "FT-T + Recourse-parity only", CFFTT, "CARE w/o EO", "CARE w/o CF", "CARE + Attn-CF", OURS]


def load_art(ds, seed=None):
    """Merge the artifact files of one seed (main run + runs added later with --tag)."""
    if seed is None:  # lowest seed that has artifacts
        import re
        seeds = sorted({int(re.search(r"seed(\d+)", f).group(1))
                        for f in glob.glob(os.path.join(RES, ds, "artifacts_seed*.pkl"))})
        seed = seeds[0]
    art = {}
    for f in sorted(glob.glob(os.path.join(RES, ds, f"artifacts_seed{seed}*.pkl"))):
        a = pickle.load(open(f, "rb"))
        for k, v in a.items():
            if isinstance(v, dict):
                art.setdefault(k, {}).update({RENAME.get(m, m): x for m, x in v.items()})
            else:
                art[k] = v
    return art


def read_csvs(pattern):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))])
    df["model"] = df["model"].replace(RENAME)
    if "cost_unpriv" in df.columns:  # older runs did not store the signed gap
        df["recourse_gap_signed"] = df["cost_unpriv"] - df["cost_priv"]
    return df.drop_duplicates(subset=[c for c in ("model", "seed", "constrained") if c in df.columns], keep="last")
METRICS = [("auc", "AUC ↑"), ("acc", "Acc ↑"), ("bal_acc", "Bal.Acc ↑"), ("f1", "F1 ↑"), ("ece", "ECE ↓"),
           ("dp_diff", "ΔDP ↓"), ("di_ratio", "DI ratio ↑"), ("eo_diff", "ΔEO ↓"), ("eop_diff", "ΔEOpp ↓"),
           ("cf_flip_rate", "CF flip ↓"), ("train_sec", "Train s")]


def fmt(m, s, digits=3):
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(map(str, r.values)) + " |")
    return "\n".join(out)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  figure", name)


def dataset_details(datasets):
    rows = [describe(load_dataset(ds, 0)) for ds in datasets]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "dataset_details.csv"), index=False)
    fig, ax = plt.subplots(figsize=(3.2 * len(rows) + 1, 3.4))
    x = np.arange(len(rows))
    w = 0.36
    for k, (col, lab, c) in enumerate([("fav_rate_privileged", "privileged (male)", C[0]),
                                       ("fav_rate_unprivileged", "unprivileged (female)", C[1])]):
        v = df[col].astype(float).values
        ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=c, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 0.5) * w, vi + 0.01, f"{vi:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [f"{r['dataset']}\n(n={r['rows']:,})" for r in rows])
    ax.set_ylabel("Favourable-outcome rate (ground truth)")
    ax.set_title("Label imbalance between groups in the raw data")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1)
    save(fig, "dataset_group_base_rates.png")
    return df


def aggregate(ds):
    if not glob.glob(os.path.join(RES, ds, "metrics_seed*.csv")):
        return None, None
    raw = read_csvs(os.path.join(RES, ds, "metrics_seed*.csv"))
    raw.to_csv(os.path.join(RES, ds, "metrics_raw.csv"), index=False)
    g = raw.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    order = [m for m in MODEL_ORDER if m in mean.index]
    tab = pd.DataFrame({"Model": order})
    for k, lab in METRICS:
        tab[lab] = [fmt(mean.loc[m, k], std.loc[m, k], 1 if k == "train_sec" else 3) for m in order]
    tab.to_csv(os.path.join(RES, ds, "summary.csv"), index=False)
    with open(os.path.join(RES, ds, "summary.md"), "w") as f:
        f.write(f"# {ds}: test-set results, mean ± std over {raw.seed.nunique()} seeds\n\n")
        f.write(md_table(tab))
    rec = read_csvs(os.path.join(RES, ds, "recourse_seed*.csv"))
    rec.to_csv(os.path.join(RES, ds, "recourse_raw.csv"), index=False)
    rg = rec.groupby(["model", "constrained"])
    rm, rs = rg.mean(numeric_only=True), rg.std(numeric_only=True).fillna(0)
    rcols = [("validity", "Validity ↑"), ("sparsity_mean_features_changed", "#Changed ↓"),
             ("cost_mean", "Cost ↓"), ("immutable_violation_rate", "Immutable viol. ↓"),
             ("plausibility_ratio", "Plausibility ratio ↓"), ("cost_priv", "Cost male"),
             ("cost_unpriv", "Cost female"), ("recourse_gap_signed", "Gap F−M (0 best)"),
             ("recourse_cost_gap", "|Gap| ↓"), ("robust_validity_retrain", "Valid after retrain ↑")]
    rtab = []
    for (m, c) in rm.index:
        r = {"Model": m, "Constraints": "yes" if c else "no"}
        for k, lab in rcols:
            if k not in rm.columns or pd.isna(rm.loc[(m, c), k]):
                r[lab] = "–"
                continue
            r[lab] = fmt(rm.loc[(m, c), k], rs.loc[(m, c), k], 2)
        rtab.append(r)
    rtab = pd.DataFrame(rtab)
    rtab["_o"] = rtab.Model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    rtab = rtab.sort_values(["_o", "Constraints"], ascending=[True, False]).drop(columns="_o")
    rtab.to_csv(os.path.join(RES, ds, "recourse_summary.csv"), index=False)
    with open(os.path.join(RES, ds, "recourse_summary.md"), "w") as f:
        f.write(md_table(rtab))
    return raw, rec


def fig_model_comparison(ds, raw):
    g = raw.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    order = [m for m in MODEL_ORDER if m in mean.index][::-1]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.36 * len(order) + 1.4), sharey=True)
    for ax, (k, lab) in zip(axes, [("auc", "Test AUC (higher is better)"),
                                   ("eo_diff", "Equalised-odds gap ΔEO (lower is better)"),
                                   ("cf_flip_rate", "Counterfactual flip rate (lower is better)")]):
        cols = [C[1] if m == OURS else C[0] for m in order]
        ax.barh(y, mean.loc[order, k], 0.7, xerr=std.loc[order, k], color=cols,
                error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", visible=False)
        if k == "auc":
            lo = max(0.5, mean.loc[order, k].min() - 0.06)
            ax.set_xlim(lo, min(1.0, mean.loc[order, k].max() + 0.03))
        for yi, m in zip(y, order):
            ax.text(mean.loc[m, k] + std.loc[m, k] + 0.002, yi, f"{mean.loc[m, k]:.3f}", va="center",
                    fontsize=7, color=INK)
    axes[0].set_yticks(y, order)
    fig.suptitle(f"{ds.capitalize()}: model comparison (mean ± std over {raw.seed.nunique()} seeds; orange = ours)",
                 fontweight="bold")
    save(fig, f"{ds}_model_comparison.png")


def fig_roc(ds):
    art = load_art(ds)
    show = ["Logistic Regression", "XGBoost", "CatBoost", "TabM", "FT-Transformer", OURS]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for i, m in enumerate(show):
        if m not in art["probs"]:
            continue
        p, _ = art["probs"][m]
        fpr, tpr, _ = roc_curve(art["y"], p)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=C[i], lw=2, label=f"{m} ({roc_auc_score(art['y'], p):.3f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{ds.capitalize()}: ROC curves (test set, seed 0)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, f"{ds}_roc.png")


def fig_tradeoff(ds, raw):
    files = glob.glob(os.path.join(RES, ds, "tradeoff_*.csv"))
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    mean = raw.groupby("model").mean(numeric_only=True)
    for m in mean.index:
        if m == OURS:
            ax.scatter(mean.loc[m, "eo_diff"], mean.loc[m, "auc"], s=140, marker="*", color=C[2], edgecolor="white",
                       lw=1, zorder=6, label=OURS)
            continue
        if m.startswith("CARE w/o") or m == "CARE + Attn-CF":
            continue
        ax.scatter(mean.loc[m, "eo_diff"], mean.loc[m, "auc"], s=40, color=NEUTRAL, edgecolor="white", lw=1, zorder=3)
        ax.annotate(m, (mean.loc[m, "eo_diff"], mean.loc[m, "auc"]), fontsize=6, color=INK2, alpha=0.8,
                    xytext=(4, 2), textcoords="offset points")
    if files:
        t = pd.concat([pd.read_csv(f) for f in files])
        seeds = sorted(t.seed.unique())
        # λ=0 is the plain FT-Transformer and λ=0.3 is CF-FTT from the main run: reuse them if not swept
        for lam, mname in ((0.0, "FT-Transformer"), (0.3, CFFTT)):
            if not (t.lam == lam).any():
                extra = raw[(raw.model == mname) & raw.seed.isin(seeds)].assign(lam=lam)
                t = pd.concat([t, extra[[c for c in t.columns if c in extra.columns]]])
        t = t.groupby("lam").mean(numeric_only=True).reset_index().sort_values("lam")
        ax.plot(t.eo_diff, t.auc, color=C[1], lw=1, ls=":", marker="o", ms=7, mec="white", mew=1.5, zorder=4,
                label=f"CF-FTT (EO+CF), λ sweep ({len(files) and pd.concat([pd.read_csv(f) for f in files]).seed.nunique()} seeds)")
        for _, r in t.iterrows():
            ax.annotate(f"λ={r.lam:g}", (r.eo_diff, r.auc), fontsize=7, color=INK, xytext=(4, -10),
                        textcoords="offset points")
    ax.set_xlabel("Equalised-odds gap ΔEO (lower = fairer)")
    ax.set_ylabel("Test AUC (higher = more accurate)")
    ax.set_title(f"{ds.capitalize()}: accuracy–fairness trade-off")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, f"{ds}_tradeoff.png")


def fig_group_rates(ds):
    art = load_art(ds)
    y, a = art["y"], art["a"]
    models = [m for m in ["XGBoost", "FT-Transformer", OURS] if m in art["probs"]]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        p, thr = art["probs"][m]
        yh = (p >= thr).astype(int)
        stats = {}
        for g in (1, 0):
            mk = a == g
            stats[g] = [yh[mk].mean(), yh[mk & (y == 1)].mean(), yh[mk & (y == 0)].mean()]
        x = np.arange(3)
        for k, (g, lab) in enumerate([(1, "male"), (0, "female")]):
            ax.bar(x + (k - 0.5) * 0.38, stats[g], 0.35, color=C[k], label=lab)
        ax.set_xticks(x, ["approval\nrate", "TPR", "FPR"])
        ax.set_title(m, fontsize=10)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Rate on test set")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    fig.suptitle(f"{ds.capitalize()}: group-wise decision rates (seed 0)", fontweight="bold")
    save(fig, f"{ds}_group_rates.png")


def fig_recourse(ds, rec):
    art = load_art(ds)
    cf = art.get("cf", {})
    if OURS in cf:
        freq = pd.Series(cf[OURS]["freq"]).sort_values()
        freq = freq[freq > 0]
        fig, ax = plt.subplots(figsize=(5.5, 0.3 * len(freq) + 1.2))
        ax.barh(freq.index, freq.values, 0.65, color=C[0])
        for i, v in enumerate(freq.values):
            ax.text(v + 0.005, i, f"{v:.0%}", va="center", fontsize=8, color=INK)
        ax.set_xlabel("Share of counterfactuals that change the feature")
        ax.set_title(f"{ds.capitalize()}: what rejected applicants are told to change\n(CARE-FTT, seed 0; immutable features never change)")
        ax.grid(axis="y", visible=False)
        save(fig, f"{ds}_recourse_features.png")
    # cost by group
    models = [m for m in ["FT-Transformer", "FT-T + EO reg", OURS] if m in cf]
    if models:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        data, pos, cols = [], [], []
        for i, m in enumerate(models):
            c, v, a = cf[m]["cost"], cf[m]["valid"], cf[m]["a"]
            for k, g in enumerate((1, 0)):
                data.append(c[v & (a == g)])
                pos.append(i * 3 + k)
                cols.append(C[k])
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_edgecolor("white")
        ax.set_xticks([i * 3 + 0.5 for i in range(len(models))], models)
        ax.set_ylabel("Recourse cost (normalised L1 + #categorical edits)")
        ax.set_title(f"{ds.capitalize()}: recourse cost by group (seed 0)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=C[0], label="male"), Patch(color=C[1], label="female")], loc="upper right")
        ax.grid(axis="x", visible=False)
        save(fig, f"{ds}_recourse_cost_by_group.png")
    # constraint ablation
    r = rec.groupby(["model", "constrained"]).immutable_violation_rate.mean().unstack()
    r = r.loc[[m for m in MODEL_ORDER if m in r.index]]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(r))
    ax.bar(x - 0.19, r[False], 0.36, color=C[1], label="unconstrained search")
    ax.bar(x + 0.19, r[True], 0.36, color=C[0], label="actionable (ours)")
    for xi, v in zip(x, r[False]):
        ax.text(xi - 0.19, v + 0.005, f"{v:.0%}", ha="center", fontsize=8, color=INK)
    for xi, v in zip(x, r[True]):
        ax.text(xi + 0.19, v + 0.005, f"{v:.0%}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, r.index)
    ax.set_ylabel("Counterfactuals that change an\nimmutable feature (age, sex, ...)")
    ax.set_title(f"{ds.capitalize()}: why actionability constraints matter")
    ax.legend()
    ax.grid(axis="x", visible=False)
    save(fig, f"{ds}_constraint_ablation.png")


def fig_training(ds):
    art = load_art(ds)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for i, m in enumerate(["FT-Transformer", "FT-T + EO reg", OURS]):
        h = pd.DataFrame(art["history"].get(m, []))
        if h.empty:
            continue
        for ax, k, lab in zip(axes, ["train_loss", "val_auc", "val_eo"],
                              ["Training loss", "Validation AUC", "Validation ΔEO"]):
            ax.plot(h.epoch, h[k], color=C[i], lw=2, label=m)
            ax.set_title(lab)
            ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{ds.capitalize()}: training curves (seed 0)", fontweight="bold")
    save(fig, f"{ds}_training_curves.png")


def fig_attention(ds):
    art = load_art(ds)
    att = art.get("attention", {})
    if not att:
        return
    names = art["feature_names"]
    df = pd.DataFrame(att, index=names)
    df = df.sort_values(df.columns[0])
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(df) + 1.2))
    yy = np.arange(len(df))
    for i, m in enumerate(df.columns):
        ax.barh(yy + (i - 0.5) * 0.4, df[m], 0.38, color=C[i if m != OURS else 1], label=m)
    ax.set_yticks(yy, df.index)
    ax.set_xlabel("Mean [CLS]→feature attention (all layers, test set)")
    ax.set_title(f"{ds.capitalize()}: what the transformer attends to")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, f"{ds}_attention_importance.png")


def cf_examples(ds):
    art = load_art(ds)
    ex = art.get("cf", {}).get(OURS, {}).get("examples", [])
    with open(os.path.join(RES, ds, "counterfactual_examples.md"), "w") as f:
        f.write(f"# {ds}: actionable counterfactuals from CARE-FTT (test set, seed 0)\n\n")
        f.write("| Applicant (row id) | P(approve) | Minimal actionable change that flips the decision |\n|---|---|---|\n")
        for rid, p, lines in ex:
            f.write(f"| {rid} | {p:.2f} | {'; '.join(lines) if lines else '(no valid recourse found)'} |\n")


def basepaper():
    """Our 10-split reproduction of Qi Xin (2026)'s protocol next to the numbers reported there."""
    f = os.path.join(RES, "basepaper", "metrics_raw.csv")
    if not os.path.exists(f):
        return
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_basepaper_protocol import REPORTED
    raw = read_csvs(os.path.join(RES, "basepaper", "metrics_raw*.csv"))
    g = raw.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "LightGBM",
             "LightGBM + Reweighing", "TabM", "FT-Transformer", CFFTT, OURS]
    order = [m for m in order if m in mean.index]
    rows = []
    for m in order:
        rep = REPORTED.get(m, {})
        r = {"Model": m}
        for k, lab in [("auc", "AUC"), ("acc", "Acc"), ("ece", "ECE"), ("dp_signed", "ΔApproval (F−M)"),
                       ("eo_diff", "ΔEO"), ("cf_flip_rate", "CF flip")]:
            r[f"{lab} (ours, 10 splits)"] = fmt(mean.loc[m, k], std.loc[m, k])
            if k in ("auc", "acc", "ece", "dp_signed", "eo_diff"):
                r[f"{lab} (Qi Xin 2026)"] = f"{rep[k]:.4f}" if k in rep else "–"
        rows.append(r)
    rep = REPORTED["LightGBM + EOpp thresholding"]
    rows.append({"Model": "LightGBM + EOpp thresholding (paper only)", "ΔEO (Qi Xin 2026)": f"{rep['eo_diff']:.4f}"})
    tab = pd.DataFrame(rows).fillna("–")
    rr = read_csvs(os.path.join(RES, "basepaper", "recourse_raw*.csv"))
    rg = rr.groupby("model")
    rtab = pd.DataFrame([{"Recourse generator": f"gradient CF on {m} (this repo)",
                          "Feasible recourse rate": fmt(rg.validity.mean()[m], rg.validity.std()[m]),
                          "Mean cost": fmt(rg.cost_mean.mean()[m], rg.cost_mean.std()[m]),
                          "#features changed": fmt(rg.sparsity_mean_features_changed.mean()[m],
                                                   rg.sparsity_mean_features_changed.std()[m], 2),
                          "Immutable violations": fmt(rg.immutable_violation_rate.mean()[m],
                                                      rg.immutable_violation_rate.std()[m])}
                         for m in rg.validity.mean().index])
    rtab = pd.concat([pd.DataFrame([{"Recourse generator": "action-constrained search on LightGBM (Qi Xin 2026, reported)",
                                     "Feasible recourse rate": "0.7864", "Mean cost": "1.5298",
                                     "#features changed": "–", "Immutable violations": "–"}]), rtab])
    with open(os.path.join(RES, "basepaper", "comparison.md"), "w") as fh:
        fh.write("## Predictive performance and fairness (German Credit, 600/200/200, F1(bad) threshold)\n\n")
        fh.write(md_table(tab) + "\n\n## Recourse for rejected applicants\n\n" + md_table(rtab) + "\n")
    tab.to_csv(os.path.join(RES, "basepaper", "comparison.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    yy = np.arange(len(order))[::-1]
    for ax, (k, lab) in zip(axes, [("auc", "Test AUC ↑"), ("dp_signed", "Approval-rate diff. female − male (0 is fair)"),
                                   ("eo_diff", "Equalised-odds gap ↓")]):
        cols = [C[1] if m == OURS else C[0] for m in order]
        ax.barh(yy, mean.loc[order, k], 0.6, xerr=std.loc[order, k], color=cols,
                error_kw=dict(ecolor=INK2, lw=0.8, capsize=2), label="this repo, 10 splits (mean ± std)")
        first = True
        for yi, m in zip(yy, order):
            if k in REPORTED.get(m, {}):
                ax.scatter(REPORTED[m][k], yi, marker="D", s=46, color=INK, zorder=5,
                           label="reported in Qi Xin (2026)" if first else None)
                first = False
        if k == "auc":
            ax.set_xlim(0.6, 0.85)
        if k == "dp_signed":
            ax.axvline(0, color=INK2, lw=1)
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, order)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("German Credit under the base-paper protocol: our reproduction vs. reported numbers",
                 fontweight="bold")
    save(fig, "basepaper_comparison.png")


def significance(ds, raw, rec):
    """Paired Wilcoxon signed-rank tests over seeds: CARE-FTT vs every other model."""
    from scipy.stats import wilcoxon
    rows = []
    r = rec[rec.constrained == True]  # noqa: E712
    for m in [x for x in MODEL_ORDER if x in raw.model.unique() and x != OURS]:
        row = {"vs. model": m}
        for k, src, lab in [("auc", raw, "AUC"), ("eo_diff", raw, "ΔEO"), ("cf_flip_rate", raw, "CF flip"),
                            ("recourse_cost_gap", r, "|recourse gap|")]:
            if m not in src.model.unique():
                row[lab] = "–"
                continue
            a = src[src.model == OURS].set_index("seed")[k]
            b = src[src.model == m].set_index("seed")[k]
            common = a.index.intersection(b.index)
            if len(common) < 3:
                row[lab] = "–"
                continue
            diff = (a.loc[common] - b.loc[common]).mean()
            try:
                pval = wilcoxon(a.loc[common], b.loc[common]).pvalue
            except ValueError:
                pval = 1.0
            star = "**" if pval < 0.01 else "*" if pval < 0.05 else ""
            row[lab] = f"{diff:+.3f} (p={pval:.3f}){star}"
        rows.append(row)
    tab = pd.DataFrame(rows)
    with open(os.path.join(RES, ds, "significance.md"), "w") as f:
        f.write(f"Mean paired difference CARE-FTT minus model over seeds, Wilcoxon signed-rank p-value "
                f"(* p<0.05, ** p<0.01). n = {raw.seed.nunique()} seeds.\n\n" + md_table(tab) + "\n")
    tab.to_csv(os.path.join(RES, ds, "significance.csv"), index=False)


def ablation(ds, raw, rec):
    r = rec[rec.constrained == True]  # noqa: E712
    order = [m for m in ABLATION if m in raw.model.unique()]
    comp = {  # which training terms are on: EO, CF-consistency, attention-CF, recourse-parity
        "FT-Transformer": "", "FT-T + EO reg": "EO", "FT-T + CF-consistency only": "CF",
        "FT-T + Attn-CF only": "Att", "FT-T + Recourse-parity only": "Rec", CFFTT: "EO+CF",
        "CARE w/o EO": "CF+Rec", "CARE w/o CF": "EO+Rec", "CARE + Attn-CF": "EO+CF+Rec+Att", OURS: "EO+CF+Rec"}
    g, gr = raw.groupby("model"), r.groupby("model")
    rows = []
    for m in order:
        row = {"Model": m, "Loss terms": comp.get(m, "")}
        for k, lab in [("auc", "AUC"), ("bal_acc", "Bal.Acc"), ("eo_diff", "ΔEO"), ("dp_diff", "ΔDP"),
                       ("cf_flip_rate", "CF flip")]:
            row[lab] = fmt(g[k].mean()[m], g[k].std()[m])
        for k, lab in [("recourse_gap_signed", "Recourse gap F−M"), ("recourse_cost_gap", "|Recourse gap|"),
                       ("validity", "CF validity")]:
            row[lab] = fmt(gr[k].mean()[m], gr[k].std()[m]) if m in gr[k].mean().index and k in r.columns else "–"
        rows.append(row)
    tab = pd.DataFrame(rows)
    with open(os.path.join(RES, ds, "ablation.md"), "w") as f:
        f.write(md_table(tab) + "\n")
    tab.to_csv(os.path.join(RES, ds, "ablation.csv"), index=False)

    # figure: three panels, one bar per configuration
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.42 * len(order) + 1.6), sharey=True)
    yy = np.arange(len(order))[::-1]
    for ax, (src, k, lab) in zip(axes, [(raw, "auc", "Test AUC ↑"), (raw, "eo_diff", "ΔEO ↓"),
                                         (r, "recourse_cost_gap", "|Recourse-cost gap| between sexes ↓")]):
        gg = src.groupby("model")[k]
        mu = gg.mean().reindex(order)
        sd = gg.std().reindex(order).fillna(0)
        cols = [C[2] if m == OURS else (C[0] if "Rec" in comp.get(m, "") else NEUTRAL) for m in order]
        ax.barh(yy, mu.fillna(0), 0.65, xerr=sd, color=cols, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        for yi, v in zip(yy, mu):
            if not pd.isna(v):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7, color=INK)
        if k == "auc":
            ax.set_xlim(max(0.5, mu.min() - 0.08), min(1, mu.max() + 0.04))
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, [f"{m}  [{comp.get(m, '')}]" for m in order])
    fig.suptitle(f"{ds.capitalize()}: ablation of CARE-FTT (blue = has recourse-parity term, green = full model)",
                 fontweight="bold")
    save(fig, f"{ds}_ablation.png")

    # figure: signed recourse gap per seed (strip + mean), the key novelty plot
    show = [m for m in ["FT-Transformer", "FT-T + EO reg", CFFTT, "FT-T + Recourse-parity only",
                        "CARE + Attn-CF", OURS] if m in r.model.unique()]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, m in enumerate(show):
        v = r[r.model == m].recourse_gap_signed.dropna().values
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(v))
        col = C[2] if m == OURS else C[0]
        ax.scatter(np.full(len(v), i) + jitter, v, s=22, color=col, alpha=0.55, edgecolor="white", lw=0.5)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="o", color=INK, ms=6, capsize=4)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.set_xticks(range(len(show)), [m.replace(" + ", "\n+ ").replace(" (", "\n(") for m in show], fontsize=8)
    ax.set_ylabel("Recourse cost: female − male\n(0 = equal burden)")
    ax.set_title(f"{ds.capitalize()}: who has to change more to get approved? (dots = seeds, black = mean ± s.e.)")
    ax.grid(axis="x", visible=False)
    save(fig, f"{ds}_recourse_gap_by_seed.png")

    if "robust_validity_retrain" in r.columns and r.robust_validity_retrain.notna().any():
        rb = r.dropna(subset=["robust_validity_retrain"]).groupby("model").robust_validity_retrain
        mu, sd = rb.mean(), rb.std().fillna(0)
        ms = [m for m in MODEL_ORDER if m in mu.index]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(range(len(ms)), mu[ms], 0.6, yerr=sd[ms], color=[C[2] if m == OURS else C[0] for m in ms],
               error_kw=dict(ecolor=INK2, lw=0.8, capsize=3))
        for i, m in enumerate(ms):
            ax.text(i, mu[m] + sd[m] + 0.01, f"{mu[m]:.0%}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(ms)), ms, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Counterfactuals still approved\nafter the model is retrained")
        ax.set_title(f"{ds.capitalize()}: recourse robustness to retraining (model multiplicity)")
        ax.grid(axis="x", visible=False)
        save(fig, f"{ds}_recourse_robustness.png")


def capability_matrix():
    """Qualitative positioning against the base papers (what each work covers)."""
    works = ["Qi Xin 2026\n(J-INTECH)", "Dong et al. 2026\n(FCorrTransformer+CAR)", "Ezzeddine et al. 2026\n(Fair Recourse for All)",
             "Kusner et al. 2017\n(Counterfactual Fairness)", "CARE-FTT\n(this repo)"]
    caps = ["Deep tabular\ntransformer", "Group fairness\n(DP/EO)", "Counterfactual\n(individual) fairness",
            "Attention-level\nfairness (tested)", "Actionable recourse\n(immutable features)", "Recourse fairness\nacross groups",
            "Recourse fairness\nlearned in training", "Recourse robustness\nto retraining", "Multi-seed\nsignificance tests"]
    M = np.array([
        [0, 1, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1]])
    fig, ax = plt.subplots(figsize=(14, 3.9))
    from matplotlib.colors import ListedColormap
    ax.imshow(M, cmap=ListedColormap(["#f2f2f2", C[0]]), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "✓" if M[i, j] else "–", ha="center", va="center", fontsize=12,
                    color="white" if M[i, j] else INK2)
    ax.set_xticks(range(len(caps)), caps, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(works)), works, fontsize=8)
    ax.grid(False)
    ax.set_xlabel("What each work covers (from the papers' abstracts; ✓ = addressed)", fontweight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "positioning_vs_base_papers.png")


if __name__ == "__main__":
    capability_matrix()
    datasets = [d for d in ["german", "adult", "taiwan"] if glob.glob(os.path.join(RES, d, "metrics_seed*.csv"))]
    det = dataset_details(datasets)
    with open(os.path.join(RES, "dataset_details.md"), "w") as f:
        f.write(md_table(det))
    for ds in datasets:
        print(ds)
        raw, rec = aggregate(ds)
        fig_model_comparison(ds, raw)
        fig_roc(ds)
        fig_tradeoff(ds, raw)
        fig_group_rates(ds)
        fig_recourse(ds, rec)
        fig_training(ds)
        fig_attention(ds)
        cf_examples(ds)
        significance(ds, raw, rec)
        ablation(ds, raw, rec)
    basepaper()
