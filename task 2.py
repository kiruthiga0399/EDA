"""
================================================
  TASK 2: Exploratory Data Analysis (EDA)
  CodeAlpha Data Analytics Internship
  Author: [Your Name]
================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from pathlib import Path

# ── Output folder ──────────────────────────────
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# ── Plot style ─────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#e6edf3",
    "xtick.color":       "#e6edf3",
    "ytick.color":       "#e6edf3",
    "text.color":        "#e6edf3",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "axes.titlesize":    13,
    "axes.labelsize":    10,
})

ACCENT   = "#58a6ff"
GREEN    = "#3fb950"
ORANGE   = "#d29922"
RED      = "#f85149"
PURPLE   = "#bc8cff"
PALETTE  = [ACCENT, PURPLE, GREEN, ORANGE, RED, "#ec6547", "#79c0ff", "#56d364"]


# ══════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════
def load_data(path=None):
    if path:
        ext = Path(path).suffix.lower()
        loaders = {".csv": pd.read_csv, ".xlsx": pd.read_excel,
                   ".json": pd.read_json, ".parquet": pd.read_parquet}
        df = loaders.get(ext, pd.read_csv)(path)
        print(f"\n✔  Loaded: {path}  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    else:
        url = ("https://raw.githubusercontent.com/"
               "datasciencedojo/datasets/master/titanic.csv")
        df = pd.read_csv(url)
        print(f"\n✔  Loaded Titanic dataset  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ══════════════════════════════════════════════
# 2. STEP 1 — MEANINGFUL QUESTIONS
# ══════════════════════════════════════════════
def ask_questions():
    print("\n" + "═"*60)
    print("QUESTIONS")
    print("═"*60)
    qs = [
        "Q1   What is the size and shape of the dataset?",
        "Q2   Which columns contain missing values?",
        "Q3   Are the data types correct for each column?",
        "Q4   Are there duplicate rows?",
        "Q5   What are the statistical distributions of numeric cols?",
        "Q6   Are there significant outliers?",
        "Q7   Is there class imbalance in the target variable?",
        "Q8   How do features correlate with each other?",
        "Q9   How are categorical variables distributed?",
        "Q10  What patterns or insights can guide further analysis?",
    ]
    for q in qs:
        print(f"  {q}")


# ══════════════════════════════════════════════
# 3. STEP 2 — DATA STRUCTURE
# ══════════════════════════════════════════════
def explore_structure(df):
    print("\n" + "═"*60)
    print("DATA STRUCTURE")
    print("═"*60)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    dupes    = df.duplicated().sum()

    print(f"\n  Rows        : {df.shape[0]:,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Numeric     : {len(num_cols)}  → {num_cols}")
    print(f"  Categorical : {len(cat_cols)}  → {cat_cols}")
    print(f"  Duplicates  : {dupes}")
    print(f"  Memory      : {df.memory_usage(deep=True).sum()/1024:.1f} KB\n")

    info = pd.DataFrame({
        "Column"  : df.columns,
        "Dtype"   : df.dtypes.values,
        "NonNull" : df.notnull().sum().values,
        "Missing" : df.isnull().sum().values,
        "Miss%"   : (df.isnull().mean()*100).round(1).values,
        "Unique"  : df.nunique().values,
    })
    print(info.to_string(index=False))
    return {"num": num_cols, "cat": cat_cols}


# ══════════════════════════════════════════════
# 4. STEP 3 — TRENDS, PATTERNS, ANOMALIES
# ══════════════════════════════════════════════
def identify_trends(df, cols):
    print("\n" + "═"*60)
    print("TRENDS, PATTERNS & ANOMALIES")
    print("═"*60)

    num = cols["num"]
    if not num:
        print("  No numeric columns found.")
        return

    desc = df[num].describe().T
    desc["skew"] = df[num].skew()
    desc["kurt"] = df[num].kurt()
    print("\n  Descriptive Statistics:")
    print(desc[["mean","std","min","50%","max","skew","kurt"]].to_string())

    print("\n  Outliers (IQR method):")
    for c in num:
        s = df[c].dropna()
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        out = ((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum()
        icon = "⚠" if out else "✔"
        print(f"    {icon}  {c:<22}: {out} outlier(s)")


# ══════════════════════════════════════════════
# 5. STEP 4 — HYPOTHESIS TESTING
# ══════════════════════════════════════════════
def test_hypotheses(df, cols):
    print("\n" + "═"*60)
    print("HYPOTHESIS & ASSUMPTION TESTING")
    print("═"*60)

    num = cols["num"]

    print("\n  Normality (Shapiro-Wilk)  p>0.05 = normal:")
    for c in num[:6]:
        s = df[c].dropna()
        if len(s) < 3: continue
        sample = s.sample(min(300, len(s)), random_state=42)
        stat, p = stats.shapiro(sample)
        verdict = "Normal ✔" if p > .05 else "Non-Normal ✗"
        print(f"    {c:<22}: W={stat:.4f}  p={p:.4f}  →  {verdict}")

    if len(num) >= 2:
        print(f"\n  Pearson Correlation with '{num[0]}':")
        corr = df[num].corr()[num[0]].drop(num[0]).sort_values(key=abs, ascending=False)
        print(corr.to_string())


# ══════════════════════════════════════════════
# 6. STEP 5 — DATA ISSUES
# ══════════════════════════════════════════════
def detect_issues(df):
    print("\n" + "═"*60)
    print("DATA ISSUES & RECOMMENDED ACTIONS")
    print("═"*60)

    issues = []
    for c in df.columns:
        pct = df[c].isnull().mean()*100
        if pct > 0:
            action = ("Drop column"        if pct > 60 else
                      "Impute median/mode" if pct > 10 else
                      "Flag / impute")
            issues.append({"Column": c, "Issue": "Missing values",
                            "Severity": f"{pct:.1f}%", "Action": action})

    for c in df.select_dtypes("object").columns:
        if df[c].nunique() > 50:
            issues.append({"Column": c, "Issue": "High cardinality",
                            "Severity": f"{df[c].nunique()} unique", "Action": "Encode/drop"})

    for c in df.columns:
        if df[c].nunique() <= 1:
            issues.append({"Column": c, "Issue": "Zero variance",
                            "Severity": "—", "Action": "Drop column"})

    df_issues = pd.DataFrame(issues)
    if df_issues.empty:
        print("\n  ✔  No significant data issues detected!")
    else:
        print(f"\n  {len(df_issues)} issue(s) found:\n")
        print(df_issues.to_string(index=False))
    return df_issues


# ══════════════════════════════════════════════
# 7. VISUALIZATIONS
# ══════════════════════════════════════════════
def save_fig(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [saved] {path}")
    plt.close(fig)


# ── 7a. Missing Values ────────────────────────
def plot_missing(df):
    missing = df.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        print("  ✔  No missing values — skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, max(3, len(missing)*.6)))
    fig.suptitle("Missing Values per Column", fontsize=15, color=ACCENT, y=1.01)

    bars = ax.barh(missing.index, missing*100,
                   color=[RED if v > .5 else ORANGE if v > .1 else ACCENT
                          for v in missing.values],
                   edgecolor="none", height=.6)
    for b, v in zip(bars, missing.values*100):
        ax.text(v+.5, b.get_y()+b.get_height()/2,
                f"{v:.1f}%", va="center", fontsize=9, color="#e6edf3")
    ax.set_xlabel("Missing %")
    ax.axvline(50, color=RED, ls="--", lw=1.2, label="50% threshold")
    ax.axvline(10, color=ORANGE, ls="--", lw=1.2, label="10% threshold")
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig(fig, "01_missing_values.png")


# ── 7b. Distributions ─────────────────────────
def plot_distributions(df, num_cols):
    cols = [c for c in num_cols if df[c].dropna().nunique() > 1][:9]
    if not cols: return
    n = len(cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6*ncols, 4*nrows))
    fig.suptitle("Numeric Feature Distributions",
                 fontsize=15, color=ACCENT, y=1.01)
    axes = np.array(axes).flatten()

    for i, col in enumerate(cols):
        ax  = axes[i]
        data = df[col].dropna()
        color = PALETTE[i % len(PALETTE)]
        ax.hist(data, bins=30, color=color, alpha=.75, edgecolor="none")
        ax.axvline(data.mean(),   color=ORANGE, lw=2,
                   label=f"Mean={data.mean():.2f}")
        ax.axvline(data.median(), color=GREEN,  lw=2, ls="--",
                   label=f"Med={data.median():.2f}")
        ax.set_title(col)
        ax.legend(fontsize=7)

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "02_distributions.png")


# ── 7c. Correlation Heatmap ───────────────────
def plot_correlation(df, num_cols):
    cols = [c for c in num_cols if df[c].dropna().nunique() > 1]
    if len(cols) < 2: return
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(max(6, len(cols)),
                                    max(5, len(cols)-.5)))
    fig.suptitle("Correlation Matrix", fontsize=15, color=ACCENT, y=1.01)

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=.5,
                linecolor="#21262d", ax=ax,
                cbar_kws={"shrink": .8})
    plt.tight_layout()
    save_fig(fig, "03_correlation_heatmap.png")


# ── 7d. Box Plots ─────────────────────────────
def plot_boxplots(df, num_cols):
    cols = [c for c in num_cols if df[c].dropna().nunique() > 1][:9]
    if not cols: return
    n = len(cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6*ncols, 4*nrows))
    fig.suptitle("Box Plots — Outlier Detection",
                 fontsize=15, color=ACCENT, y=1.01)
    axes = np.array(axes).flatten()

    for i, col in enumerate(cols):
        ax   = axes[i]
        data = df[col].dropna()
        color = PALETTE[i % len(PALETTE)]
        bp = ax.boxplot(data, patch_artist=True,
                        boxprops=dict(facecolor=color+"44",
                                      color=color),
                        medianprops=dict(color=ORANGE, linewidth=2.5),
                        whiskerprops=dict(color="#e6edf3"),
                        capprops=dict(color="#e6edf3"),
                        flierprops=dict(marker="o", color=RED,
                                        alpha=.5, markersize=4))
        ax.set_title(col)

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "04_boxplots.png")


# ── 7e. Categorical ───────────────────────────
def plot_categorical(df, cat_cols):
    cols = [c for c in cat_cols
            if 1 < df[c].nunique() <= 20][:6]
    if not cols: return
    n = len(cols)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(8*ncols, 4*nrows))
    fig.suptitle("Categorical Feature Distributions",
                 fontsize=15, color=ACCENT, y=1.01)
    axes = np.array(axes).flatten()

    for i, col in enumerate(cols):
        ax     = axes[i]
        counts = df[col].value_counts()
        colors = [PALETTE[j % len(PALETTE)] for j in range(len(counts))]
        ax.barh(counts.index.astype(str), counts.values,
                color=colors, edgecolor="none")
        ax.set_title(col)
        ax.invert_yaxis()

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "05_categorical.png")


# ── 7f. Pairplot ──────────────────────────────
def plot_pairplot(df, num_cols):
    cols = [c for c in num_cols
            if df[c].dropna().nunique() > 1][:5]
    if len(cols) < 2: return

    sample = df[cols].dropna().sample(min(300, len(df)), random_state=42)
    fig, axes = plt.subplots(len(cols), len(cols),
                             figsize=(3*len(cols), 3*len(cols)))
    fig.suptitle("Pair Plot", fontsize=15, color=ACCENT, y=1.01)

    for r, rc in enumerate(cols):
        for c_, cc in enumerate(cols):
            ax = axes[r][c_]
            if rc == cc:
                ax.hist(sample[rc].dropna(), bins=20,
                        color=PALETTE[r % len(PALETTE)], edgecolor="none")
            else:
                ax.scatter(sample[cc], sample[rc],
                           color=PALETTE[r % len(PALETTE)],
                           alpha=.4, s=10)
            if r == len(cols)-1: ax.set_xlabel(cc, fontsize=8)
            if c_ == 0:          ax.set_ylabel(rc, fontsize=8)
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    save_fig(fig, "06_pairplot.png")


# ── Run all plots ─────────────────────────────
def generate_plots(df, cols):
    print("\n" + "═"*60)
    print("  VISUALIZATIONS")
    print("═"*60 + "\n")
    plot_missing(df)
    plot_distributions(df, cols["num"])
    plot_correlation(df, cols["num"])
    plot_boxplots(df, cols["num"])
    plot_categorical(df, cols["cat"])
    plot_pairplot(df, cols["num"])


# ══════════════════════════════════════════════
# 8. MARKDOWN REPORT
# ══════════════════════════════════════════════
def generate_report(df, cols):
    num = cols["num"]
    desc = df[num].describe().round(3) if num else pd.DataFrame()
    missing_df = df.isnull().mean().mul(100).round(2).rename("Missing%")
    missing_df = missing_df[missing_df > 0].to_frame()

    md = f"""# 📊 Exploratory Data Analysis Report
*CodeAlpha Data Analytics Internship — Task 2*

---

## Dataset Overview
| Property | Value |
|---|---|
| Rows | {df.shape[0]:,} |
| Columns | {df.shape[1]} |
| Numeric Columns | {len(num)} |
| Categorical Columns | {len(cols['cat'])} |
| Duplicate Rows | {df.duplicated().sum()} |
| Total Missing Cells | {df.isnull().sum().sum():,} ({df.isnull().mean().mean()*100:.1f}%) |

---

## Missing Values
{missing_df.to_markdown() if not missing_df.empty else "_No missing values found_ ✔"}

---

## Descriptive Statistics
{desc.to_markdown() if not desc.empty else "_No numeric columns_"}

---

## Plots Generated
| File | Description |
|---|---|
| `01_missing_values.png` | Missing % per column |
| `02_distributions.png` | Histograms with mean/median |
| `03_correlation_heatmap.png` | Pearson correlation matrix |
| `04_boxplots.png` | Outlier detection box plots |
| `05_categorical.png` | Categorical value counts |
| `06_pairplot.png` | Feature pair scatter plots |

---
*All outputs saved in `outputs/` folder.*
"""
    path = OUTPUT / "eda_report.md"
    path.write_text(md, encoding="utf-8")
    print(f"  [saved] {path}")


# ══════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EDA — CodeAlpha Task 2")
    parser.add_argument("--data", default=None,
                        help="Path to CSV/Excel/JSON file (optional)")
    args = parser.parse_args()

    print("""
 ╔══════════════════════════════════════════╗
 ║   EDA — CodeAlpha Internship  Task 2    ║
 ╚══════════════════════════════════════════╝
""")
    df   = load_data(args.data)
    ask_questions()
    cols = explore_structure(df)
    identify_trends(df, cols)
    test_hypotheses(df, cols)
    detect_issues(df)
    generate_plots(df, cols)
    generate_report(df, cols)

    print(f"""
 ╔══════════════════════════════════════════╗
 ║   ✅  EDA COMPLETE!                     ║
 ║   Check the outputs/ folder             ║
 ╚══════════════════════════════════════════╝
""")