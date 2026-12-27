"""Training cost of AI systems with a published estimate.

Data: Epoch AI models database export, all_ai_models.csv
(https://epoch.ai/data/all_ai_models.csv). The copy in data/ is the
December 2026 export filtered to the columns used here; the script
re-downloads the full export if the cache is absent. Only models whose
final training run has a published cost estimate are shown, in constant
2023 US dollars -- a lower bound, as most labs do not report costs.

Output: ../fig_trends_cost.png
"""
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "data", "all_ai_models.csv")
URL = "https://epoch.ai/data/all_ai_models.csv"
COST = "Training compute cost (2023 USD)"


def load_data():
    if not os.path.exists(CSV):
        df = pd.read_csv(URL)
        df[["Model", "Publication date", "Domain", COST]].to_csv(CSV,
                                                                 index=False)
    df = pd.read_csv(CSV)
    df["date"] = pd.to_datetime(df["Publication date"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df[df[COST] > 0]


def main():
    df = load_data()
    df = df[df["date"] >= pd.Timestamp("2013-01-01")]
    print(f"{len(df)} models with a reported training cost since 2013")

    plt.rc("font", size=12)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.scatter(df["date"], df[COST], s=26, color="C0", alpha=.55, lw=.3,
               edgecolors="white")
    ax.set_yscale("log")
    ax.set_ylim(3e2, 3e9)
    ax.set_yticks([1e3, 1e6, 1e9])
    ax.set_yticklabels(["$1k", "$1M", "$1B"])
    ax.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2027-01-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color="k", alpha=.08, lw=.8)

    def label(model, offset, ha):
        r = df[df["Model"].str.startswith(model)].sort_values("date")
        r = r.iloc[-1]
        ax.annotate(model, (r["date"], r[COST]), xytext=offset,
                    textcoords="offset points", ha=ha, fontsize=10,
                    arrowprops=dict(arrowstyle="-", lw=.8, color="k",
                                    alpha=.5, shrinkB=3))

    label("GPT-4 (Mar 2023)", (-8, -5), "right")
    label("Grok 4", (7, 2), "left")
    label("GPT-4.5", (-7, -3), "right")

    fig.text(.98, .015,
             "Data: Epoch AI models database, December 2026 export",
             ha="right", fontsize=8.5, alpha=.6)
    fig.tight_layout()
    out = os.path.join(HERE, "..", "fig_trends_cost.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
