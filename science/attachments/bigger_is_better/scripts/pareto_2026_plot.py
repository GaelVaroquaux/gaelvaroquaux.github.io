"""Quality vs price pareto fronts across 2026 (OpenRouter / Artificial Analysis).

Data (cached next to this script):
  - openrouter_benchmarks.json : Artificial Analysis intelligence index
    (0-100) per model + usage-weighted input prices (openrouter.ai
    benchmarks endpoint)
  - openrouter_models.json     : model release timestamps (openrouter.ai
    models API)

Draws figs/pareto_front_2026.pdf:
  x = input price ($/1M tokens, log), y = intelligence index
  dots colored by release period, one pareto front (cheapest model for a
  given quality) per 2026 period -> the front sweeps up-left during 2026.
"""
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.colors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CSV = os.path.join(DATA, "pareto_2026.csv")

LABELS = {
    "deepseek/deepseek-v4.1-flash-20261017": ("DeepSeek V4.1 Flash", (8, 5)),
    "z-ai/glm-5.3-flash-20260826": ("GLM 5.3 Flash", (6, -12)),
    "minimax/minimax-m4-20261203": ("Minimax M4", (7, -3)),
    "anthropic/claude-haiku-5.5-20261007": ("Claude Haiku 5.5", (9, 6)),
    "anthropic/claude-fable-5.2-20261109": ("Claude Fable 5.2", (6, 4)),
    "google/gemma-4-26b-a4b-it-20260403": ("Gemma-4-26B", (8, 1)),
}


def load_data():
    bench = json.load(open(f"{DATA}/openrouter_benchmarks.json"))["data"]
    scores = {e["uid"]: e["score"]
              for e in bench["aaData"]["indexes"]["intelligence_index"]}
    prices = bench["weightedInputPrices"]
    models = json.load(open(f"{DATA}/openrouter_models.json"))["data"]
    meta = {}
    for m in models:
        meta[m["id"]] = m.get("created")
    rows = []
    for uid, sc in scores.items():
        base = uid.rsplit("-", 1)[0] if uid[-8:].isdigit() else uid
        price = prices.get(uid, prices.get(base))
        created = meta.get(uid, meta.get(base))
        if not price or not created:
            continue
        rows.append(dict(uid=uid, score=sc, price=price,
                         date=datetime.fromtimestamp(created)))
    df = pd.DataFrame(rows)
    df["period"] = df["date"].apply(
        lambda d: "2025" if d.year == 2025 else
        ("2026 H1" if d.month <= 6 else "2026 H2"))
    df.to_csv(CSV, index=False)
    return df


def pareto_front(sub):
    """Cheapest model for a given quality, as a step curve."""
    sub = sub.sort_values("price")
    front, best = [], -1
    for _, r in sub.iterrows():
        if r["score"] > best:
            front.append(r)
            best = r["score"]
    return pd.DataFrame(front)


def main():
    df = load_data()
    print(f"{len(df)} models with score + price + date")
    print(df["period"].value_counts().to_string())

    cmap = matplotlib.colormaps["gnuplot_r"]
    norm = matplotlib.colors.Normalize(mdates.date2num(df["date"].min()),
                                       mdates.date2num(df["date"].max()))

    plt.rc("font", size=12)
    fig, ax = plt.subplots(figsize=(3.9, 3.7))
    ax.scatter(df["price"], df["score"], s=40, lw=.5,
               c=norm(mdates.date2num(df["date"])), cmap=cmap,
               edgecolors="white", alpha=.9, zorder=3)
    for p in ["2026 H1", "2026 H2"]:
        fr = pareto_front(df[df["period"] == p])
        ax.step(fr["price"], fr["score"], where="post", color="k",
                lw=1.5, alpha=.75, zorder=2)

    ax.set_xscale("log")
    ax.set_xlim(.006, 4)
    ax.set_ylim(0, 72)
    ax.set_xlabel("Input price ($/1M tokens)")
    ax.set_ylabel("Intelligence index (AA)")
    ax.set_xticks([.01, .03, .1, .3, 1])
    ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="both", color="k", alpha=.08, lw=.8)

    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                        ax=ax, pad=.015, aspect=26)
    cbar.set_label("Released", fontsize=10)
    ticks = [pd.Timestamp(t) for t in
             ("2025-10-01", "2026-01-01", "2026-04-01",
              "2026-07-01", "2026-10-01")]
    cbar.set_ticks([mdates.date2num(t) for t in ticks])
    cbar.set_ticklabels([t.strftime("%b %y") for t in ticks])
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_visible(False)

    for uid, (label, off) in LABELS.items():
        r = df[df["uid"] == uid]
        if not len(r):
            print("label missing:", uid)
            continue
        ax.annotate(label, (float(r["price"].iloc[0]), float(r["score"].iloc[0])),
                    xytext=off, textcoords="offset points", fontsize=10)

    # headline: the cheap-segment front within 2026
    early = df[(df["period"] == "2026 H1") & (df["price"] <= .1)]
    late = df[(df["period"] == "2026 H2") & (df["price"] <= .1)]
    first, last = (early.loc[early["score"].idxmax()],
                   late.loc[late["score"].idxmax()])
    x = float(last["price"])
    ax.plot([x, x], [float(first["score"]), float(last["score"])], ls=":",
            lw=1.4, color="k", alpha=.5, zorder=1)
    ax.annotate("6 months later:\n2.5$\\times$ the quality\nat the same price",
                (x, (float(first["score"]) + float(last["score"])) / 2),
                xytext=(.008, 71), ha="left", va="top",
                fontsize=11, color="k",
                arrowprops=dict(arrowstyle="-", lw=1, color="k", alpha=.4,
                                shrinkA=0, shrinkB=2))

    # headline: best quality under $0.1, early vs late 2026
    for per in ["2026 H1", "2026 H2"]:
        sub = df[(df["period"] == per) & (df["price"] <= .1)]
        if not len(sub):
            continue
        top = sub.loc[sub["score"].idxmax()]
        print(f"best under $0.1 [{per}]: {top['uid']} "
              f"score {top['score']:.0f} @ ${top['price']:.3f}")
    fig.tight_layout()
    out = os.path.join(HERE, "..", "fig_pareto_2026.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
