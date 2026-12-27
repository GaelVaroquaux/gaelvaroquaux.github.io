"""Cheap models catch up: the constrained front vs all models, then and now.

Left, 2023-2025: MATH level-5 accuracy (Open-LLM-Leaderboard v2 dump,
data/open_llm_pareto.csv). Blue: open models <= 9B. Gray: all open
models. Right, Aug 2025 - Dec 2026: AA intelligence index
(data/pareto_2026.csv, via openrouter.ai benchmarks). Blue: models
priced <= $0.1/1M. Gray: all models.

Output: ../fig_small_front.png
"""
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..")
lb = pd.read_csv(os.path.join(DATA, "open_llm_pareto.csv"),
                 parse_dates=["created"])
lb["math"] = lb["leaderboard_math_hard"]
aa = pd.read_csv(os.path.join(DATA, "pareto_2026.csv"), parse_dates=["date"])

BLUE, GRAY = "C0", "C7"


def running_front(sub, col):
    x = "date" if "date" in sub.columns else "created"
    front, best = [], -1
    for _, r in sub.sort_values(x).iterrows():
        if r[col] > best:
            front.append(r)
            best = r[col]
    return pd.DataFrame(front)


def front_line(ax, front, col, color):
    x = "date" if "date" in front else "created"
    ax.step(front[x], front[col], where="post", color=color, lw=2.0,
            zorder=2.5)


plt.rc("font", size=12.5)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.5, 3.3))

# ------------------------------------------------ (a) MATH lvl-5
x, col = "created", "math"
all_a = lb.sort_values(x)
small_a = lb[lb["params_B"] <= 9].sort_values(x)
fa_all = running_front(all_a, col)
fa_small = running_front(small_a, col)

axa.step(fa_all[x], fa_all[col], where="post", color=GRAY, lw=2.0,
         zorder=1.5)
axa.scatter(all_a[x], all_a[col], s=26, color=GRAY, alpha=.45, lw=0,
            zorder=2, label="all open models")
axa.step(fa_small[x], fa_small[col], where="post", color=BLUE, lw=2.2,
         zorder=2.5)
axa.scatter(small_a[x], small_a[col], s=26, color=BLUE, alpha=.85, lw=0,
            zorder=3)

axa.annotate("25$\\times$\n in 14 months",
             (pd.Timestamp("2023-07-20"), 41), fontsize=11.5, color=BLUE,
             va="top")
axa.set_title("The MATH benchmark, level-5", fontsize=12.5)
axa.set_ylabel("MATH level-5 accuracy (%)")
axa.set_ylim(0, 72)
axa.spines[["top", "right"]].set_visible(False)
axa.grid(True, axis="y", color="k", alpha=.08, lw=.8)
axa.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
axa.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
axa.annotate("all open\nmodels", (pd.Timestamp("2024-11-20"), 56),
             fontsize=11.5, color=GRAY)
axa.annotate("$\\leq$ 9B", (pd.Timestamp("2024-09-16"), 50),
             xytext=(pd.Timestamp("2023-08-01"), 44),
             arrowprops=dict(arrowstyle="-", lw=1, color=BLUE, alpha=.7),
             fontsize=11.5, color=BLUE)


# ------------------------------------- (b) AA intelligence index
x, col = "date", "score"
all_b = aa.sort_values(x)
cheap_b = aa[aa["price"] <= .1].sort_values(x)
fb_all = running_front(all_b, col)
fb_cheap = running_front(cheap_b, col)

axb.step(fb_all[x], fb_all[col], where="post", color=GRAY, lw=2.0,
         zorder=1.5)
axb.scatter(all_b[x], all_b[col], s=26, color=GRAY, alpha=.45, lw=0,
            zorder=2, label="all models")
axb.step(fb_cheap[x], fb_cheap[col], where="post", color=BLUE, lw=2.2,
         zorder=2.5)
axb.scatter(cheap_b[x], cheap_b[col], s=26, color=BLUE, alpha=.85, lw=0,
            zorder=3)

for uid, label, off, ha in [
        ("openai/gpt-oss-120b", "4", (0, 7), "center"),
        ("minimax/minimax-m3-20260531", "19", (0, 7), "center"),
        ("anthropic/claude-haiku-5.5-20261007", "37", (-6, 2), "right"),
        ("minimax/minimax-m4-20261203", "47", (6, -2), "left")]:
    r = cheap_b[cheap_b["uid"] == uid]
    if len(r):
        axb.annotate(label, (r["date"].iloc[0], r["score"].iloc[0]),
                     xytext=off, textcoords="offset points",
                     ha=ha, fontsize=10)
axb.annotate("all models", (pd.Timestamp("2026-09-05"), 68),
             fontsize=11.5, color=GRAY)
axb.annotate("12$\\times$\nin 16 months",
             (pd.Timestamp("2025-09-01"), 18), fontsize=11.5, color=BLUE,
             va="center")
axb.annotate("$\\leq$ \\$0.1/1M", (pd.Timestamp("2025-10-01"), 27),
             fontsize=11.5, color=BLUE)
axb.set_title("The intelligence index", fontsize=12.5)
axb.set_ylabel("Intelligence index (0-100)")
axb.set_ylim(0, 74)
axb.set_xlim(pd.Timestamp("2025-07-15"), pd.Timestamp("2026-12-18"))
axb.spines[["top", "right"]].set_visible(False)
axb.grid(True, axis="y", color="k", alpha=.08, lw=.8)
axb.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
axb.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
fig.text(.98, .015, "Data: Open-LLM-Leaderboard v2 \u00b7 Epoch AI via "
         "openrouter.ai", ha="right", fontsize=9, alpha=.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_small_front.png"), dpi=200)
print("wrote fig_small_front.png")
