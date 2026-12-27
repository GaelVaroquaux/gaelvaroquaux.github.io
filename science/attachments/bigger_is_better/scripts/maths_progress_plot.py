"""FrontierMath records over time — the maths-progress evidence figure.

Data: Epoch AI's FrontierMath (research-level problems), corrected sets
(Jun 2026 revision fixed errors in 42% of problems); best score among
models released by each date, as compiled by boenexus.com (Nov 2026)
from Epoch's published runs.

  Tiers 1-3 (295 problems): Dec 2024 14.7% -> Nov 2026 95.1%
  Tier 4, hardest (43):     Apr 2025  4.9% -> Sep 2026 100%

At launch (Nov 2024) the best models solved under 2%.

Output: figs/maths_progress.pdf
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# (release cutoff, Tiers 1-3 %, Tier 4 %)
DATA = [
    ("2024-12-01", 14.7, None),
    ("2025-04-01", 36.1, 4.9),
    ("2025-08-01", 55.4, 22.0),
    ("2025-12-01", 74.0, 46.0),
    ("2026-04-01", 87.7, 78.0),
    ("2026-09-01", 93.7, 100.0),
    ("2026-11-01", 95.1, 100.0),
]
df = pd.DataFrame(DATA, columns=["date", "tiers123", "tier4"])
df["date"] = pd.to_datetime(df["date"])

plt.rc("font", size=12)
fig, ax = plt.subplots(figsize=(4.1, 3.3))
ax.plot(df["date"], df["tiers123"], "-o", color="C0", lw=2.2, ms=6,
        label="Tiers 1\u20133")
t4 = df.dropna(subset=["tier4"])
ax.plot(t4["date"], t4["tier4"], "-o", color="C3", lw=2.2, ms=6,
        label="Tier 4 (hardest)")

# launch reference: best models under 2% (Nov 2024)
ax.scatter([pd.Timestamp("2024-11-15")], [2], marker="*", s=140,
           color="C7", zorder=4)
ax.annotate("< 2% at launch\n(Nov 2024)", (pd.Timestamp("2024-11-15"), 2),
            xytext=(8, 10), textcoords="offset points", fontsize=10,
            color="C7")
ax.annotate("95%", (df["date"].iloc[-1], df["tiers123"].iloc[-1]),
            xytext=(6, -3), textcoords="offset points", fontsize=11)
ax.annotate("100%", (t4["date"].iloc[-2], 100), xytext=(-6, 8),
            textcoords="offset points", ha="right", fontsize=11)

ax.set_ylabel("Best FrontierMath score (%)")
ax.set_ylim(0, 112)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="y", color="k", alpha=.08, lw=.8)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.legend(frameon=False, loc="upper left", fontsize=10)
fig.text(.98, .015, "Data: Epoch AI, FrontierMath (corrected sets)",
         ha="right", fontsize=8.5, alpha=.6)
fig.tight_layout()
import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "fig_maths_progress.png")
fig.savefig(out, dpi=200)
print("wrote", out)
