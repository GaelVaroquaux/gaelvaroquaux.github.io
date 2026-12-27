"""LinkedIn cards for the bigger-is-better blog post: chart + big message.

Three 1080x1350 cards in the style of
content/science/attachments/cross_validation/sample_gain_linkedin.png:
bold title, small boxed chart, dark banner with the take-away (key
numbers in amber), axis explainer, footer.

Data: same caches as the blog-post scripts in this folder (data/).
  - fig_linkedin_maths.png : data hardcoded from maths_progress_plot.py
  - fig_linkedin_cost.png  : data/all_ai_models.csv (Epoch AI export)
  - fig_linkedin_market.png: data/pareto_2026.csv +
        data/openrouter_open_closed.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.colors
import matplotlib.dates as mdates
import matplotlib.patches
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..")

DARK = "#101d2e"
AMBER = "#f6b100"
TEAL = "#0f766e"
GRAY = "#555f6e"
FRAME = "#c9cfd8"
W, H, DPI = 10.8, 13.5, 100


# ------------------------------------------------------------- helpers
def text_width(fig, txt, **kwargs):
    r = fig.canvas.get_renderer()
    t = fig.text(0, 0, txt, **kwargs)
    w = t.get_window_extent(r).width / fig.bbox.width
    t.remove()
    return w


def banner(fig, y0, h, line1_parts, line2):
    """Dark rounded banner; line1_parts = [(text, color), ...] centered."""
    fig.patches.append(matplotlib.patches.FancyBboxPatch(
        (0.06, y0), 0.88, h, transform=fig.transFigure,
        boxstyle="round,pad=0.011,rounding_size=0.02",
        fc=DARK, ec="none", zorder=5))
    size1, size2 = 29, 20
    widths = [text_width(fig, t, fontsize=size1, fontweight="bold")
              for t, _ in line1_parts]
    x = 0.5 - sum(widths) / 2
    for (t, color), w in zip(line1_parts, widths):
        fig.text(x, y0 + h * .66, t, fontsize=size1, fontweight="bold",
                 color=color, ha="left", va="center", zorder=6)
        x += w
    fig.text(.5, y0 + h * .27, line2, fontsize=size2, color="white",
             ha="center", va="center", alpha=.95, zorder=6)


def card(title_lines, subtitle, caption, footer):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor("white")
    y = .955
    for line in title_lines:
        fig.text(.5, y, line, fontsize=33, fontweight="bold", color=DARK,
                 ha="center", va="center")
        y -= .052
    fig.text(.5, y - .012, subtitle, fontsize=18.5, color=GRAY,
             ha="center", va="center")
    fig.text(.5, caption[1], caption[0], fontsize=22, fontweight="bold",
             color=TEAL, ha="center", va="center")
    fig.text(.5, .026, footer, fontsize=13, color=GRAY, ha="center",
             va="center")
    return fig


def style(ax, yticklabels=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(FRAME)
    ax.tick_params(colors=GRAY, labelsize=15, length=3)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color("#333d4d")
    ax.grid(True, color=GRAY, alpha=.22, lw=.8, ls=(0, (4, 4)))
    ax.set_axisbelow(True)
    if yticklabels is not None:
        ax.set_yticklabels(yticklabels)


# ------------------------------------------------------------ card 1
def card_maths():
    lb = pd.read_csv(os.path.join(DATA, "open_llm_pareto.csv"),
                     parse_dates=["created"])
    lb["math"] = lb["leaderboard_math_hard"]
    aa = pd.read_csv(os.path.join(DATA, "pareto_2026.csv"),
                     parse_dates=["date"])
    BLUE, GRAY = "C0", "#8a93a1"

    def running_front(sub, col):
        x = "date" if "date" in sub.columns else "created"
        front, best = [], -1
        for _, r in sub.sort_values(x).iterrows():
            if r[col] > best:
                front.append(r)
                best = r[col]
        return pd.DataFrame(front)

    fig = card(
        ["Scale powers frontier math,", "but small models catch up"],
        "Best score for constrained models, against all models",
        ("Then: open models ≤ 9B          Now: models ≤ $0.1/1M", .802),
        "Data: Open-LLM-Leaderboard v2 · OpenRouter — gael-varoquaux.info")

    ax = fig.add_axes([.08, .38, .38, .36])
    fa_all = running_front(lb, "math")
    small = lb[lb["params_B"] <= 9]
    fa_small = running_front(small, "math")
    ax.scatter(lb["created"], lb["math"], s=40, color=GRAY, alpha=.45,
               lw=0)
    ax.step(fa_all["created"], fa_all["math"], where="post", color=GRAY,
            lw=2.8)
    ax.step(fa_small["created"], fa_small["math"], where="post",
            color=BLUE, lw=3.8)
    ax.set_ylim(0, 72)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    style(ax)
    ax.annotate("all open models", (pd.Timestamp("2024-11-20"), 57),
                fontsize=14, color=GRAY)
    ax.annotate("≤ 9B", (pd.Timestamp("2024-09-16"), 50),
                xytext=(pd.Timestamp("2023-08-15"), 42), fontsize=14,
                fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="-", lw=1.2, color=BLUE,
                                alpha=.7))

    ax2 = fig.add_axes([.60, .38, .34, .36])
    fb_all = running_front(aa, "score")
    cheap = aa[aa["price"] <= .1]
    fb_cheap = running_front(cheap, "score")
    ax2.scatter(aa["date"], aa["score"], s=40, color=GRAY, alpha=.45, lw=0)
    ax2.step(fb_all["date"], fb_all["score"], where="post", color=GRAY,
             lw=2.8)
    ax2.step(fb_cheap["date"], fb_cheap["score"], where="post", color=BLUE,
             lw=3.8)
    ax2.set_ylim(0, 74)
    ax2.set_xlim(pd.Timestamp("2025-07-15"), pd.Timestamp("2026-12-18"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    style(ax2)
    ax2.annotate("all models", (pd.Timestamp("2026-09-05"), 66),
                 fontsize=14, color=GRAY)
    ax2.annotate("≤ $0.1/1M", (pd.Timestamp("2025-10-01"), 27),
                 fontsize=14, fontweight="bold", color=BLUE)

    fig.text(.5, .325, "MATH level-5 accuracy (%)                "
             "intelligence index (0-100)", fontsize=15, color="#333d4d",
             ha="center")
    fig.text(.5, .117, "left: MATH level-5 accuracy · right: "
             "intelligence index (0-100)", fontsize=14,
             fontweight="bold", color=DARK, ha="center")
    fig.text(.5, .082, "blue: the constrained front · gray: all models",
             fontsize=14.5, color=GRAY, ha="center")
    banner(fig, .155, .125,
           [("2% → 50% ", AMBER), ("on MATH in 14 months", "white")],
           "and 4 → 47 on the index under $0.1 per million tokens")
    fig.savefig(os.path.join(OUT, "fig_linkedin_maths.png"), dpi=DPI,
                facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ card 2
def card_cost():
    df = pd.read_csv(os.path.join(DATA, "all_ai_models.csv"))
    df["date"] = pd.to_datetime(df["Publication date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[df["Training compute cost (2023 USD)"] > 0]
    df = df[df["date"] >= pd.Timestamp("2013-01-01")]
    cost = "Training compute cost (2023 USD)"

    fig = card(
        ["The bill is still ballooning"],
        "Published training cost of AI systems, in constant 2023 dollars",
        ("Cost per training run", .802),
        "Data: Epoch AI models database (Dec 2026) · gael-varoquaux.info")

    ax = fig.add_axes([.09, .38, .82, .36])
    ax.scatter(df["date"], df[cost], s=70, color="C0", alpha=.55, lw=.4,
               edgecolors="white")
    ax.set_yscale("log")
    ax.set_ylim(3e2, 3e9)
    ax.set_yticks([1e3, 1e6, 1e9])
    ax.set_yticklabels(["$1k", "$1M", "$1B"])
    ax.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2027-03-31"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style(ax)

    def label(model, offset, ha):
        r = df[df["Model"].str.startswith(model)].sort_values("date")
        r = r.iloc[-1]
        ax.annotate(model, (r["date"], r[cost]), xytext=offset,
                    textcoords="offset points", ha=ha, fontsize=15,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", lw=1, color="k",
                                    alpha=.5, shrinkB=4))

    label("GPT-4 (Mar 2023)", (-10, -6), "right")
    label("Grok 4", (10, 4), "left")
    label("GPT-4.5", (-10, -6), "right")
    fig.text(.5, .325, "release year", fontsize=17, color="#333d4d",
             ha="center")
    fig.text(.5, .117, "x: release year · y: training cost, log scale",
             fontsize=15, fontweight="bold", color=DARK, ha="center")
    fig.text(.5, .082, "GPT-4's $40M run (2023) is now a mid-tier budget",
             fontsize=14.5, color=GRAY, ha="center")
    banner(fig, .155, .125,
           [("compute ", "white"), ("×4-5 per year", AMBER)],
           "largest runs ~\\$400M today — \\$1B+ by 2027")
    fig.savefig(os.path.join(OUT, "fig_linkedin_cost.png"), dpi=DPI,
                facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ card 3
def card_market():
    bench = json.load(open(f"{DATA}/openrouter_benchmarks.json"))["data"]
    scores = {e["uid"]: e["score"]
              for e in bench["aaData"]["indexes"]["intelligence_index"]}
    prices = bench["weightedInputPrices"]
    models = json.load(open(f"{DATA}/openrouter_models.json"))["data"]
    ids = {m["id"]: m.get("created") for m in models}
    rows = []
    for uid, sc in scores.items():
        base = uid.rsplit("-", 1)[0] if uid[-8:].isdigit() else uid
        price = prices.get(uid, prices.get(base))
        created = ids.get(uid, ids.get(base))
        if price and created:
            rows.append((price, sc, pd.to_datetime(created, unit="s")))
    df = pd.DataFrame(rows, columns=["price", "score", "date"])
    print(f"card_market: {len(df)} models")

    def front(sub):
        sub = sub.sort_values("price")
        out, best = [], -1
        for _, r in sub.iterrows():
            if r["score"] > best:
                out.append(r)
                best = r["score"]
        return pd.DataFrame(out)

    oc = json.load(open(f"{DATA}/openrouter_open_closed.json"))["data"]
    sh = pd.DataFrame({"open": [r["ys"]["open"] for r in oc],
                       "closed": [r["ys"]["closed"] for r in oc]},
                      index=pd.to_datetime([r["x"] for r in oc])) / 1e12
    share = 100 * sh["open"] / (sh["open"] + sh["closed"])

    fig = card(
        ["Buyers choose quality", "per dollar"],
        "AI quality per dollar, and where the tokens go",
        ("Quality vs price          Open-weight share", .802),
        "Data: OpenRouter, December 2026 · gael-varoquaux.info")

    cmap = matplotlib.colormaps["viridis"]
    norm = matplotlib.colors.Normalize(
        mdates.date2num(df["date"].min()), mdates.date2num(df["date"].max()))
    ax = fig.add_axes([.08, .38, .38, .36])
    ax.scatter(df["price"], df["score"], s=65, c=mdates.date2num(df["date"]),
               cmap=cmap, norm=norm, lw=.4, edgecolors="white", alpha=.9)
    fr = front(df)
    ax.step(fr["price"], fr["score"], where="post", color="k", lw=3,
            alpha=.75)
    ax.set_xscale("log")
    ax.set_ylim(0, 72)
    ax.set_xlim(.006, 4)
    ax.set_xticks([.01, .1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"])
    style(ax)
    ax.annotate("2.5× in\n6 months", xy=(.07, 33), xytext=(.011, 52),
                fontsize=15, fontweight="bold", color=DARK,
                arrowprops=dict(arrowstyle="-", lw=1.4, color=DARK,
                                alpha=.6))

    ax2 = fig.add_axes([.62, .38, .31, .36])
    ax2.plot(share.index, share.values, lw=5, color="C2")
    ax2.fill_between(share.index, share.values, color="C2", alpha=.15)
    ax2.set_ylim(0, 100)
    ax2.set_xlim(share.index[0], share.index[-1])
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    style(ax2)
    for x, y in [(share.index[0], share.iloc[0]),
                 (share.index[-1], share.iloc[-1])]:
        ax2.annotate(f"{y:.0f}%", (x, y), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=16,
                     fontweight="bold")

    fig.text(.5, .325, "input price ($/1M tokens)          "
             "December 2025 → November 2026",
             fontsize=15, color="#333d4d", ha="center")
    fig.text(.5, .117, "left: pareto front, cheapest model per quality · "
             "right: % of tokens on open weights",
             fontsize=14, fontweight="bold", color=DARK, ha="center")
    fig.text(.5, .082, "of the ten smartest models, only two took >1% of "
             "November tokens", fontsize=14.5, color=GRAY, ha="center")
    banner(fig, .155, .125,
           [("2.5× quality ", AMBER), ("every 6 months", "white")],
           "same price — and 78% of tokens on open-weight models")
    fig.savefig(os.path.join(OUT, "fig_linkedin_market.png"), dpi=DPI,
                facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    card_maths()
    card_cost()
    card_market()
    print("wrote fig_linkedin_{maths,cost,market}.png")
