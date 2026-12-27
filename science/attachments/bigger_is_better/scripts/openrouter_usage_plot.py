"""Model usage over time, as measured by OpenRouter token traffic.

Inputs (cached next to this script):
  - openrouter_model_rankings.json : weekly tokens of the top-9 models +
    the "Others" aggregate, Dec 2025 - Nov 2026 (openrouter.ai stats API)
  - openrouter_open_closed.json    : weekly open vs closed tokens, same window
  - openrouter_benchmarks.json / openrouter_models.json : per-model prices
  - token_history/<date>.json      : daily per-model tokens for ~535 models,
    Jun 2026 - Dec 2026, from the Socialpranker/token-history archive of
    openrouter.ai rankings (fetched on first run)

Draws two figures:
  figs/usage_over_time.pdf  stacked weekly tokens, layers colored by input
                            price (viridis, log scale), "Others" colored by
                            its measured weekly average price; no legend,
                            arrows annotate the bands on the right
  figs/open_vs_closed.pdf   open-weight share of weekly tokens, the largest
                            contiguous span ending today (the API window)
"""
import datetime
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.colors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..")
TH_DIR = f"{HERE}/token_history"
TH_RAW = ("https://raw.githubusercontent.com/Socialpranker/token-history/"
          "main/data/models/daily/{}")

RENAME = {"Glm": "GLM", "Gpt": "GPT", "Deepseek": "DeepSeek", "Mimo": "MiMo",
          "Nemotron 3 Ultra 550b A55b": "Nemotron 3 Ultra"}


def short_name(slug):
    """'deepseek/deepseek-v4.1-flash-20261017' -> 'DeepSeek V4.1 Flash'."""
    free = slug.endswith(":free")
    base = slug.split("/", 1)[1].rstrip(":free").rstrip("-")
    base = base.rsplit("-", 1)[0] if base[-8:].isdigit() else base
    parts = [w.upper() if len(w) <= 3 and any(c.isdigit() for c in w)
             else w.capitalize() for w in base.split("-")]
    out = " ".join(parts)
    for k, v in RENAME.items():
        out = out.replace(k, v)
    return out + " free" if free else out


# ------------------------------------------------------------- input prices
def build_prices():
    """Input price ($/1M tokens) per model base slug."""
    prices = {}
    bench = json.load(open(f"{DATA}/openrouter_benchmarks.json"))["data"]
    for slug, p in bench["weightedInputPrices"].items():
        prices[slug.rsplit("-", 1)[0] if slug[-8:].isdigit() else slug] = p
    for m in json.load(open(f"{DATA}/openrouter_models.json"))["data"]:
        base = m["id"].rsplit("-", 1)[0] if m["id"][-8:].isdigit() else m["id"]
        if base in prices:
            continue
        try:
            prompt = float(m["pricing"]["prompt"]) * 1e6  # $/token -> $/1M
        except (KeyError, ValueError, TypeError):
            continue
        if prompt > 0:
            prices[base] = prompt
    return prices


def base_slug(slug):
    return slug.rsplit("-", 1)[0] if slug[-8:].isdigit() else slug


# ------------------------------------------------- daily tail from archive
def fetch_token_history():
    """Cache the daily per-model token snapshots (token-history archive)."""
    os.makedirs(TH_DIR, exist_ok=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/Socialpranker/token-history"
        "/contents/data/models/daily",
        headers={"User-Agent": "Mozilla/5.0 talk-figs"})
    names = sorted(x["name"] for x in json.load(
        urllib.request.urlopen(req, timeout=60)))
    for i, name in enumerate(names):
        path = f"{TH_DIR}/{name}"
        if os.path.exists(path):
            continue
        data = urllib.request.urlopen(
            urllib.request.Request(TH_RAW.format(name),
                                   headers={"User-Agent": "Mozilla/5.0"}),
            timeout=60).read()
        open(path, "wb").write(data)
        if i % 20 == 0:
            print(f"  fetched {i + 1}/{len(names)}")
    return [f"{TH_DIR}/{n}" for n in names]


def weekly_tail_price(paths, days, prices, top_slugs, week_end):
    """Token-weighted avg input price of everything outside the top slots.

    Uses the archived daily snapshots; returns nan when the week has too
    few daily files to be trusted.
    """
    lo = week_end.date() - datetime.timedelta(days=6)
    tok, spent = 0.0, 0.0
    used = 0
    for path, day in zip(paths, days):
        if not (lo <= day <= week_end.date()):
            continue
        for slug, t in json.load(open(path)).items():
            if slug in top_slugs:
                continue
            p = prices.get(base_slug(slug))
            if p is None or p <= 0:
                continue
            tok += t
            spent += t * p
        used += 1
    if used < 5 or tok == 0:
        return np.nan
    return spent / tok


# ---------------------------------------------------------- usage over time
def usage_figure():
    weeks = json.load(open(f"{DATA}/openrouter_model_rankings.json"))["data"]["data"]
    prices = build_prices()
    acc, series_slugs, top_slugs = {}, {}, set()
    for wk in weeks:
        for slug, tok in wk["ys"].items():
            if slug != "Others":
                top_slugs.add(slug)
            key = "Others" if slug == "Others" else short_name(slug)
            acc.setdefault(key, {})[wk["x"]] = \
                acc.get(key, {}).get(wk["x"], 0) + tok
            if slug != "Others":
                series_slugs.setdefault(key, set()).add(slug)

    df = pd.DataFrame(acc).sort_index().fillna(0.0)
    df.index = pd.to_datetime(df.index)
    # keep only series alive at the last week (annotations point at the
    # right edge of the plot)
    live = [c for c in df.columns if c == "Others" or df[c].iloc[-1] > 0.05]
    df = df[live]
    top = [c for c in df.sum().sort_values(ascending=False).index
           if c != "Others"][:7]
    df = df[top + ["Others"]] / 1e12  # trillions of tokens per week

    def series_price(name):
        if name.endswith(" free"):
            return 0.0
        cand = [p for s in series_slugs.get(name, [])
                if (p := prices.get(base_slug(s))) is not None]
        if not cand:
            print(f"!! no price for series {name}")
            return np.nan
        return min(cand)

    price = {name: series_price(name) for name in top}
    for name in top:
        print(f"price {name:26s} ${price[name]:7.4f} /1M input tokens")

    # weekly average price of the Others tail (measured Sep 2026 on; held
    # constant before the first measurement)
    th_paths = fetch_token_history()
    th_days = [datetime.date.fromisoformat(os.path.basename(p)[:-5])
               for p in th_paths]
    tail_price = pd.Series(np.nan, index=df.index)
    for week_end in df.index:
        tail_price[week_end] = weekly_tail_price(
            th_paths, th_days, prices, top_slugs, week_end)
    print("tail avg price measured weeks:",
          {str(k.date()): round(v, 4) for k, v in tail_price.dropna().items()})
    # smooth: the daily archive has holes, weekly medians over 4 weeks
    tail_price = tail_price.rolling(4, min_periods=1).median()
    tail_price = tail_price.ffill().bfill()
    print("tail avg price used: %.3f -> %.3f $/1M"
          % (tail_price.iloc[0], tail_price.iloc[-1]))

    # stack order: cheapest at the bottom, Others (time-varying price) on top
    order = sorted(top, key=lambda n: price[n] if price[n] > 0 else 0)
    lo = min(p for p in price.values() if p > 0)
    hi = max(p for p in price.values() if p > 0)
    cmap = matplotlib.colormaps["viridis"]
    # scale spans the plotted prices: cheapest -> darkest, most expensive
    # (thin band) -> yellow; full dynamic range across the actual data
    norm = matplotlib.colors.LogNorm(vmin=lo, vmax=hi)

    plt.rc("font", size=13)
    fig = plt.figure(figsize=(6.2, 3.4))
    # [ plot | annotation zone | colorbar ]
    ax = fig.add_axes([.115, .13, .515, .83])
    y = np.zeros(len(df))
    for name in order:
        c = cmap(.0) if price[name] == 0 else cmap(norm(price[name]))
        ax.fill_between(df.index, y, y + df[name], color=c, alpha=.95,
                        lw=.3, edgecolor="white")
        y = y + df[name].to_numpy()
    # Others: per-week color from the measured tail price
    seg_colors = cmap(norm(tail_price.to_numpy()[:-1]))
    ax.fill_between(df.index, y, y + df["Others"].to_numpy(),
                    facecolors=seg_colors, alpha=.9, lw=.3,
                    edgecolor="white")
    y_tot = y + df["Others"].to_numpy()
    ax.set_ylabel("Tokens per week (T)")
    ax.set_ylim(0, y_tot.max() * 1.06)
    ax.set_xlim(df.index[0], df.index[-1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color="k", alpha=.08, lw=.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # annotations instead of a legend: arrows land mid-band at the right
    # edge; text sits in the gap before the colorbar
    centers, cum = {}, 0.0
    for name in order + ["Others"]:
        h = df[name].iloc[-1]
        centers[name] = cum + h / 2
        cum += h
    ordered = sorted(centers, key=lambda n: centers[n])
    min_gap = ax.get_ylim()[1] * .07
    placed = []
    for name in ordered:
        y_c = centers[name]
        if placed and y_c - placed[-1] < min_gap:
            y_c = placed[-1] + min_gap
        placed.append(y_c)
        text = name
        if len(text) > 13:  # wrap long band names on two lines
            cut = text.rfind(" ", 0, 13)
            text = text[:cut] + "\n" + text[cut + 1:]
        ax.annotate(text, xy=(1.01, centers[name]),
                    xycoords=("axes fraction", "data"),
                    xytext=(1.07, y_c), textcoords=("axes fraction", "data"),
                    fontsize=10, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=.9, color="k",
                                    alpha=.55, shrinkA=0, shrinkB=0))
    cax = fig.add_axes([.86, .125, .022, .83])
    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                        cax=cax)
    cbar.set_label("Input price ($/1M tokens)", fontsize=10)
    cbar.set_ticks([0.01, 0.1, hi])
    cbar.set_ticklabels(["0.01", "0.1", f"{hi:.2g}"])
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_visible(False)

    # inset: open-weight share of tokens (upper-left of the plot is
    # empty: the token volume grows rightwards)
    oc = json.load(open(f"{DATA}/openrouter_open_closed.json"))["data"]
    oc_df = pd.DataFrame(
        {"open": [r["ys"]["open"] for r in oc],
         "closed": [r["ys"]["closed"] for r in oc]},
        index=pd.to_datetime([r["x"] for r in oc])) / 1e12
    share = 100 * oc_df["open"] / (oc_df["open"] + oc_df["closed"])
    ins = fig.add_axes([.16, .50, .30, .39])
    ins.plot(share.index, share.values, lw=2.2, color="C2")
    ins.set_ylim(0, 100)
    ins.set_xticks([])
    ins.set_yticks([0, 50, 100])
    ins.set_yticklabels(["0", "50", "100%"], fontsize=9)
    ins.tick_params(length=0)
    ins.set_title("open-weight share of tokens", fontsize=10, pad=3)
    ins.spines[["top", "right"]].set_visible(False)
    for x, y in [(share.index[0], share.iloc[0]),
                 (share.index[-1], share.iloc[-1])]:
        ins.annotate(f"{y:.0f}%", (x, y), xytext=(0, 4),
                     textcoords="offset points", ha="center", fontsize=9)

    fig.text(.995, .015, "Data: openrouter.ai", ha="right", fontsize=9,
             alpha=.6)
    fig.savefig(os.path.join(OUT, "fig_usage_price.png"), dpi=200)
    print("wrote fig_usage_price.png")
    print("last week totals (T):")
    print(df.iloc[-1].sort_values(ascending=False).round(1).to_string())


# ---------------------------------------------------------- open vs closed
def open_closed_figure():
    oc = json.load(open(f"{DATA}/openrouter_open_closed.json"))["data"]
    df = pd.DataFrame(
        {"open": [r["ys"]["open"] for r in oc],
         "closed": [r["ys"]["closed"] for r in oc]},
        index=pd.to_datetime([r["x"] for r in oc])) / 1e12
    share = 100 * df["open"] / (df["open"] + df["closed"])

    plt.rc("font", size=12.5)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.plot(share.index, share.values, lw=2.6, color="C2")
    ax.fill_between(share.index, share.values, color="C2", alpha=.18)
    ax.set_ylabel("Open-weight share of tokens (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(share.index[0], share.index[-1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color="k", alpha=.08, lw=.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    for x, y in [(share.index[0], share.iloc[0]),
                 (share.index[-1], share.iloc[-1]),
                 (share.idxmax(), share.max())]:
        ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=11)
    fig.text(.97, .015, "Data: openrouter.ai", ha="right", fontsize=9,
             alpha=.6)
    fig.tight_layout(rect=(0, 0, .97, 1))
    fig.savefig(os.path.join(OUT, "fig_open_vs_closed.png"), dpi=200)
    print("wrote fig_open_vs_closed.png")
    print("open share: %.0f%% -> %.0f%% (peak %.0f%%), %d weeks"
          % (share.iloc[0], share.iloc[-1], share.max(), len(share)))


if __name__ == "__main__":
    usage_figure()
    open_closed_figure()
