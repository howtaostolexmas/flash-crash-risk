"""Draw every figure in the README from the saved results."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from flashrisk.results import load

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#a3a3a3"
OUT = Path("results")

mpl.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "ytick.minor.size": 0,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white",
})  # fmt: skip


def finish(fig, name: str, title: str, subtitle: str, top: float) -> None:
    """Title and subtitle in the same place on every figure. `top` is in inches."""
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - top / h), h_pad=1.8, w_pad=3)
    fig.text(0.012, 1 - 0.12 / h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.42 / h, subtitle, fontsize=10, color=MUTED, va="top", linespacing=1.4)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def clock(ax, minutes: int) -> None:
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, minutes)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))


def crash_2023() -> None:
    lo, hi = "2023-08-17 21:30", "2023-08-17 22:00"
    sec = pd.read_parquet("data/ticks/2023-08-17.parquet")[lo:hi]
    book = pd.read_parquet("data/panel/BTCUSDT.parquet")[lo:hi]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.4), sharex=True, height_ratios=[1.3, 1, 1])
    axes[0].plot(sec.index, sec.mid, color=BLUE, lw=1.6)
    axes[0].set_title("Price, dollars per bitcoin")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].step(book.index, book.b1 / 1e6, where="post", color=BLUE)
    axes[1].set_title("Buy orders waiting within 1% of the price, $ million")
    axes[1].set_ylim(0)
    top = book.b1[: book.close.idxmin()].idxmax()
    for t, offset in ((top, (-8, 1)), (pd.Timestamp("2023-08-17 21:46"), (0, 22))):
        axes[1].annotate(f"${book.b1[t] / 1e6:.0f}M at {t:%H:%M}", (t, book.b1[t] / 1e6), offset,
                         textcoords="offset points", ha="right" if offset[0] else "left")  # fmt: skip
    axes[2].plot(sec.index, sec.spread_bp.clip(lower=0.02), color=BLUE, lw=1.2)
    axes[2].set_yscale("log")
    axes[2].set_title("Gap between best bid and ask, basis points (log scale)")
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    clock(axes[2], 5)
    axes[2].set_xlabel("UTC, 17 August 2023")
    axes[2].set_xlim(sec.index[0], sec.index[-1])
    finish(fig, "crash_2023", "The book looked healthiest just before it vanished",
           "BTCUSDT perpetual futures on Binance", 0.7)  # fmt: skip


def forecast() -> None:
    rows = [("gaussian", "No jumps"), ("poisson", "Random jumps"), ("hawkes", "Hawkes jumps"),
            ("A", "A. Price and volume"), ("B", "B. A + Hawkes intensity"),
            ("C", "C. B + order book"), ("boost A", "Boosted trees, A"),
            ("boost C", "Boosted trees, C")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True, sharex=True)
    y = np.array([0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2])
    for ax, (symbol, name) in zip(
        axes, (("BTCUSDT", "Bitcoin"), ("ETHUSDT", "Ether")), strict=True
    ):
        res = load(OUT / f"forecast_{symbol}.json")["drop_1%"]
        for yi, (key, _) in zip(y, rows, strict=True):
            lo, hi = res["intervals"][key]
            color = ORANGE if key in ("C", "boost C") else BLUE
            ax.plot([lo, hi], [yi, yi], color=color, lw=2)
            ax.plot(res["scores"][key]["skill"], yi, "o", ms=8, color=color, mec="white", mew=1.5)
        ax.set_title(name)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlim(0, 0.33)
        ax.set_xlabel("Improvement over always forecasting the average")
    axes[0].set_yticks(y, [label for _, label in rows], color=INK)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], color=c, marker="o", ms=7, lw=2) for c in (BLUE, ORANGE)]
    axes[1].legend(handles, ["without the order book", "with the order book"], loc="lower left")
    finish(fig, "forecast", "The order book does not improve the forecast",
           "Chance of a 1% drop within 10 minutes. Trained on 2023 and 2024, tested on 2025 and "
           "2026.\nBars are 95% intervals.", 0.9)  # fmt: skip


def impact() -> None:
    crashes, stress = load(OUT / "crashes.json"), load(OUT / "stress.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), width_ratios=[1, 1, 1])
    ax = axes[0]
    res = stress["BTCUSDT"]["impact"]
    u, r = np.array(res["curve"]["u"]), np.array(res["curve"]["r"])
    grid = np.linspace(-2.2, 2.2, 400)
    law = res["kappa"] * 1e4 * np.sign(grid) * np.abs(grid) ** 0.75
    ax.plot(grid, law, color=GREY, lw=2, label="fitted on 2023 and 2024")
    keep = np.abs(u) < 2.2
    ax.plot(u[keep], r[keep], "o", ms=6, color=BLUE, mec="white", mew=0.8, label="2025 and 2026")
    ax.set_title("Price move in one minute, bp")
    ax.set_xlabel("Net buying ÷ depth within 1%")
    ax.legend(loc="upper left", fontsize=9)
    for ax, (day, label) in zip(
        axes[1:], (("2023-08-17", "17 August 2023"), ("2025-10-10", "10 October 2025")), strict=True
    ):
        rep = crashes[day]["replay"]
        t = pd.to_datetime(rep["time"])
        a, b = t.get_loc(rep["peak"]), t.get_loc(rep["trough"])
        part = slice(a, min(b + 15, len(t)))
        close, normal = np.array(rep["close"]), np.array(rep["frozen_path"])
        real = close[part] / close[a] - 1
        model = np.expm1(normal[part] - normal[a])
        ax.plot(t[part], model, color=GREY)
        ax.plot(t[part], real, color=BLUE)
        ax.annotate("expected from the selling", (t[part][-1], 0), (0, -2),
                    textcoords="offset points", ha="right", va="top", color=MUTED)  # fmt: skip
        ax.annotate(f"actual {real[b - a]:.0%}", (t[b], real[b - a]), (-8, -3),
                    textcoords="offset points", ha="right", color=INK)  # fmt: skip
        ax.set_ylim(-0.135, 0.012)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(f"Bitcoin, {label}")
        clock(ax, 5 if day < "2024" else 15)
        ax.set_xlabel("UTC")
    finish(fig, "impact", "Selling explains only about a third of each crash",
           "Left: how far net buying or selling usually moves the price. Middle and right: that "
           "rule applied to two crashes, with depth held at its level of the day before.", 0.7)  # fmt: skip


def hawkes() -> None:
    crash = load(OUT / "crashes.json")["2025-10-10"]["reflexivity"]
    f = pd.DataFrame(crash["2025-10-10"])
    t = pd.to_datetime(f.time) + pd.Timedelta("5min")
    calm = pd.DataFrame([r for d, v in crash.items() if d != "2025-10-10" for r in v])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for ax, suffix, title in ((axes[0], "", "Standard estimate"),
                              (axes[1], "_paced", "After removing the changing pace")):  # fmt: skip
        ax.axhline(calm[f"real{suffix}"].median(), color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.annotate("median of the 3 days before", (t.iloc[-1], calm[f"real{suffix}"].median()),
                    (0, -13), textcoords="offset points", ha="right", color=MUTED, fontsize=9)  # fmt: skip
        ax.plot(t, f[f"placebo{suffix}"], color=ORANGE, label="placebo with no memory")
        ax.plot(t, f[f"real{suffix}"], color=BLUE, label="real orders")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(mdates.HourLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel("UTC, 10 October 2025")
    axes[0].set_ylabel("Share of orders triggered by other orders")
    axes[0].legend(loc="lower left")
    finish(fig, "hawkes", "Orders did feed on each other, but the usual number cannot show it",
           "Hawkes branching ratio of market orders in 10-minute windows, bitcoin", 0.7)  # fmt: skip


def tails() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    rows = load(OUT / "forecast_BTCUSDT.json")["jumps"]["tails"]
    k = [r["k"] for r in rows]
    for key, color, label in (("normal", GREY, "normal"), ("merton", AQUA, "Merton"),
                              ("kou", ORANGE, "Kou"), ("observed", BLUE, "real")):  # fmt: skip
        v = np.array([r[key] for r in rows])
        ax.plot(k, v, "-o", ms=7, mec="white", mew=1.2, color=color, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 3e-2)
    ax.set_xticks(k)
    ax.set_xlabel("Size of a one-minute fall, in units of forecast volatility")
    ax.set_title("Share of minutes with a larger fall (log scale)")
    ax.legend(loc="lower left")
    finish(fig, "tails", "Textbook jump models miss the falls that matter most",
           "Bitcoin, 2023 and 2024", 0.7)  # fmt: skip


def stress() -> None:
    table = pd.DataFrame(load(OUT / "stress.json")["BTCUSDT"]["forced_sale"])
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True)
    for ax, (depth, g) in zip(axes, table.groupby("depth", sort=False), strict=True):
        ax.plot(g.size_musd, g.median_no_feedback, "-o", ms=7, mec="white", color=GREY,
                label="median, book stays put")  # fmt: skip
        ax.plot(g.size_musd, g["median"], "-o", ms=7, mec="white", color=BLUE,
                label="median, book reacts")  # fmt: skip
        ax.plot(g.size_musd, g.worst_1pct, "-o", ms=7, mec="white", color=ORANGE,
                label="worst 1%, book reacts")  # fmt: skip
        ax.set_title({1.0: "Normal depth", 0.5: "Half of normal", 0.3: "30% of normal"}[depth])
        ax.set_xlabel("Sold within 5 minutes, $ million")
        ax.set_ylim(-0.215, 0.005)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        last = g.iloc[-1]
        ax.annotate(f"{last.worst_1pct:.0%}", (last.size_musd, last.worst_1pct), (-10, -12),
                    textcoords="offset points", ha="right", color=INK)  # fmt: skip
    axes[0].legend(loc="lower left", fontsize=9)
    finish(fig, "stress", "The same sale does far more damage in a thin book",
           "Simulated lowest price within 10 minutes of a forced bitcoin sale", 0.7)  # fmt: skip


if __name__ == "__main__":
    for draw in (crash_2023, forecast, impact, hawkes, tails, stress):
        draw()
