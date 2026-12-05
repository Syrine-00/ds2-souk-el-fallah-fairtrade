"""Figure for the slides: one warehouse over the test period, true episodes vs alerts."""
import matplotlib

matplotlib.use("Agg")  # no screen needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BLUE, ORANGE, AQUA, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
BANDS = {"HOARDING": (ORANGE, "Hoarding (true episode)"),
         "MARKET_SHOCK": (GRAY, "Market shock (must NOT alert)"),
         "QUALITY_DRIFT": (AQUA, "Quality drift (true episode)")}
ALERT_COLORS = {"SPECULATIVE_HOARDING": ORANGE, "SPECULATION_SUSPECTED": ORANGE, "QUALITY_DRIFT": AQUA}


def plot_warehouse(test_feats, result, node_code, path):
    s = test_feats.join(result[["is_alert", "anomaly_type"]].rename(columns={"anomaly_type": "alert_type"}))
    s = s[s["node_code"] == node_code]
    fig, ax = plt.subplots(4, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2.4, 2, .9]})
    for a in ax:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color("#cccccc")
        a.tick_params(colors=TXT2, labelsize=9)
        a.grid(axis="y", color="#eeeeee", lw=.8)
        a.set_axisbelow(True)
        for typ, (color, _) in BANDS.items():
            for _, ep in s[s["anomaly_type"] == typ].groupby("episode_id"):
                a.axvspan(ep["timestamp"].min(), ep["timestamp"].max(), color=color, alpha=.14, lw=0)
    ax[0].plot(s["timestamp"], s["PRICE"], color=BLUE, lw=1.6)
    ax[0].set_ylabel("Price (TND/kg)", color=TXT2, fontsize=9)
    ax[1].plot(s["timestamp"], s["WEIGHT"] / 1000, color=BLUE, lw=1.6)
    ax[1].set_ylabel("Stock (tonnes)", color=TXT2, fontsize=9)
    ax[2].plot(s["timestamp"], s["ACID"], color=BLUE, lw=1.2)
    ax[2].axhline(0.8, color=TXT2, lw=1, ls="--")
    ax[2].text(s["timestamp"].iloc[5], 0.83, "0.8% extra-virgin limit", color=TXT2, fontsize=8.5)
    ax[2].set_ylabel("Acidity (%)", color=TXT2, fontsize=9)
    for typ, color in ALERT_COLORS.items():
        ax[3].vlines(s.loc[s["is_alert"] & (s["alert_type"] == typ), "timestamp"], 0, 1, color=color, lw=1.4)
    ax[3].set_yticks([])
    ax[3].set_ylim(0, 1)
    ax[3].spines["left"].set_visible(False)
    ax[3].set_ylabel("Alerts", color=TXT2, fontsize=9, rotation=0, ha="right", va="center")
    ax[3].xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    handles = [Patch(color=c, alpha=.3, label=lab) for c, lab in BANDS.values()] + [
        Line2D([], [], color=ORANGE, lw=2, label="Alert: hoarding"),
        Line2D([], [], color=AQUA, lw=2, label="Alert: quality drift")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(.5, .945), labelcolor=TXT)
    fig.suptitle(f"{node_code}, test period (last 30 days): alerts fire on hoarding and quality drift, "
                 "not on the market shock", fontsize=11, color=TXT, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
