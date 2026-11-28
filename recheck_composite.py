"""
Composite bubble score recheck.

The notebook (cell 3-1) takes `iloc[-1]` of the dot-com table as the
"dot-com peak". That row is 2000-12, which is already in the Panic phase.
This script recomputes the score with the same formula and the same
inputs, picking the actual peak row (2000-03) instead.

Run:  python recheck_composite.py        (numpy, matplotlib)
"""
import numpy as np
import matplotlib.pyplot as plt

W_SENT, W_QUANT = 0.4, 0.6


def quant_score(nasdaq, cape, buffett, vix):
    s = [
        np.clip((nasdaq - 100) / 200, 0, 1),
        np.clip((cape - 15) / 30, 0, 1),
        np.clip((buffett - 80) / 120, 0, 1),
        np.clip((40 - vix) / 30, 0, 1),
    ]
    return float(np.mean(s))


# same rows as the notebook: (nasdaq_norm, CAPE, Buffett %, VIX)
DOT_PEAK = (320, 44.2, 190, 18)   # 2000-03, Euphoria
DOT_END = (130, 30.5, 95, 35)     # 2000-12, Panic  <- used in the report
SEMI_NOW = (195, 38.5, 206, 16)   # 2026-06

# mean Qwen sentiment in [-2, 2] -> [0, 1]
SENT_DOT = (0.24 + 2) / 4
SENT_SEMI = (0.50 + 2) / 4


def composite(sent, row):
    q = quant_score(*row)
    return q, W_SENT * sent + W_QUANT * q


rows = {
    "Dot-com 2000-12 (report)": composite(SENT_DOT, DOT_END),
    "Dot-com 2000-03 (peak)": composite(SENT_DOT, DOT_PEAK),
    "Semi/AI 2026-06": composite(SENT_SEMI, SEMI_NOW),
}

print(f"{'':28s} {'quant':>6s} {'composite':>10s}")
for k, (q, c) in rows.items():
    print(f"{k:28s} {q:6.3f} {c:10.3f}")

peak = rows["Dot-com 2000-03 (peak)"][1]
now = rows["Semi/AI 2026-06"][1]
print(f"\ncurrent / dot-com peak = {now / peak:.0%}")

# figure
labels = ["Dot-com\n2000-03 peak", "Semi/AI\n2026-06"]
vals = [peak, now]
colors = ["#E05C3A", "#2E78C7"]

fig, ax = plt.subplots(figsize=(7, 2.6))
ax.barh(labels, vals, color=colors, height=0.55)
for y, v in enumerate(vals):
    ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontweight="bold")
ax.axvline(0.75, color="#F5A623", ls="--", lw=1, label="warning 0.75")
ax.axvline(0.90, color="#C0392B", ls="--", lw=1, label="danger 0.90")
ax.set_xlim(0, 1)
ax.invert_yaxis()
ax.set_xlabel("composite bubble score (0.4 sentiment + 0.6 quant)")
ax.legend(loc="lower right", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/composite_recheck.png", dpi=160)
print("saved figures/composite_recheck.png")
