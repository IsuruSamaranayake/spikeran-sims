"""Plot toy 1 results (run `node toy1_sweep.js` first, which writes toy1_results.csv).
Run:  python toy1_plot.py      (needs pandas, matplotlib)
Writes toy1_detection_vs_jsr.png next to this file.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "toy1_results.csv", keep_default_na=False)  # keep the condition "None" as text
style = {
    "SSB jamming": ("#1c5fd6", "-", "o"),
    "PDCCH jamming": ("#0b8a8c", "-", "s"),
    "DM-RS jamming": ("#c98a00", "-", "^"),
    "Broadband jamming": ("#d9480f", "-", "D"),
    "Benign tone": ("#6f5aa8", ":", "v"),
    "None": ("#000000", "--", "x"),
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
for cond, (col, ls, mk) in style.items():
    g = d[d.condition == cond].sort_values("jsr_db")
    lab = "Clean channel (stays Normal)" if cond == "None" else (
        "Benign tone (reported Broadband)" if cond == "Benign tone" else cond)
    ax.plot(g.jsr_db, 100 * g.sentinel_correct, color=col, ls=ls, marker=mk, ms=7 if cond == "None" else 5,
            lw=2.2 if cond == "None" else 1.5, zorder=5 if cond == "None" else 2, label=lab)
ax.set_xlabel("Jammer-to-signal ratio in the attacked region (dB)")
ax.set_ylabel("Slots named correctly by the toy LIF stage (%)")
ax.set_title("Toy 1: strong jamming is named, weak jamming hides in the noise")
ax.set_ylim(-3, 103)
fig.legend(loc="outside lower center", ncols=3, fontsize=9)
fig.savefig(HERE / "toy1_detection_vs_jsr.png", dpi=300)
print("saved toy1_detection_vs_jsr.png")
