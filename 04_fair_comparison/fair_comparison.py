"""SPIKE-RAN fair comparison (ablation) for weak SSB jamming.

Every set-up sees the same toy SSB signals, the same 20 ms SSB period and exactly 5% false alarms
(randomised threshold, set on clean signal). Each row changes one thing:
spike sensitivity (3 or 2 noise SDs), waiting 1 or 5 SSB bursts, neuron memory across bursts,
or a non-spiking CUSUM test.

Toy model only: noise levels, weights and leak are hand-chosen, not measured.
Run:  python fair_comparison.py      (needs numpy, pandas, matplotlib)
Writes fair_summary.csv, fair_curves.csv and fair_comparison.png next to this file.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(2027)
SD_P, SD_PSS = 0.3, 0.4
BURN, N, NCLEAN = 60, 6000, 40000


def run(J_attack, cfg, n):
    """Max detector score over the decision window: clean burn-in, then cfg['K'] SSB bursts at J_attack."""
    K = cfg["K"]
    T = BURN + K
    J = np.zeros(T)
    J[BURN:] = J_attack
    x1 = 10 * np.log10(1 + J)[None, :] + SD_P * rng.standard_normal((n, T))        # SSB power rise (dB)
    x2 = -10 * np.log10(1 + 2 * J)[None, :] + SD_PSS * rng.standard_normal((n, T))  # PSS peak drop (dB)
    mx = np.zeros(n)
    if cfg["kind"] == "cusum":
        z = (x1 / SD_P - x2 / SD_PSS) / np.sqrt(2)
        S = np.zeros(n)
        for t in range(T):
            S = np.maximum(0, S + z[:, t] - 0.5)
            if t >= BURN:
                mx = np.maximum(mx, S)
        return mx
    k = cfg["k"]
    s = 0.6 * (x1 > k * SD_P) + 0.6 * (x2 < -k * SD_PSS)    # send-on-delta spikes
    v = np.zeros(n)
    for t in range(T):
        v = cfg["beta"] * v + s[:, t]                        # LIF: leak, then add input
        if t >= BURN:
            mx = np.maximum(mx, v)
    return mx


def calibrate(clean, fa=0.05):
    """Randomised threshold: exactly 5% false alarms even when scores take only a few values."""
    th = np.quantile(clean, 1 - fa)
    p_gt, p_eq = np.mean(clean > th), np.mean(clean == th)
    g = 0.0 if p_eq == 0 else (fa - p_gt) / p_eq
    return th, g


def p_alarm(sc, th, g):
    return np.mean(sc > th) + g * np.mean(sc == th)


SLOT_LEAK_20MS = 0.7 ** 40   # leak 0.7 per slot: almost nothing is left after a 20 ms (40-slot) gap
CFGS = [
    ("1. Toy-1 style: 1 burst, 3σ spikes", dict(kind="lif", K=1, k=3, beta=SLOT_LEAK_20MS)),
    ("2. 1 burst, 2σ spikes", dict(kind="lif", K=1, k=2, beta=SLOT_LEAK_20MS)),
    ("3. 5 bursts, 2σ spikes, no memory (slot-clocked)", dict(kind="lif", K=5, k=2, beta=SLOT_LEAK_20MS)),
    ("4. 5 bursts, 3σ spikes, schedule-clocked", dict(kind="lif", K=5, k=3, beta=0.7)),
    ("5. 5 bursts, 2σ spikes, schedule-clocked", dict(kind="lif", K=5, k=2, beta=0.7)),
    ("6. 5 bursts, CUSUM (non-spiking)", dict(kind="cusum", K=5)),
]

jsr = np.arange(-20, 1, 1.0)
rows, summ = [], []
for name, cfg in CFGS:
    th, g = calibrate(run(0.0, cfg, NCLEAN))
    fa_check = p_alarm(run(0.0, cfg, NCLEAN), th, g)
    pdv = np.array([p_alarm(run(10 ** (j / 10), cfg, N), th, g) for j in jsr])
    rows += [(name, j, p) for j, p in zip(jsr, pdv)]
    ok = jsr[pdv >= 0.9]
    summ.append((name, cfg["K"] * 20, round(fa_check, 3), round(pdv[jsr == -10][0], 3),
                 round(pdv[jsr == -12][0], 3), round(pdv[jsr == -15][0], 3), ok.min() if len(ok) else np.nan))
res = pd.DataFrame(summ, columns=["set-up", "max delay (ms)", "false alarms (check)", "detect @ -10 dB",
                                  "detect @ -12 dB", "detect @ -15 dB", "90% detection reached at (dB)"])
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv(HERE / "fair_summary.csv", index=False)
pd.DataFrame(rows, columns=["setup", "jsr_db", "p_detect"]).to_csv(HERE / "fair_curves.csv", index=False)

# Figure: detection at -10 dB and -12 dB for each set-up (same 5% false alarms for all).
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9.0, 4.4), layout="constrained")
y = np.arange(len(res))[::-1]
h = 0.38
ax.barh(y + h / 2, 100 * res["detect @ -10 dB"], h, color="#d9480f", label="JSR −10 dB")
ax.barh(y - h / 2, 100 * res["detect @ -12 dB"], h, color="#f2a47c", label="JSR −12 dB")
for yi, a, b in zip(y, res["detect @ -10 dB"], res["detect @ -12 dB"]):
    ax.text(100 * a + 1, yi + h / 2, f"{int(100 * a + 0.5)}%", va="center", fontsize=9)
    ax.text(100 * b + 1, yi - h / 2, f"{int(100 * b + 0.5)}%", va="center", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels([f"{n}  ({d} ms)" for n, d in zip(res["set-up"], res["max delay (ms)"])], fontsize=9)
ax.set_xlim(0, 112)
ax.set_xlabel("Weak SSB jamming detected (%); every set-up has 5% false alarms")
ax.set_title("Fair comparison: spike sensitivity and waiting matter most", loc="left")
fig.legend(loc="outside lower center", ncols=2, fontsize=9)
fig.savefig(HERE / "fair_comparison.png", dpi=300)
print("saved fair_comparison.png")
