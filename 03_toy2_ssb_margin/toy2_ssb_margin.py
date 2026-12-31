"""SPIKE-RAN toy 2: schedule-clocked LIF vs slot-clocked LIF vs per-SSB CUSUM for weak SSB jamming,
and the detection margin (damage JSR minus detection JSR).

Toy model only: noise levels, spike weights, leak and the damage curve are hand-chosen, not measured.
Run:  python spikeran_toy2_ssb_margin.py   (needs numpy, pandas, matplotlib)
Writes toy2_detection_curves.csv, toy2_period_invariance.csv, toy2_margins.csv, toy2_ssb_margin.png
next to this script.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)

SD_P, SD_PSS, SNR_DB = 0.3, 0.4, 20.0   # feature noise (dB) and SNR
K, BURN, N = 5, 60, 4000                # 5-burst decision window, clean burn-in occasions, trials
W = 0.6                                 # spike weight into the LIF neuron


def features(J, n):
    """SSB power rise and PSS peak drop (dB) at one SSB occasion; J = jammer/signal on SSB elements."""
    x1 = 10 * np.log10(1 + J) + SD_P * rng.standard_normal(n)
    x2 = -10 * np.log10(1 + 2 * J) + SD_PSS * rng.standard_normal(n)
    return x1, x2


def scores(J_attack, period_slots, n=N):
    """Window-max score of four detectors: clean burn-in, then K SSB occasions at J_attack."""
    T = BURN + K
    J = np.zeros(T)
    J[BURN:] = J_attack
    x1 = np.empty((n, T))
    x2 = np.empty((n, T))
    for t in range(T):
        x1[:, t], x2[:, t] = features(J[t], n)
    s = W * (x1 > 2 * SD_P) + W * (x2 < -2 * SD_PSS)   # send-on-delta UP / DOWN spikes
    z = (x1 / SD_P + (-x2) / SD_PSS) / np.sqrt(2)        # soft score for CUSUM
    betas = {
        "Slot-clocked LIF (0.7 per slot)": 0.7 ** period_slots,
        "Schedule-clocked LIF (0.7 per SSB)": 0.7,
        "Slot-clocked LIF tuned for 20 ms": (0.7 ** (1 / 40)) ** period_slots,
    }
    out = {}
    for name, b in betas.items():
        v = np.zeros(n)
        mx = np.zeros(n)
        for t in range(T):
            v = b * v + s[:, t]
            if t >= BURN:
                mx = np.maximum(mx, v)
        out[name] = mx
    S = np.zeros(n)
    mx = np.zeros(n)
    for t in range(T):
        S = np.maximum(0, S + z[:, t] - 0.5)
        if t >= BURN:
            mx = np.maximum(mx, S)
    out["Per-SSB CUSUM (non-spiking)"] = mx
    return out


P20 = 40  # 20 ms SSB period at 30 kHz subcarrier spacing = 40 slots
clean = scores(0.0, P20, 20000)
theta = {k: np.quantile(v, 0.95) for k, v in clean.items()}   # 5% false alarms per window, set once

jsr = np.arange(-20, 6, 1.0)
rows = []
for j in jsr:
    sc = scores(10 ** (j / 10), P20)
    for k, v in sc.items():
        rows.append((k, j, np.mean(v > theta[k])))
curves = pd.DataFrame(rows, columns=["detector", "jsr_db", "p_detect"])

sinr = -10 * np.log10(10 ** (-SNR_DB / 10) + 10 ** (jsr / 10))
p_fail = 1 / (1 + np.exp(sinr / 1.0))           # toy MIB-failure curve centred at 0 dB SINR
jsr_damage = jsr[np.argmax(p_fail >= 0.10)]

summ = []
for k, g in curves.groupby("detector", sort=False):
    ok = g[g.p_detect >= 0.90]
    jd = ok.jsr_db.min() if len(ok) else np.nan
    summ.append((k, jd, jsr_damage - jd))
margins = pd.DataFrame(summ, columns=["detector", "detect_jsr_db", "margin_db"])

inv = []
for pm in [5, 10, 20, 40, 80, 160]:
    c0 = scores(0.0, 2 * pm, 8000)
    a8 = scores(10 ** (-8 / 10), 2 * pm, 8000)
    for k in theta:
        inv.append((k, pm, np.mean(c0[k] > theta[k]), np.mean(a8[k] > theta[k])))
inv = pd.DataFrame(inv, columns=["detector", "ssb_period_ms", "false_alarm", "p_detect_at_-8dB"])

print("damage JSR (>=10% MIB failure):", jsr_damage, "dB")
print(margins.to_string(index=False))
curves.to_csv(OUT / "toy2_detection_curves.csv", index=False)
inv.to_csv(OUT / "toy2_period_invariance.csv", index=False)
margins.to_csv(OUT / "toy2_margins.csv", index=False)

style = {
    "Schedule-clocked LIF (0.7 per SSB)": ("Schedule-clocked LIF", "#d9480f", "-", "o"),
    "Slot-clocked LIF (0.7 per slot)": ("Slot-clocked LIF", "#5f6b7a", "--", "s"),
    "Slot-clocked LIF tuned for 20 ms": ("Slot-clocked LIF, tau tuned for 20 ms", "#1c7ed6", ":", "^"),
    "Per-SSB CUSUM (non-spiking)": ("Per-SSB CUSUM (non-spiking)", "#2b2b2b", "-.", "D"),
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.9, 4.6), layout="constrained")
for k, (lab, col, ls, mk) in style.items():
    if k != "Slot-clocked LIF tuned for 20 ms":
        g = curves[curves.detector == k]
        a.plot(g.jsr_db, g.p_detect, ls=ls, color=col, marker=mk, ms=4, label=lab)
    g = inv[inv.detector == k]
    b.plot(g.ssb_period_ms, 100 * g.false_alarm, ls=ls, color=col, marker=mk, ms=5, label=lab)
a.plot(jsr, p_fail, color="#7b2cbf", lw=1.6, label="Damage: P(MIB decoding fails)")
a.axhline(0.9, color="#9aa0a8", lw=0.8)
jd = margins.loc[margins.detector == "Schedule-clocked LIF (0.7 per SSB)", "detect_jsr_db"].item()
a.annotate("", xy=(jsr_damage, 0.2), xytext=(jd, 0.2), arrowprops=dict(arrowstyle="<->", color="#d9480f"))
a.text((jd + jsr_damage) / 2, 0.24, f"margin {jsr_damage - jd:.0f} dB", ha="center", color="#b8400c")
a.set_xlabel("Jammer-to-signal ratio on SSB elements (dB)")
a.set_ylabel("Probability")
a.set_title("SSB jamming, 20 ms period")
b.axhline(5, color="#9aa0a8", lw=0.8)
b.set_xscale("log", base=2)
b.set_xticks([5, 10, 20, 40, 80, 160])
b.set_xticklabels(["5", "10", "20", "40", "80", "160"])
b.set_xlabel("SSB period configured in the cell (ms)")
b.set_ylabel("False alarms per 5-burst window (%)")
b.set_title("Thresholds fixed at 20 ms")
h1, l1 = b.get_legend_handles_labels()
h2, l2 = a.get_legend_handles_labels()
fig.legend(h1 + [h2[-1]], l1 + [l2[-1]], loc="outside lower center", ncols=3, fontsize=9)
fig.savefig(OUT / "toy2_ssb_margin.png", dpi=300)
