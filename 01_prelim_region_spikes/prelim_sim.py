"""
SPIKE-RAN preliminary simulation
================================
Simplified 5G NR downlink resource grid + protocol-aware jamming +
region-wise delta (send-on-delta) spike encoding + deterministic region rule.

What it tests: whether region features turned into UP/DOWN spikes stay
quiet on clean slots, and whether a fixed rule over the raised regions
names the attack (SSB, PDCCH, data-DMRS, broadband).

What it does NOT test: real radio signals, an SNN, neuromorphic hardware,
PSS synchronisation / sync loss, frequency-selective channels, multi-cell.

Assumptions (simplified, my choices):
  - 10 MHz, 15 kHz SCS -> 52 RBs = 624 subcarriers, 14 OFDM symbols / slot (1 ms)
  - SSB: 240 subcarriers x 4 symbols (2-5), present every 20 slots (20 ms)
  - CORESET: first 2 symbols, 24 RBs; PDCCH-DMRS on every 4th subcarrier
  - Data-DMRS: symbol 2, every 2nd subcarrier outside SSB/CORESET (type-1 like)
  - Reference region: data REs in symbols 6-13
  - QPSK on all REs, flat Rayleigh fading per slot, AWGN at 20 dB SNR
  - Jammer: complex Gaussian noise on the targeted REs, own Rayleigh fading,
    power set by the jammer-to-signal ratio (JSR)

Run:  python prelim_sim.py      (needs numpy, matplotlib)
Outputs (next to this script): printed results, prelim_results.json, prelim_region_spikes.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 7
rng = np.random.default_rng(SEED)

# ---------------- resource grid layout ----------------
NSC, NSYM = 624, 14
SSB_SC, SSB_SYM = np.arange(192, 432), [2, 3, 4, 5]
CORESET_SC, CORESET_SYM = np.arange(0, 144), [0, 1]
SNR_DB, SSB_PERIOD = 20.0, 20

masks = {}
m = np.zeros((NSYM, NSC), bool); m[np.ix_(CORESET_SYM, CORESET_SC)] = True; masks["coreset"] = m
m = np.zeros_like(m); m[np.ix_(CORESET_SYM, CORESET_SC[1::4])] = True; masks["pdcch_dmrs"] = m
non_ssb_pdsch = np.setdiff1d(np.arange(144, NSC), SSB_SC)
m = np.zeros_like(m); m[np.ix_([2], non_ssb_pdsch[::2])] = True; masks["data_dmrs"] = m
m = np.zeros_like(m); m[np.ix_(SSB_SYM, SSB_SC)] = True; masks["ssb"] = m
m = np.zeros_like(m); m[np.ix_(range(6, 14), non_ssb_pdsch)] = True; masks["ref"] = m


def slot(attack, jsr_db, ssb_present):
    """One received slot: returns known symbols x and received grid y."""
    x = (rng.choice([-1, 1], (NSYM, NSC)) + 1j * rng.choice([-1, 1], (NSYM, NSC))) / np.sqrt(2)
    h = (rng.normal() + 1j * rng.normal()) / np.sqrt(2)
    n = (rng.normal(size=(NSYM, NSC)) + 1j * rng.normal(size=(NSYM, NSC))) / np.sqrt(2) * 10 ** (-SNR_DB / 20)
    y = h * x + n
    if not ssb_present:
        y[masks["ssb"]] = n[masks["ssb"]]
    if attack != "normal":
        g = (rng.normal() + 1j * rng.normal()) / np.sqrt(2)
        tgt = {"ssb": masks["ssb"], "pdcch": masks["coreset"], "dmrs": masks["data_dmrs"],
               "broadband": np.ones((NSYM, NSC), bool)}[attack]
        jam = (rng.normal(size=(NSYM, NSC)) + 1j * rng.normal(size=(NSYM, NSC))) / np.sqrt(2) * 10 ** (jsr_db / 20)
        y = y + np.where(tgt, g * jam, 0)
    return x, y


def pilot_err_db(x, y, mk):
    """Residual (noise + interference) floor on known pilots, in dB."""
    xs, ys = x[mk], y[mk]
    hhat = np.mean(ys / xs)
    return 10 * np.log10(np.mean(np.abs(ys - hhat * xs) ** 2))


FEATS = ["SSB power", "CORESET power", "Data-DMRS power", "PDCCH-DMRS pilot error", "Data-DMRS pilot error"]


def features(x, y, ssb_present):
    pref = np.mean(np.abs(y[masks["ref"]]) ** 2)
    pw = lambda k: 10 * np.log10(np.mean(np.abs(y[masks[k]]) ** 2) / pref)  # power relative to reference region
    return {"SSB power": pw("ssb") if ssb_present else np.nan,
            "CORESET power": pw("coreset"),
            "Data-DMRS power": pw("data_dmrs"),
            "PDCCH-DMRS pilot error": pilot_err_db(x, y, masks["pdcch_dmrs"]),
            "Data-DMRS pilot error": pilot_err_db(x, y, masks["data_dmrs"])}


# ---------------- calibration on clean slots ----------------
cal = {f: [] for f in FEATS}
for s in range(2000):
    sp = s < 1000
    x, y = slot("normal", 0, sp)
    for f, v in features(x, y, sp).items():
        if not np.isnan(v):
            cal[f].append(v)
mu = {f: np.mean(v) for f, v in cal.items()}
sd = {f: np.std(v) for f, v in cal.items()}
K = 5.0  # spike step = 5 x clean SD
theta = {f: K * sd[f] for f in FEATS}
print("baseline mean/SD (dB):", {f: (round(float(mu[f]), 2), round(float(sd[f]), 3)) for f in FEATS})


class DeltaEncoder:
    """Send-on-delta: one UP/DOWN spike each time a feature moves one step from its last level."""
    def __init__(self):
        self.L = {f: mu[f] for f in FEATS}

    def step(self, feats):
        out = {}
        for f, v in feats.items():
            if np.isnan(v):
                out[f] = 0
                continue
            s = 0
            while v - self.L[f] > theta[f]:
                self.L[f] += theta[f]; s += 1
            while self.L[f] - v > theta[f]:
                self.L[f] -= theta[f]; s -= 1
            out[f] = s
        return out

    def raised(self, f):
        return (self.L[f] - mu[f]) >= theta[f] - 1e-9


def region_rule(enc, ssb_present):
    """Deterministic rule: which regions are raised -> attack type."""
    if ssb_present and enc.raised("SSB power"): return "ssb"
    if enc.raised("CORESET power"): return "pdcch"
    if enc.raised("Data-DMRS power"): return "dmrs"
    if enc.raised("PDCCH-DMRS pilot error") and enc.raised("Data-DMRS pilot error"): return "broadband"
    if enc.raised("PDCCH-DMRS pilot error") or enc.raised("Data-DMRS pilot error"): return "unknown"
    return "normal"


# ---------------- (a) timeline at JSR 0 dB ----------------
seq = ["normal", "ssb", "pdcch", "dmrs", "broadband", "normal"]
SEG = 60
enc = DeltaEncoder(); raster = []; labels = []; t = 0
for a in seq:
    for _ in range(SEG):
        sp_ = (t % SSB_PERIOD == 0)
        x, y = slot(a, 0.0, sp_)
        s = enc.step(features(x, y, sp_))
        raster.append([s[f] for f in FEATS]); labels.append((a, region_rule(enc, sp_))); t += 1
raster = np.array(raster)
spikes = np.abs(raster).sum(1)
print("total spikes in timeline:", int(spikes.sum()), "over", len(raster), "slots")
for i, a in enumerate(seq):
    seg = slice(i * SEG, (i + 1) * SEG)
    rules = [l[1] for l in labels[seg]]
    print(f"segment {i} {a:9s}: spikes={int(spikes[seg].sum())}, rule outputs={ {r: rules.count(r) for r in sorted(set(rules))} }")

# ---------------- (b) naming accuracy vs JSR ----------------
JSRS, TR = [-20, -15, -10, -5, 0, 5, 10], 400
res = {}
for a in ["ssb", "pdcch", "dmrs", "broadband"]:
    acc = []
    for j in JSRS:
        ok = 0
        for _ in range(TR):
            enc = DeltaEncoder(); x, y = slot(a, j, True); enc.step(features(x, y, True))
            ok += region_rule(enc, True) == a
        acc.append(ok / TR)
    res[a] = acc
fa, NFA = 0, 4000
for i in range(NFA):
    enc = DeltaEncoder(); sp_ = (i % 2 == 0)
    x, y = slot("normal", 0, sp_); enc.step(features(x, y, sp_))
    fa += region_rule(enc, sp_) != "normal"
res.update(false_alarm=fa / NFA, JSRS=JSRS, trials=TR, NFA=NFA, seed=SEED)
OUT = Path(__file__).resolve().parent
json.dump(res, open(OUT / "prelim_results.json", "w"), indent=1)
print("correct-naming rate per JSR", JSRS)
for a in ["ssb", "pdcch", "dmrs", "broadband"]:
    print(f"  {a:9s}", [round(v, 3) for v in res[a]])
print("false-alarm rate on clean slots:", res["false_alarm"], f"({fa}/{NFA})")

# ---------------- figure ----------------
def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.85, 3.0), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
seg_lab = ["Normal", "SSB jam", "PDCCH", "DMRS", "Broadband", "Normal"]
rows = ["SSB power", "CORESET power", "Data-DMRS power", "PDCCH-DMRS pilot err.", "Data-DMRS pilot err."]
for i, lab in enumerate(seg_lab):
    if i % 2: a1.axvspan(i * SEG, (i + 1) * SEG, color="#EFEFEF", lw=0, zorder=0)
    a1.text(i * SEG + SEG / 2, 5.05, lab, ha="center", va="bottom", fontsize=7)
for r in range(5):
    up = np.where(raster[:, r] > 0)[0]; dn = np.where(raster[:, r] < 0)[0]
    a1.plot(up, np.full(len(up), 4 - r), "|", color="#1F4E9C", ms=6, mew=1.0)
    a1.plot(dn, np.full(len(dn), 4 - r - 0.25), "|", color="#8C8C8C", ms=4, mew=0.8)
h1, = a1.plot([], [], "|", color="#1F4E9C", ms=6, mew=1.0, label="UP spike (feature rose one step)")
h2, = a1.plot([], [], "|", color="#8C8C8C", ms=4, mew=0.8, label="DOWN spike (feature fell one step)")
a1.set_yticks(range(5)); a1.set_yticklabels(rows[::-1]); a1.set_ylim(-0.6, 5.6); a1.set_xlim(0, len(raster))
a1.set_xlabel("Slot (1 ms each), JSR 0 dB")
a1.set_title("Quiet when normal; each attack spikes its region", loc="left")
style = {"ssb": ("SSB", "#1F4E9C", "o"), "pdcch": ("PDCCH", "#C4691C", "s"),
         "dmrs": ("Data-DMRS", "#2E8B57", "^"), "broadband": ("Broadband", "#6B6B6B", "D")}
J = np.array(JSRS)
for k, (lab, c, mk) in style.items():
    p = np.array(res[k]); lo, hi = wilson(p, TR)
    a2.errorbar(J, p * 100, yerr=[(p - lo) * 100, (hi - p) * 100], color=c, marker=mk, ms=3.5, lw=1.1, capsize=1.5, label=lab)
a2.set_xlabel("Jammer-to-signal ratio (dB)"); a2.set_ylabel("Attack named correctly (%)")
a2.set_ylim(0, 104); a2.set_xticks(J)
a2.set_title("Rule names attacks from 0 dB", loc="left")
a2.legend(loc="lower right", frameon=False, fontsize=7)
fig.legend(handles=[h1, h2], loc="outside lower left", ncols=2, frameon=False, fontsize=7)
fig.savefig(OUT / "prelim_region_spikes.png", dpi=300, bbox_inches="tight")
print("saved prelim_region_spikes.png and prelim_results.json")
