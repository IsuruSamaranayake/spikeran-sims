# SPIKE-RAN simulations

Small, reproducible simulations for **SPIKE-RAN**, a research project on detecting smart 5G jamming with low-power neuromorphic hardware. SPIKE-RAN is a "Sentinel" that sits next to a 5G radio. It watches the few parts of the signal that smart jammers attack (SSB, PDCCH and DM-RS), turns changes into spikes, names the attack, and writes an evidence record that an AI agent's claims are checked against.

**▶ Live demos (run in your browser):** [final design vs older designs](https://isurusamaranayake.github.io/spikeran-sims/05_live_final_design/) · [toy 1: the whole pipeline](https://isurusamaranayake.github.io/spikeran-sims/02_toy1_live_simulator/)

> **Please read this first.** Everything here is a simplified simulation with hand-chosen settings. It shows that the *logic* of the design works end to end and helps explain the ideas. It does **not** use real radio signals, real synchronisation, a trained SNN or neuromorphic hardware, and its numbers are **not** results to quote. The real system is meant to be measured on a cabled O-RAN testbed.

## Contents

| Folder | What it is | Main question |
| --- | --- | --- |
| [`01_prelim_region_spikes`](01_prelim_region_spikes) | Preliminary simulation of a simplified 5G resource grid | Do region spikes stay quiet on clean slots, and can a fixed region rule name the attack? |
| [`02_toy1_live_simulator`](02_toy1_live_simulator) | Interactive browser simulator of the whole pipeline, plus a headless sweep | Does the full pipeline (spikes → anomaly pool → LIF stage → region rule → evidence → validator) fit together? |
| [`03_toy2_ssb_margin`](03_toy2_ssb_margin) | Weak SSB jamming: schedule-clocked neurons and the detection margin | Can the Sentinel warn *before* damage, and does one setting work for every SSB period? |
| [`04_fair_comparison`](04_fair_comparison) | One-change-at-a-time comparison at equal false alarms | Which design choice really helps against weak SSB jamming? |
| [`05_live_final_design`](05_live_final_design) | Live page: the final design against older designs on the same signal | How do the designs compare as you change jammer strength and the cell's SSB period? |

## Quick start

```bash
pip install -r requirements.txt            # numpy, pandas, matplotlib
python 01_prelim_region_spikes/prelim_sim.py
node   02_toy1_live_simulator/toy1_sweep.js && python 02_toy1_live_simulator/toy1_plot.py
python 03_toy2_ssb_margin/toy2_ssb_margin.py
python 04_fair_comparison/fair_comparison.py
```

The two live pages run online (links above), or open `02_toy1_live_simulator/index.html` or `05_live_final_design/index.html` in any web browser. They need no installation. `node 05_live_final_design/check_live.js` reruns the final-design page's own code without a browser.

Each script writes its figures and tables next to itself. All runs use fixed random seeds, so they give the same numbers every time. The whole set runs in about 20 seconds on a laptop. Tested with Python 3.13, NumPy 2.5, pandas 3.0, Matplotlib 3.11 and Node 22.

## The idea in 30 seconds

```
USRP capture → sync + grid (Pi 5) → region features → UP/DOWN spikes
            → anomaly pool ──(only if something changed)──→ SNN: attack type or "unknown"
            → region rule (which regions changed, when) → evidence record → validator checks the AI agent
```

A smart jammer is weak overall but strong exactly where 5G has no redundancy: synchronisation (SSB), control (PDCCH) and pilots (DM-RS). The 3GPP standard fixes where those regions sit, so "region X changed at slot Y" is a physical fact. That fact checks both the detector and the AI agent.

---

## 01 · Preliminary simulation: region spikes and the region rule

**Setup.** One cell, 10 MHz at 15 kHz subcarrier spacing (624 subcarriers, 14 symbols per 1 ms slot), QPSK, flat Rayleigh fading, 20 dB SNR, perfect sync. The jammer adds noise only on the targeted resource elements. Five region features are delta-encoded into spikes, and a fixed rule names the attack from which regions changed.

![Region spikes over a timeline of normal and jammed slots](01_prelim_region_spikes/prelim_region_spikes.png)

**Results** (400 trials per point; 4,000 clean slots for false alarms):

| Attack | −10 dB | −5 dB | 0 dB | +10 dB |
| --- | --- | --- | --- | --- |
| SSB | 67% | 82% | 94% | 100% |
| PDCCH | 54% | 77% | 93% | 99% |
| DM-RS (data) | 45% | 74% | 83% | 99% |
| Broadband | 86% | 88% | 84% | 80% |

False alarms on clean slots: **0.5%** (21 of 4,000).

**What it shows.** Clean slots stay almost silent, and the region rule alone already names smart jamming well at 0 dB and above. That makes the rule a strong baseline that a trained SNN must beat on real signals. **Not shown:** sync loss, frequency-selective channels, multiple cells, an SNN.

---

## 02 · Toy 1: the whole pipeline, live

**What it is.** A browser simulator ([`index.html`](02_toy1_live_simulator/index.html)) that runs the full pipeline slot by slot. You pick an attack and its strength and watch the grid, the region spikes, the anomaly pool, four leaky (LIF) neurons with hand-set weights, the region rule, the evidence record and an agent whose claims are sometimes made up. [`toy1_sweep.js`](02_toy1_live_simulator/toy1_sweep.js) runs the same code without a browser over six jammer strengths (5,200 slots each, an "auto tour" of all conditions).

![Toy 1: share of slots named correctly vs jammer strength](02_toy1_live_simulator/toy1_detection_vs_jsr.png)

**Results** (share of slots named correctly by the toy LIF stage; full table in [`toy1_results.csv`](02_toy1_live_simulator/toy1_results.csv)):

| Condition | −15 dB | −10 dB | −5 dB | 0 dB |
| --- | --- | --- | --- | --- |
| SSB jamming | 0% | 0% | 84% | 100% |
| PDCCH jamming | 2% | 95% | 100% | 100% |
| DM-RS jamming | 2% | 92% | 95% | 95% |
| Broadband jamming | 0% | 1% | 74% | 98% |
| Benign tone (should be reported "Broadband") | 0% | 0% | 96% | 100% |
| Clean channel (should stay Normal) | 97% | 90% | 98% | 98% |

**What it shows**
- Each smart jammer changes only its own region, so the region pattern names it.
- Pilot errors react strongly, so PDCCH and DM-RS attacks stay visible down to −10 dB. SSB and broadband jamming fade first.
- The LIF stage runs only when the anomaly pool wakes it. At 0 dB it did about 15% of the work of a model that runs every slot. That is a count of work, not energy.
- At 0 dB the validator caught 638 of 977 made-up agent claims. The rest named a region that really changed, so they were true.
- A harmless tone looks like broadband jamming: intent cannot be read from the signal alone.
- At −10 dB the clean channel drops to 90%, because some alarms carry on just after an attack while baselines settle.

---

## 03 · Toy 2: detect before damage, for any SSB period

**Two ideas tested on weak SSB jamming.**
1. **Detection margin:** the jammer strength where users start failing (damage) minus the strength where the Sentinel reliably detects. A positive margin means an early warning.
2. **Schedule-clocked neurons:** a neuron's leak advances once per *scheduled SSB occurrence*, not per slot, so evidence is not forgotten between sparse SSB bursts.

Every detector's threshold is set once at a 20 ms SSB period for 5% false alarms per 5-burst window.

![Toy 2: detection vs JSR with damage curve; false alarms vs SSB period](03_toy2_ssb_margin/toy2_ssb_margin.png)

**Margin** (damage = at least 10% MIB decoding failure, at −2 dB in this toy):

| Detector | 90% detection at | Margin |
| --- | --- | --- |
| Schedule-clocked LIF | −10 dB | 8 dB |
| Slot-clocked LIF | −10 dB | 8 dB |
| Per-SSB CUSUM (non-spiking) | −11 dB | 9 dB |

**False alarms when the cell's SSB period changes** (thresholds not re-tuned; full table in [`toy2_period_invariance.csv`](03_toy2_ssb_margin/toy2_period_invariance.csv)):

| SSB period | 5 ms | 20 ms | 160 ms |
| --- | --- | --- | --- |
| Schedule-clocked LIF | 4.8% | 5.0% | 4.7% |
| Slot-clocked LIF tuned for 20 ms | 22.1% | 5.0% | 0.2% |
| Per-SSB CUSUM | 5.0% | 4.4% | 4.9% |

**What it shows.** In the toy, all detectors warn about 8 dB before damage. The schedule-clocked neuron's real value is that one setting keeps false alarms at about 5% for any SSB period. A slot-clocked neuron gives too many alarms in fast cells and too few in slow ones.

---

## 04 · Fair comparison: what really helps?

Same signals, same 20 ms SSB period, exactly 5% false alarms for every set-up. Each row changes one thing.

![Fair comparison of six set-ups at equal false alarms](04_fair_comparison/fair_comparison.png)

| # | Set-up | Max delay | −10 dB | −12 dB | −15 dB | 90% reached at |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Toy-1 style: 1 burst, 3σ spikes | 20 ms | 23% | 10% | 6% | −6 dB |
| 2 | 1 burst, 2σ spikes | 20 ms | 63% | 34% | 15% | −8 dB |
| 3 | 5 bursts, 2σ spikes, no memory | 100 ms | 93% | 57% | 20% | −10 dB |
| 4 | 5 bursts, 3σ spikes, schedule-clocked | 100 ms | 68% | 30% | 11% | −8 dB |
| 5 | 5 bursts, 2σ spikes, schedule-clocked | 100 ms | 95% | 63% | 24% | −10 dB |
| 6 | 5 bursts, CUSUM baseline (non-spiking) | 100 ms | 100% | 89% | 36% | −11 dB |

**Lessons**
- **Spike sensitivity matters most:** 3σ → 2σ adds 40 points at −10 dB (row 1 → 2).
- **Collecting evidence over bursts matters next:** 1 → 5 bursts adds 30 points (row 2 → 3), at the cost of up to 100 ms of delay. The SSB itself only comes every 20 ms, and 100 ms is still about 150 times faster than a 15 s KPI window.
- **Schedule-clocked memory adds a little:** +2 points at −10 dB, +6 at −12 dB (row 3 → 5). Its main value is stability across SSB periods (toy 2).
- **A simple CUSUM is about 1 dB more sensitive** than the spiking detectors, because it uses the size of each change, not just yes or no. So the SNN's case is energy at comparable accuracy. Graded spikes, which Akida supports as 1–4-bit events, may close the gap.

---

## 05 · Final design, live

**[▶ Open the live page](https://isurusamaranayake.github.io/spikeran-sims/05_live_final_design/)** ([`index.html`](05_live_final_design/index.html)). Four detectors watch weak SSB jamming on exactly the same signal, with live score traces, a scoreboard and a detection-margin meter. **The final design (orange) is the proposed one;** the other three are comparisons: the earlier toy 1, a normal spiking detector tuned for one SSB period, and CUSUM, the classic cumulative-sum test used as an honest non-spiking baseline. You set the jammer strength and the cell's SSB period. Every detector's threshold is fixed once at 20 ms for 5% false alarms. [`check_live.js`](05_live_final_design/check_live.js) reruns the page's own code without a browser; its full output is in [`check_results.txt`](05_live_final_design/check_results.txt).

**At −10 dB** (4,000 rounds per period; caught attacks / false alarms):

| Detector | 5 ms | 20 ms | 160 ms | 90% detection at | Margin before damage |
| --- | --- | --- | --- | --- | --- |
| Toy 1 (old): 1 burst, 3σ spikes | 23% / 5% | 23% / 5% | 23% / 2% | −6 dB | 4 dB |
| Slot-clocked, τ tuned for 20 ms | 97% / **17%** | 95% / 5% | **48%** / 0.3% | −10 dB at 20 ms | 8 dB at 20 ms |
| **Final design (schedule-clocked)** | **95% / 5%** | **95% / 5%** | **95% / 5%** | −10 dB | 8 dB |
| CUSUM baseline (non-spiking) | 100% / 5% | 100% / 5% | 100% / 5% | −11 dB | 9 dB |

**What it shows.** The final design keeps the same detection and the same 5% false alarms for every SSB period, while a detector tuned for one period raises too many alarms in fast cells and misses half the attacks in slow ones. It catches weak SSB jamming about 8 dB before users start failing, against 4 dB for the toy-1 design. CUSUM remains about 1 dB more sensitive, so the spiking design's case is energy at comparable accuracy.

---

## How the experiments compare

Each experiment uses its own simplified settings, so numbers **cannot** be compared across folders. Folders 04 and 05 share one model and are like-for-like comparisons.

| | 01 Prelim | 02 Toy 1 | 03 Toy 2 | 04 Fair comparison | 05 Final design, live |
| --- | --- | --- | --- | --- | --- |
| Signal model | Resource-element grid, QPSK, Rayleigh fading | Per-region features, hand-set noise | SSB features only | Same as toy 2 | Same as toy 2 |
| Detector | Region rule | Toy LIF stage + region rule | LIF (two clockings) + CUSUM | Six set-ups | Toy 1 style, tuned slot-clocked, final design, CUSUM |
| Attacks | SSB, PDCCH, DM-RS, broadband | Those four + benign tone | SSB | SSB | SSB |
| Key finding | Clean slots silent (0.5% false alarms); rule names attacks at ≥ 0 dB | Pipeline works end to end; weak SSB and broadband jamming are missed | About 8 dB early-warning margin; schedule clocking holds 5% false alarms for any SSB period | Sensitivity and waiting matter most; CUSUM is about 1 dB better | Final design holds about 95% detection and 5% false alarms at every SSB period |
| Design part tested | Region encoding and region rule | Full pipeline and agent validator | Detection margin and schedule-clocked neurons | Spiking detectors vs a CUSUM baseline | The final design against older designs |

## What none of this shows

- Real I/Q samples, real synchronisation, fading, traffic load or neighbour cells
- A trained SNN, the BrainChip Akida chip, Loihi 2, or any energy figure
- Adaptive jammers that learn to avoid the detector, or uplink attacks
- Detection rates or margins you could quote: all noise levels, jammer effects, weights and the damage curve are hand-chosen

Jamming over the air is illegal in most countries. Real experiments must use cabled or shielded set-ups.

## Licence

MIT. See [LICENSE](LICENSE).
