import json, glob, os, sys, numpy as np, matplotlib
RES = sys.argv[1] if len(sys.argv) > 1 else "../results"; OUT = sys.argv[2] if len(sys.argv) > 2 else "../figures"; os.makedirs(OUT, exist_ok=True)
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R = {}
for f in glob.glob(os.path.join(RES, "*_*.json")):
    if "diagnostics" in f or "tables" in f: continue
    j = json.load(open(f))
    if "seed" in j and "job" in j: R[(j["seed"], j["job"])] = j
SEEDS = sorted({s for s, _ in R})
INK, INK2, GRID, BLUE, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#a3a29c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
# ---- Fig 2: adaptive best-attack identity per defence, per-seed points
rows = [("none", "No defence"), ("csi_rand", "CSI randomisation*"), ("irshield", "IRShield*"), ("beamdancer", "BeamDancer Rand50*"),
        ("dp_noise", "Gaussian noise, 10 dB SNR*"), ("dp_noise0", "Gaussian noise, 0 dB SNR*"), ("adv_pert", "Adversarial perturbation*"),
        ("keycloak_nospatial", "KeyMix w/o spatial mixing"), ("keycloak_white", "KeyMix, temporally white"),
        ("keycloak", "KeyMix (σ=0.3)"), ("keycloak_strong", "KeyMix (σ=0.5)")]
def vals(job):
    if job == "none":   # clean: static job, all seeds (static == adaptive on clean data)
        return [max(R[(s, "static")]["static_id"][a]["none"] for a in R[(s, "static")]["static_id"]) * 100 for s in SEEDS if (s, "static") in R]
    return [max(R[(s, job)]["adaptive_id"].values()) * 100 for s in SEEDS if (s, job) in R]
fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=300)
for i, (job, lab) in enumerate(rows[::-1]):
    v = vals(job); m = np.mean(v); col = BLUE if job in ("keycloak", "keycloak_strong") else GREY
    ax.barh(i, m, height=0.62, color=col, zorder=2)
    ax.scatter(v, [i] * len(v), s=14, color=INK, zorder=3, marker="o", linewidths=0)
    ax.text(max(v) + 1.5, i, f"{m:.1f}  (n={len(v)})", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows[::-1]], fontsize=8)
ax.axvline(100 * 145 / 1249, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
ax.text(100 * 145 / 1249 + 0.8, len(rows) - 0.35, "majority class 11.6%", fontsize=7, color=INK)
ax.set_xlim(0, 112); ax.set_xlabel("Identity accuracy of best adaptive attack (%)")
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.spines[["top", "right"]].set_visible(False)
pass  # title omitted: the caption carries it
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_adaptive_identity.png")); plt.close()
# ---- Fig 3: per-attack dumbbell clean -> KeyMix adaptive (mean over available seeds)
atts = ["WiWho-RF", "LSTM", "CNN", "BFId", "Ratio-CNN"]; names = ["WiWho-inspired RF", "LSTM (Yousefi-inspired)", "CNN (SenseFi-inspired)", "BFId-inspired (BFI)", "CSI-ratio CNN"]
clean = [np.mean([R[(s, "static")]["static_id"][a]["none"] * 100 for s in SEEDS if (s, "static") in R]) for a in atts]
kc = [np.mean([R[(s, "keycloak")]["adaptive_id"][a] * 100 for s in SEEDS if (s, "keycloak") in R]) for a in atts]
fig, ax = plt.subplots(figsize=(6.6, 2.7), dpi=300)
for i, (c, k) in enumerate(zip(clean, kc)):
    y = len(atts) - 1 - i
    ax.plot([k, c], [y, y], color=GREY, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter([c], [y], s=36, color=GREY, zorder=2); ax.scatter([k], [y], s=36, color=BLUE, zorder=3)
    ax.text(k, y - 0.42, f"{k:.1f}", ha="center", fontsize=7.5, color=INK); ax.text(c, y - 0.42, f"{c:.1f}", ha="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(len(atts))); ax.set_yticklabels(names[::-1], fontsize=8)
ax.axvline(100 * 145 / 1249, color=INK, lw=0.9, ls=(0, (3, 2))); ax.text(100*145/1249 - 0.8, -0.8, "majority 11.6%", fontsize=7, ha="right")
ax.set_xlim(0, 108); ax.set_ylim(-1.0, len(atts) - 0.4); ax.set_xlabel("Identity accuracy (%)")
ax.scatter([], [], color=GREY, s=30, label="No defence (clean)"); ax.scatter([], [], color=BLUE, s=30, label="KeyMix σ=0.3, adaptive attacker")
ax.legend(loc="lower right", fontsize=7.5, frameon=False, bbox_to_anchor=(1.0, 1.0), ncol=2)
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig3_keycloak_per_attack.png")); plt.close()
print("ok", [round(x,1) for x in clean], [round(x,1) for x in kc])
