"""Figure 1: conceptual system model (publication quality)."""
import sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
out = sys.argv[1] if len(sys.argv) > 1 else "fig1_architecture.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
INK, INK2, BLUE = "#1a1a19", "#52514e", "#2a78d6"
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300); ax.set_xlim(0, 100); ax.set_ylim(1.0, 50.0); ax.axis("off")
def box(x, y, w, h, title, body, fc, ec="#6b6a65", tfs=7.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4", fc=fc, ec=ec, lw=1.0, zorder=2))
    ax.text(x + w/2, y + h - 2.3, title, ha="center", va="top", fontsize=tfs, weight="bold", color=INK, zorder=3)
    ax.text(x + w/2, y + h/2 - 2.2, body, ha="center", va="center", fontsize=7.2, color=INK, zorder=3, linespacing=1.35)
def arrow(p, q, lab=None, off=(0, 1.6), ls="-", col=INK2, fs=7.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=col, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=2, shrinkB=2))
    if lab: ax.text((p[0]+q[0])/2 + off[0], (p[1]+q[1])/2 + off[1], lab, ha="center", va="bottom", fontsize=fs, color=col)
# trust boundary
ax.add_patch(FancyBboxPatch((39.6, 3.2), 43.9, 27.0, boxstyle="round,pad=0.3,rounding_size=2", fc="#f3f8fd", ec=BLUE, lw=1.1, ls=(0, (5, 3)), zorder=0))
ax.text(61.55, 4.6, "Trusted boundary: recovered CSI $\\hat h$ stays inside", fontsize=7.0, color=BLUE, style="italic", ha="center", va="bottom")
box(1.0, 12.5, 16.0, 14.0, "Transmitter", "applies keyed\n$T_k = g_k\\,U_k$", "#efeee9")
box(19.8, 12.5, 16.0, 14.0, "Channel", "person in room\n$h(t,f)\\in\\mathbb{C}^3$", "#efeee9")
box(44.0, 36.0, 21.0, 13.0, "Eavesdropper (no key)", "observes $\\tilde h$ and BFI($\\tilde h$)\ninfers identity, activity", "#fbe9e9", ec="#c25b5b")
box(41.3, 12.5, 18.8, 14.0, "Authorised receiver", "holds key $k$\n$\\hat h = U_k^{H}\\tilde h\\,/\\,g_k$", "#e3effb", ec=BLUE, tfs=6.3)
box(63.0, 12.5, 18.8, 14.0, "Encoder $E$", "purpose-limiting\n$z=\\tanh(E(\\hat h))+\\sigma_z\\varepsilon$", "#e3effb", ec=BLUE)
box(85.6, 12.5, 13.6, 14.0, "Application", "insider\nreceives $z$ only", "#fbf1dc", ec="#b8862b")
arrow((17.0, 19.5), (19.8, 19.5))
arrow((35.8, 22.5), (46.0, 36.3), rad=-0.12)
ax.text(37.8, 30.5, "$\\tilde h = g_k U_k h$", fontsize=7.6, color=INK2, ha="right")
arrow((35.8, 19.5), (41.3, 19.5))
arrow((60.1, 19.5), (63.0, 19.5))
arrow((81.8, 19.5), (85.6, 19.5))
ax.text(61.55, 20.6, "$\\hat h$", fontsize=7.6, color=INK2, ha="center")
ax.text(83.7, 20.6, "$z$", fontsize=7.6, color=INK2, ha="center")
ax.add_patch(FancyArrowPatch((9.0, 12.3), (50.7, 12.3), arrowstyle="-|>", mutation_scale=10, lw=1.0, color=BLUE, ls=(0, (2, 2)),
                             connectionstyle="arc3,rad=0.22", zorder=1))
ax.text(18.0, 3.4, "shared session key $k$ (assumed)", fontsize=7.0, color=BLUE, ha="center")
ax.text(1.0, 47.0, "Protected attribute: identity\nConsented purpose: activity recognition", fontsize=7.2, color=INK2, va="top", linespacing=1.45)
plt.savefig(out, bbox_inches="tight", pad_inches=0.04, dpi=300); print("saved", out)
