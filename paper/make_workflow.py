"""Fig. 1 of the paper: workflow of the proposed method.   python3 make_workflow.py  -> figures/workflow.pdf / .png (+ docs/assets/workflow.png)"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

H = os.path.dirname(os.path.abspath(__file__))
INK, INK2, SURF = '#0b0b0b', '#52514e', '#ffffff'
BLUE, BLUE_L = '#2a78d6', '#e8f0fb'
RED, RED_L = '#b3261e', '#fbeceb'
GREY, GREY_L = '#8a8984', '#f1f0ec'
fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=300)
ax.set_xlim(0, 16.4); ax.set_ylim(0, 8.6); ax.axis('off')
FS = 5.5


def box(x, y, w, h, text, fc, ec, fs=FS, bold=False, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.14', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', linespacing=1.3)


def arrow(p, q, color=INK2, rad=0.0, lw=0.9, style='-|>'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, lw=lw, color=color, connectionstyle='arc3,rad=%s' % rad, shrinkA=0, shrinkB=0))


# inputs
ax.text(1.5, 8.2, 'Inputs', fontsize=6.6, fontweight='bold', color=INK2, ha='center')
box(0.05, 6.0, 2.95, 1.7, 'Unlabelled scenario pool\n$\\mathcal{P}$: 4,314 scenarios,\nframe cost $F_s$ each', GREY_L, GREY)
box(0.05, 3.7, 2.95, 1.85, 'ISO 34504 tags give the\nScenario Condition\nComposition (SCC) $c(s)$:\nrisk obj. | behaviour | junction', GREY_L, GREY)
box(0.05, 1.5, 2.95, 1.85, 'Frame budgets\n$B_1<B_2<B_3$ = 10, 20, 30 %\nof all frames; whole scenarios,\n$\\sum F_s\\leq B$', GREY_L, GREY)
# stage 1
ax.add_patch(FancyBboxPatch((3.5, 1.2), 4.6, 7.0, boxstyle='round,pad=0.02,rounding_size=0.2', fc=BLUE_L, ec=BLUE, lw=1.1))
ax.text(5.8, 7.8, 'Stage 1: SCC initialisation', fontsize=6.6, fontweight='bold', color=BLUE, ha='center')
ax.text(5.8, 7.4, 'no model, no label', fontsize=5.4, color=INK2, ha='center')
box(3.7, 5.25, 4.2, 1.85, 'Water-filling over compositions:\nadd a random scenario of the\ncomposition with the fewest selected\nframes, until $B_1$ is used', SURF, BLUE)
box(3.7, 3.8, 4.2, 1.0, '$\\mathcal{S}_1$: first 10 % of the frames,\nevery composition represented', SURF, BLUE, bold=True)
box(3.7, 1.45, 4.2, 1.95, 'Train $\\theta_1$ from the pretrained\nencoder (V-JEPA 2.1 ViT-B/16\n+ LoRA, 7,500 updates)\non $\\mathcal{S}_1$', SURF, BLUE)
arrow((5.8, 5.25), (5.8, 4.8)); arrow((5.8, 3.8), (5.8, 3.4))
# stage 2
ax.add_patch(FancyBboxPatch((8.6, 1.2), 7.7, 7.0, boxstyle='round,pad=0.02,rounding_size=0.2', fc=RED_L, ec=RED, lw=1.1))
ax.text(12.45, 7.8, 'Stage 2: evaluation-guided acquisition (r = 2, 3)', fontsize=6.4, fontweight='bold', color=RED, ha='center')
ax.text(12.45, 7.4, 'uses the model of the previous round and the validation maps', fontsize=5.4, color=INK2, ha='center')
box(8.8, 5.0, 3.55, 2.1, '1  Evaluate $\\theta_{r-1}$ on the\nvalidation maps, per\ncomposition: Risk-IoU $R_c$', SURF, RED)
box(12.55, 5.0, 3.55, 2.1, '2  Weakness per composition\n$w_c=1-R_c$, shrunk to the\nrisk-object type mean', SURF, RED)
box(12.55, 2.7, 3.55, 2.1, '3  Weighted water-filling:\ncomposition with min $f_c/w_c$,\nkeep $\\mathcal{S}_{r-1}$, add up to $B_r$', SURF, RED)
box(8.8, 2.7, 3.55, 2.1, '4  ContinueTrain $\\theta_r$ from\n$\\theta_{r-1}$ on $\\mathcal{S}_r$: fresh\noptimiser, 7,500 updates', SURF, RED)
arrow((12.35, 6.05), (12.55, 6.05)); arrow((14.3, 5.0), (14.3, 4.8)); arrow((12.55, 3.75), (12.35, 3.75))
arrow((10.575, 4.8), (10.575, 5.0), color=RED, lw=1.1)
ax.text(10.75, 4.9, 'next round', fontsize=5, color=RED, ha='left', va='center')
box(12.55, 1.4, 3.55, 0.95, '$\\mathcal{S}_r$: 20 %, then 30 %', SURF, RED, bold=True)
arrow((14.3, 2.7), (14.3, 2.35))
# links
arrow((3.0, 6.85), (3.7, 6.3)); arrow((3.0, 4.6), (3.7, 5.7)); arrow((3.0, 2.4), (3.7, 5.2))
arrow((7.9, 2.5), (8.8, 3.3), color=BLUE, lw=1.1)
ax.text(8.35, 2.55, '$\\theta_1$', fontsize=6, color=BLUE, ha='center')
# output
box(3.5, 0.05, 12.8, 0.95, 'Output: model $\\theta_3$ and the 30 % set $\\mathcal{S}_3$. Labels are needed only for the selected scenarios;\nvalidation labels evaluate the model, never train it.', SURF, GREY, fs=5.3)
fig.savefig(os.path.join(H, 'figures', 'workflow.pdf'), bbox_inches='tight', pad_inches=0.04)
fig.savefig(os.path.join(H, 'figures', 'workflow.png'), bbox_inches='tight', pad_inches=0.04)
os.makedirs(os.path.join(H, '..', 'docs', 'assets'), exist_ok=True)
fig.savefig(os.path.join(H, '..', 'docs', 'assets', 'workflow.png'), bbox_inches='tight', pad_inches=0.04, dpi=200)
print('workflow written')
