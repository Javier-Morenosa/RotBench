#!/usr/bin/env python3
"""Generate methodology figure for RotBench paper (SVG + PDF).
Landscape 2:1 ratio, fits ACL column. Clean vector style.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

fig, ax = plt.subplots(figsize=(7.0, 3.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)
ax.axis('off')
ax.set_aspect('equal')

# Colors (soft, publication-safe)
C_INPUT = '#E3F2FD'      # light blue
C_GRID = '#E8F5E9'       # light green
C_VOTE = '#FFF3E0'       # light orange
C_OUTPUT = '#F3E5F5'     # light purple
C_BORDER = '#424242'
C_ARROW = '#616161'
C_TEXT = '#212121'
C_ACCENT = '#1565C0'     # blue accent

def box(x, y, w, h, label, sublabel, color, text_color=C_TEXT):
    """Rounded box with label and sublabel."""
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.8,rounding_size=1.5",
                          facecolor=color, edgecolor=C_BORDER,
                          linewidth=1.2, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.62, label, ha='center', va='center',
            fontsize=11, fontweight='bold', color=text_color, zorder=3)
    ax.text(x + w/2, y + h*0.28, sublabel, ha='center', va='center',
            fontsize=8, color='#555555', zorder=3)
    return (x + w/2, y + h/2)  # center for arrows

def arrow(x1, y1, x2, y2, label='', color=C_ARROW):
    """Arrow with optional label above."""
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle='->,head_width=3,head_length=4',
                          color=color, linewidth=1.5, zorder=1)
    ax.add_patch(arr)
    if label:
        # Center label in the gap between boxes, well above arrow
        ax.text((x1+x2)/2, (y1+y2)/2 + 4.5, label,
                ha='center', va='bottom', fontsize=7.5, color=color,
                fontweight='bold', zorder=3)

# Title
ax.text(50, 47, 'Rotation identification: from direct estimation to grid decision',
        ha='center', va='center', fontsize=12, fontweight='bold', color=C_TEXT)

# Stage 1: Direct (left)
c1 = box(4, 28, 18, 12, 'Direct', '30.5–59.3% acc.', C_INPUT)
ax.text(13, 25, '"What is θ?"', ha='center', fontsize=9, style='italic', color='#666666')
# Small rotated square icon
sq = Rectangle((10, 15), 5, 5, angle=30, facecolor='#BBDEFB', edgecolor=C_BORDER, linewidth=0.8)
ax.add_patch(sq)
ax.text(17.5, 17.5, '?', ha='center', va='center', fontsize=14, fontweight='bold', color=C_ACCENT)

# Arrow 1→2
arrow(24, 34, 28, 34, 'reframe')

# Stage 2: Grid (center-left)
c2 = box(31, 28, 22, 12, 'Grid 2×2', '55.2–97.6% acc.', C_GRID)
# Mini grid icon
for i in range(2):
    for j in range(2):
        gx, gy = 36 + j*5, 16 + i*5
        gsq = Rectangle((gx, gy), 4, 4, facecolor='#C8E6C9', edgecolor=C_BORDER, linewidth=0.6)
        ax.add_patch(gsq)
        # Correct A/B/C/D layout: A=top-left, B=top-right, C=bottom-left, D=bottom-right
        # In matplotlib y grows upward, so row 0 (top) = i=1, row 1 (bottom) = i=0
        letter = ['C','D','A','B'][i*2+j]
        ax.text(gx+2, gy+2, letter, ha='center', va='center',
                fontsize=7, fontweight='bold', color='#2E7D32')
ax.text(42, 14, '"Which is upright?"', ha='center', fontsize=9, style='italic', color='#666666')

# Arrow 2→3
arrow(55, 34, 58, 34, 'permute')

# Stage 3: Voting (center-right)
c3 = box(61, 28, 16, 12, 'Voting', 'k=4 perms.', C_VOTE)
# Permutation arrows icon
for i, angle in enumerate([0, 90, 180, 270]):
    rad = np.radians(angle)
    px, py = 66 + 4*np.cos(rad), 18 + 4*np.sin(rad)
    ax.plot(px, py, 'o', markersize=5, color='#FFB74D', markeredgecolor=C_BORDER, markeredgewidth=0.6)
ax.text(69, 14, 'debias', ha='center', fontsize=9, style='italic', color='#666666')

# Arrow 3→4
arrow(79, 34, 82, 34, 'majority')

# Stage 4: Output (right)
c4 = box(85, 28, 12, 12, 'θ̂', '66.5% acc.', C_OUTPUT)
ax.text(91, 24, '4-perm. ensemble', ha='center', fontsize=7, color='#666666')

# Bottom annotation: bias callout (more spacing)
ax.annotate('D-bias exposed', xy=(69, 27), xytext=(69, 8),
            fontsize=9, color='#C62828', ha='center',
            arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.2, linestyle='--'))
ax.text(69, 5, 'Qwen picks D in 67.0% of grid queries', ha='center', fontsize=8, color='#C62828')

plt.tight_layout()
import os
OUT_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
plt.savefig(os.path.join(OUT_DIR, 'methodology.pdf'),
            bbox_inches='tight', dpi=300, facecolor='white')
