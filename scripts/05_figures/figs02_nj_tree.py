#!/usr/bin/env python3
"""Build SheepID final Fig. S2 (FigS2_NJ_tree.png / .pdf):
  Circular 26-autosome neighbor-joining phylogram (1,289 sheep, 44 breeds; explicit --sheep 1-IBS):
  - Inner ring: unified G1-G12 group colors ('Regional/breeding groups (inner ring)')
  - Outer ring: distinct within-group breed shades ('Breed codes (outer ring)', larger readable Arial)
  - Scale bar '0.05 (1-IBS)' placed cleanly in the 3 o'clock wedge opening (ZERO overlap with branches)
  - NO white box covering branches, NO old 87.9% / British spelling.
"""
from __future__ import annotations

from collections import deque
import colorsys
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Bio import Phylo
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Wedge
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as U


def shade_hex(hex_col: str, idx: int, total: int) -> str:
    """Create distinct readable shades of a group's color for its member breeds."""
    if total <= 1:
        return hex_col
    r, g, b = to_rgb(hex_col)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    # Vary lightness and tiny hue shift deterministically across breeds in the group
    t = idx / max(total - 1, 1)
    l_new = float(np.clip(0.28 + 0.50 * t, 0.22, 0.80))
    s_new = float(np.clip(s * (0.78 + 0.30 * (1.0 - abs(2 * t - 1))), 0.35, 0.98))
    h_new = (h + (t - 0.5) * 0.055) % 1.0
    nr, ng, nb = colorsys.hls_to_rgb(h_new, l_new, s_new)
    return "#{:02X}{:02X}{:02X}".format(int(nr * 255), int(ng * 255), int(nb * 255))


def fast_midpoint_root(tree) -> None:
    """O(N) 2-pass tree diameter midpoint rooting for large Bio.Phylo NJ trees."""
    # Build undirected adjacency list with non-negative branch lengths
    adj: dict = {}
    def walk(clade, parent=None):
        adj.setdefault(clade, [])
        for ch in clade.clades:
            w = max(float(ch.branch_length or 0.0), 1e-7)
            adj.setdefault(ch, [])
            adj[clade].append((ch, w))
            adj[ch].append((clade, w))
            walk(ch, clade)
    walk(tree.root)

    def farthest(start):
        dist = {start: 0.0}
        prev = {start: None}
        q = deque([start])
        best_node, best_d = start, 0.0
        while q:
            u = q.popleft()
            du = dist[u]
            if du > best_d:
                best_d, best_node = du, u
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = du + w
                    prev[v] = u
                    q.append(v)
        return best_node, best_d, dist, prev

    first_tip = tree.get_terminals()[0]
    u, _, _, _ = farthest(first_tip)
    v, diam, dist_u, prev = farthest(u)
    half = diam / 2.0
    cur = v
    while prev[cur] is not None and dist_u[prev[cur]] > half:
        cur = prev[cur]
    # Root cleanly at clade `cur`
    tree.root_with_outgroup(cur)
    tree.ladderize(reverse=False)


def main() -> None:
    U.setup_rcparams()
    s1 = pd.read_csv(U.TBL_DIR / "Table_S1.tsv", sep="\t")
    s2 = pd.read_csv(U.TBL_DIR / "Table_S2.tsv", sep="\t")
    s2["Group_id"] = s2["Group"].str.replace("G", "", regex=False).astype(int)
    s2 = s2.sort_values(["Group_id", "Code"]).reset_index(drop=True)

    # Assign breed colors (group-harmonized distinct shades)
    breed_color: dict[str, str] = {}
    for g, grp_df in s2.groupby("Group_id", sort=True):
        codes = list(grp_df["Code"])
        for idx, c in enumerate(codes):
            breed_color[c] = shade_hex(U.GROUP_COLORS[int(g)], idx, len(codes))

    iid2grp = dict(zip(s1["IID"], s1["Group"].str.replace("G", "", regex=False).astype(int)))
    iid2code = dict(zip(s1["IID"], s1["Code"]))

    tree = Phylo.read(U.IN_DIR / "nj_26chr.nwk", "newick")
    fast_midpoint_root(tree)
    terms = tree.get_terminals()
    n_tips = len(terms)
    assert n_tips == 1289

    # Angular span: leave wide clean opening around 3 o'clock (angle 0 rad) from -12 deg to +16 deg
    theta_start = np.deg2rad(16.0)
    theta_end = np.deg2rad(348.0)
    tip_angles = np.linspace(theta_start, theta_end, n_tips)
    tip_angle_map = {t: ang for t, ang in zip(terms, tip_angles)}

    # Compute node radii (cumulative branch length from root) and angular positions (mean of children)
    node_r: dict = {}
    node_th: dict = {}
    node_col: dict = {}

    def assign_coords(clade, r_cur: float) -> tuple[float, str]:
        node_r[clade] = r_cur
        if clade.is_terminal():
            th = tip_angle_map[clade]
            node_th[clade] = th
            col = breed_color[iid2code[clade.name]]
            node_col[clade] = col
            return th, col
        chs_th, chs_col = [], []
        for ch in clade.clades:
            bl = max(float(ch.branch_length or 0.0), 0.0)
            cth, ccol = assign_coords(ch, r_cur + bl)
            chs_th.append(cth)
            chs_col.append(ccol)
        th = 0.5 * (min(chs_th) + max(chs_th))
        node_th[clade] = th
        # Color internal branch by clade color if all descendants share the same color, else neutral dark grey
        col = chs_col[0] if len(set(chs_col)) == 1 else "#8A8F98"
        node_col[clade] = col
        return th, col

    assign_coords(tree.root, 0.0)
    r_max = max(node_r[t] for t in terms)

    # Build radial & arc line segments
    segs, seg_cols, seg_lws = [], [], []
    def collect_segments(clade):
        if clade.is_terminal():
            return
        r_p = node_r[clade]
        ths = [node_th[ch] for ch in clade.clades]
        th_lo, th_hi = min(ths), max(ths)
        # Circular arc connecting children at parent radius r_p
        n_arc = max(3, int(np.ceil((th_hi - th_lo) * 45)))
        arc_th = np.linspace(th_lo, th_hi, n_arc)
        pts = np.column_stack([r_p * np.cos(arc_th), r_p * np.sin(arc_th)])
        for k in range(len(pts) - 1):
            segs.append([pts[k], pts[k + 1]])
            seg_cols.append(node_col[clade])
            seg_lws.append(0.32)
        # Radial branch to each child
        for ch in clade.clades:
            th_c = node_th[ch]
            r_c = node_r[ch]
            segs.append([[r_p * np.cos(th_c), r_p * np.sin(th_c)], [r_c * np.cos(th_c), r_c * np.sin(th_c)]])
            seg_cols.append(node_col[ch])
            seg_lws.append(0.34 if ch.is_terminal() else 0.38)
            collect_segments(ch)

    collect_segments(tree.root)

    # Canvas: 186 mm x 226 mm (generous top circular tree + clean large bottom legends)
    fig = plt.figure(figsize=(186.0 * U.MM_TO_IN, 226.0 * U.MM_TO_IN))
    ax = fig.add_axes([0.02, 0.195, 0.96, 0.785])
    ax.set_aspect("equal")
    ax.axis("off")

    lc = LineCollection(segs, colors=seg_cols, linewidths=seg_lws, zorder=2)
    ax.add_collection(lc)

    # Inner ring (G1-G12 unified colors) & outer ring (44 breed shades)
    r_in0, r_in1 = r_max * 1.035, r_max * 1.095
    r_out0, r_out1 = r_max * 1.112, r_max * 1.185
    d_deg = np.rad2deg(theta_end - theta_start) / n_tips

    # Compress contiguous identical-color wedges for super crisp fast PDF vector output!
    def draw_ring(r0: float, r1: float, color_seq: list[str]) -> None:
        i = 0
        while i < n_tips:
            j = i + 1
            while j < n_tips and color_seq[j] == color_seq[i]:
                j += 1
            a0 = np.rad2deg(tip_angles[i]) - 0.5 * d_deg
            a1 = np.rad2deg(tip_angles[j - 1]) + 0.5 * d_deg
            ax.add_patch(Wedge((0.0, 0.0), r1, a0, a1, width=r1 - r0, facecolor=color_seq[i], edgecolor="none", zorder=4))
            i = j

    in_cols = [U.GROUP_COLORS[iid2grp[t.name]] for t in terms]
    out_cols = [breed_color[iid2code[t.name]] for t in terms]
    draw_ring(r_in0, r_in1, in_cols)
    draw_ring(r_out0, r_out1, out_cols)

    # Clean scale bar '0.05 (1-IBS)' centered in the open 3 o'clock wedge (angle = +2 deg, completely clear!)
    sb_len = 0.05
    sb_x0 = r_max * 0.42
    sb_x1 = sb_x0 + sb_len
    sb_y = r_max * 0.025
    ax.plot([sb_x0, sb_x1], [sb_y, sb_y], color="#111111", lw=1.2, zorder=6)
    ax.plot([sb_x0, sb_x0], [sb_y - r_max * 0.014, sb_y + r_max * 0.014], color="#111111", lw=1.0, zorder=6)
    ax.plot([sb_x1, sb_x1], [sb_y - r_max * 0.014, sb_y + r_max * 0.014], color="#111111", lw=1.0, zorder=6)
    ax.text(0.5 * (sb_x0 + sb_x1), sb_y - r_max * 0.032, "0.05 (1\u2212IBS)", ha="center", va="top",
            fontsize=6.8, fontweight="bold", color="#111111", zorder=6)

    lim = r_out1 * 1.035
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    # Bottom Legend 1: Regional/breeding groups (inner ring)
    fig.text(0.50, 0.175, "Regional/breeding groups (inner ring)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
    g_handles = [Patch(facecolor=U.GROUP_COLORS[g], label=U.GROUP_NAMES[g]) for g in range(1, 13)]
    fig.legend(
        handles=g_handles, loc="upper center", bbox_to_anchor=(0.50, 0.171),
        ncol=4, frameon=False, fontsize=6.2, handlelength=1.1, handletextpad=0.35, columnspacing=0.95, labelspacing=0.28,
    )

    # Bottom Legend 2: Breed codes (outer ring) - enlarged readable Arial font
    fig.text(0.50, 0.088, "Breed codes (outer ring)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
    b_handles = [Patch(facecolor=breed_color[c], label=c) for c in s2["Code"]]
    fig.legend(
        handles=b_handles, loc="upper center", bbox_to_anchor=(0.50, 0.084),
        ncol=11, frameon=False, fontsize=6.2, handlelength=0.95, handletextpad=0.28, columnspacing=0.72, labelspacing=0.26,
    )

    outside = U.check_text_bounds(fig)
    print(f"Fig. S2 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S2 text outside canvas: {outside}"

    U.save_figure(fig, "FigS2_NJ_tree", dpi=600)
    plt.close(fig)
    print("Fig. S2 final complete!")


if __name__ == "__main__":
    main()
