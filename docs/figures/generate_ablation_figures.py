#!/usr/bin/env python3
"""Generate publication-quality figures for README_LIVOGS_4D_ABLATION.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.3,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "corgi1": "#1f77b4",
    "dance1": "#2ca02c",
    "bike1": "#ff7f0e",
    "bike2": "#d62728",
}


def load_selfcap_stats():
    scenes = ["corgi1", "dance1", "bike1", "bike2"]
    stats = {}
    for scene in scenes:
        root = Path(f"/synology/rajrup/FreeTimeGsVanilla/train_output/SelfCap/{scene}")
        ckpt = torch.load(root / "ckpts/ckpt_29999.pt", map_location="cuda:0", weights_only=False)
        sp = ckpt["splats"]
        means = sp["means"].float()
        vel = sp["velocities"].float()
        times = sp["times"].float().squeeze(-1)
        dur = sp["durations"].float().squeeze(-1).exp()
        base_opa = torch.sigmoid(sp["opacities"].float())
        cam = json.loads((root / "cameras_normalized.json").read_text())
        shift = float(cam.get("export_time_offset_frames", 0.0))

        def vis(f):
            t = (float(f) + shift) / 59.0
            to = torch.exp(-0.5 * ((t - times) / dur) ** 2)
            op = base_opa * to
            return op > 0.0039, means + vel * (t - times).unsqueeze(-1), op, t

        m0, x0, _, t0 = vis(0)
        m19, x19, _, t19 = vis(19)
        m29, x29, _, t29 = vis(29)
        m30, x30, _, t30 = vis(30)

        p0 = x0[m0]
        pmin = p0.min(0).values
        span = float((p0.max(0).values - pmin).max().item())

        gop20_any = torch.zeros_like(m0)
        for f in range(20):
            mf, _, _, _ = vis(f)
            gop20_any |= mf
        all60_any = gop20_any.clone()
        for f in range(20, 60):
            mf, _, _, _ = vis(f)
            all60_any |= mf

        both2930 = m29 & m30
        birth30 = (~m29) & m30
        n30 = float(m30.sum().item())
        churn = {}
        for J in [12, 13, 14, 15]:
            vsize = span / (2**J - 1)
            q29 = torch.round((x29[both2930] - pmin) / vsize).long()
            q30 = torch.round((x30[both2930] - pmin) / vsize).long()
            dv = (q30 - q29).abs().max(dim=-1).values
            churn[J] = {
                "same": 100.0 * (dv == 0).sum().item() / n30,
                "m1_4": 100.0 * ((dv >= 1) & (dv <= 4)).sum().item() / n30,
                "mgt4": 100.0 * (dv > 4).sum().item() / n30,
                "birth": 100.0 * birth30.sum().item() / n30,
            }

        both19 = m0 & m19
        dt19 = t19 - t0
        vsize14 = span / (2**14 - 1)
        x0_dec14 = torch.round((x0 - pmin) / vsize14) * vsize14 + pmin
        q19_gt14 = torch.round((x19[both19] - pmin) / vsize14).long()
        err_static14 = (x19[both19] - x0_dec14[both19]).abs().max(dim=-1).values / vsize14

        def quant_v(v, qv):
            return torch.sign(v) * torch.floor((v.abs() + 0.25 * qv) / qv) * qv

        vq002 = quant_v(vel[both19], 0.002)
        vq005 = quant_v(vel[both19], 0.005)
        q19_pred14 = torch.round((x0_dec14[both19] + vq002 * dt19 - pmin) / vsize14).long()
        naive_exact14 = 100.0 * ((q19_pred14 == q19_gt14).all(dim=-1)).float().mean().item()
        err_cont14 = (x19[both19] - (x0_dec14[both19] + vq002 * dt19)).abs().max(dim=-1).values / vsize14
        err_cont14_005 = (x19[both19] - (x0_dec14[both19] + vq005 * dt19)).abs().max(dim=-1).values / vsize14

        step = max(1, len(means) // 250000)
        stats[scene] = {
            "total": int(len(means)),
            "f0": int(m0.sum().item()),
            "gop20": int(gop20_any.sum().item()),
            "all60": int(all60_any.sum().item()),
            "span": span,
            "vsize14": vsize14,
            "churn": churn,
            "gop20_j14": {
                "static_le1": 100.0 * (err_static14 <= 1.0).float().mean().item(),
                "naive_grid_qv002": naive_exact14,
                "cont_qv005_le1": 100.0 * (err_cont14_005 <= 1.0).float().mean().item(),
                "cont_qv002_le1": 100.0 * (err_cont14 <= 1.0).float().mean().item(),
            },
            "times_sample": times[::step].detach().cpu().numpy(),
            "dur_frames_sample": (dur[::step] * 59.0).detach().cpu().numpy(),
            "vnorm_sample": vel[::step].norm(dim=-1).detach().cpu().numpy(),
        }
        del ckpt, sp
        torch.cuda.empty_cache()
    return stats


def make_fig1(stats):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
    fig.patch.set_facecolor("white")

    # ---- Panel A: Schematic of FreeTimeGS 4D primitive ----
    ax = axes[0, 0]
    t = np.linspace(0, 1, 400)
    mu_t = 0.48
    sigma_dyn = 0.11
    alpha_dyn = 0.88 * np.exp(-0.5 * ((t - mu_t) / sigma_dyn) ** 2)
    alpha_stat = 0.72 * np.exp(-0.5 * ((t - 0.50) / 1.45) ** 2)

    ax.fill_between(t, 0, alpha_stat, color="#93c5fd", alpha=0.22)
    ax.plot(t, alpha_stat, color="#2563eb", lw=2.2, ls="--", label=r"Static GS ($s \geq 1.0,\; \|\mathbf{v}\| \approx 0$)")
    ax.fill_between(t, 0, alpha_dyn, where=(alpha_dyn > 0.05), color="#fca5a5", alpha=0.35)
    ax.plot(t, alpha_dyn, color="#dc2626", lw=2.5, label=r"Dynamic GS ($\mu_t=0.48,\; s=6.5\text{f},\; \mathbf{v}\neq 0$)")
    ax.axhline(0.05, color="#64748b", ls=":", lw=1.2)
    ax.text(0.02, 0.075, "Visibility threshold (0.0039, visual scale)", fontsize=7.8, color="#475569")

    slice_ts = np.linspace(0.24, 0.72, 7)
    for st in slice_ts:
        val = 0.88 * np.exp(-0.5 * ((st - mu_t) / sigma_dyn) ** 2)
        ax.plot([st, st], [0, val], color="#991b1b", lw=0.9, alpha=0.55)
        ax.scatter([st], [val], color="#dc2626", s=18, zorder=5)

    ax.annotate(
        "", xy=(0.74, 0.94), xytext=(0.22, 0.94),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=2.0),
    )
    ax.text(
        0.50, 0.99,
        r"Linear motion: $\boldsymbol{\mu}(t) = \boldsymbol{\mu} + \mathbf{v}(t - \mu_t)$" "\n"
        r"Constant across lifetime: $q,\; \mathbf{s},\; \mathrm{SH}_0,\; \mathrm{SH}_N$ (34 / 38 floats)",
        ha="center", va="bottom", fontsize=8.3, color="#0f766e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#0d9488", lw=0.9),
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.27)
    ax.set_xlabel("Normalized Clip Time  $t \\in [0, 1]$  (Frames 0..59)")
    ax.set_ylabel(r"Effective Opacity  $\sigma(t) = \sigma_0 \exp(-\frac{1}{2}(\frac{t-\mu_t}{s})^2)$")
    ax.set_title("A. FreeTimeGS 4D Primitive & Per-Frame Slicing")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(alpha=0.25)

    # ---- Panel B: Duration distribution in frames ----
    ax = axes[0, 1]
    bins = np.logspace(np.log10(1.0), np.log10(600.0), 48)
    for sc, lbl in [("corgi1", "corgi1 (72% dur ≥ 60f)"), ("bike2", "bike2 (39% dur ≥ 60f)")]:
        d_raw = stats[sc]["dur_frames_sample"]
        d = d_raw[(d_raw >= 1.0) & (d_raw <= 600.0)]
        w_pct = np.ones_like(d) * 100.0 / len(d_raw)
        ax.hist(d, bins=bins, weights=w_pct, alpha=0.45, color=COLORS[sc], edgecolor="none", label=lbl)
        ax.hist(d, bins=bins, weights=w_pct, histtype="step", lw=1.6, color=COLORS[sc])
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.18)
    ax.axvline(60.0, color="#334155", ls="--", lw=1.3)
    ax.text(68.0, ymax * 0.96, "Full clip\n(60 frames)", fontsize=8.3, color="#334155", fontweight="bold")
    ax.text(1.8, ymax * 0.65, "Short-lived\ndynamic GS", fontsize=8.3, color="#b91c1c")
    ax.set_xscale("log")
    ax.set_xlabel("Temporal Duration  $59 \\cdot s$  (frames, log scale)")
    ax.set_ylabel("% of Checkpoint Gaussians")
    ax.set_title("B. Learned Temporal Lifespans (SelfCap Checkpoints)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # ---- Panel C: Velocity magnitude distribution ----
    ax = axes[1, 0]
    vbins = np.linspace(0.0, 0.30, 55)
    for sc in ["corgi1", "dance1", "bike1", "bike2"]:
        vn_raw = stats[sc]["vnorm_sample"]
        vn = vn_raw[vn_raw <= 0.30]
        frac_slow = 100.0 * (vn_raw < 0.05).mean()
        ax.hist(vn, bins=vbins, weights=np.ones_like(vn) * 100.0 / len(vn_raw),
                histtype="step", lw=1.9, color=COLORS[sc], label=f"{sc} (<0.05: {frac_slow:.0f}%)")
    ax.axvline(0.05, color="#334155", ls="--", lw=1.2)
    ax.text(0.056, 12.0, "Slow / near-static\n(high RAHT+RLGR sparsity)", fontsize=8.3, color="#334155")
    ax.set_yscale("log")
    ax.set_xlabel(r"Velocity Magnitude  $\|\mathbf{v}\|_2$  (scene units / clip)")
    ax.set_ylabel("% of Gaussians (log scale)")
    ax.set_title("C. Sparse Velocity Distribution (Ideal for RAHT + Dead-Zone)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # ---- Panel D: Point count amortization (Option A motivation) ----
    ax = axes[1, 1]
    scenes = ["corgi1", "dance1", "bike1", "bike2"]
    x = np.arange(len(scenes))
    w = 0.25
    r_gop20 = [stats[s]["gop20"] / stats[s]["f0"] for s in scenes]
    r_all60 = [stats[s]["all60"] / stats[s]["f0"] for s in scenes]
    r_tot = [stats[s]["total"] / stats[s]["f0"] for s in scenes]

    b1 = ax.bar(x - w, r_gop20, width=w, color="#0d9488", label="GOP-20 Active Union (covers 20f)")
    b2 = ax.bar(x, r_all60, width=w, color="#2563eb", label="Full 60f Active Union (covers 60f)")
    b3 = ax.bar(x + w, r_tot, width=w, color="#7c3aed", alpha=0.85, label="Full Checkpoint Cloud")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.2)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(scenes)
    ax.set_ylim(0, 2.35)
    ax.set_ylabel("Gaussians Relative to Single Frame ($N / N_{f0}$)")
    ax.set_title("D. 4D Cloud Multiplier vs. 60 Per-Frame PLYs (60×)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("FreeTimeGS 4D Checkpoint Anatomy & SelfCap Empirical Statistics (ckpt_29999.pt)",
                 fontsize=13.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = OUT_DIR / "fig1_freetimegs_checkpoint_and_model.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.patch.set_facecolor("white")

    scenes = ["corgi1", "dance1", "bike1", "bike2"]
    depths = [12, 13, 14, 15]
    x = np.arange(len(depths))
    w = 0.19
    for idx, sc in enumerate(scenes):
        moved_plus_birth = [100.0 - stats[sc]["churn"][J]["same"] for J in depths]
        bars = ax1.bar(x + (idx - 1.5) * w, moved_plus_birth, width=w, color=COLORS[sc], label=sc)
        for bar, val in zip(bars, moved_plus_birth):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"J={J}" for J in depths])
    ax1.set_ylim(0, 74)
    ax1.set_xlabel("Octree Depth  $J$")
    ax1.set_ylabel("% of Frame-$t$ Gaussians Missing\nExact Voxel Match (dv ≥ 1 or Birth)")
    ax1.set_title("A. Why Static inter_w8 Degrades at Fine $J$ (1-Frame Churn)")
    ax1.annotate(
        "98.8–99.7% persist & keep identical\nquats/scales/SH — yet 38–58% cross\n1–4 voxels at J=15 and re-pay Octree+RAHT!",
        xy=(3.18, 59), xytext=(0.45, 56),
        fontsize=8.2, color="#991b1b", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
    )
    ax1.legend(loc="upper left", frameon=True, facecolor="white")
    ax1.grid(axis="y", alpha=0.25)

    x2 = np.arange(len(scenes))
    w2 = 0.20
    s_static = [stats[s]["gop20_j14"]["static_le1"] for s in scenes]
    s_naive = [stats[s]["gop20_j14"]["naive_grid_qv002"] for s in scenes]
    s_q005 = [stats[s]["gop20_j14"]["cont_qv005_le1"] for s in scenes]
    s_q002 = [stats[s]["gop20_j14"]["cont_qv002_le1"] for s in scenes]

    b1 = ax2.bar(x2 - 1.5 * w2, s_static, width=w2, color="#94a3b8", label="Static Ref (No Velocity, ≤1 vox)")
    b2 = ax2.bar(x2 - 0.5 * w2, s_naive, width=w2, color="#f59e0b", label="Naive Grid-Snapped Warp (Exact Voxel, Phase Loss)")
    b3 = ax2.bar(x2 + 0.5 * w2, s_q005, width=w2, color="#38bdf8", label=r"Continuous Warp ($q_v=0.005$, ≤1 vox)")
    b4 = ax2.bar(x2 + 1.5 * w2, s_q002, width=w2, color="#0d9488", label=r"Continuous Warp ($q_v=0.002 \lesssim h/\Delta t_{\mathrm{GOP}}$, ≤1 vox)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(scenes)
    ax2.set_ylim(0, 128)
    ax2.set_xlabel("SelfCap Sequence  (GOP = 20, Frame 0 → Frame 19, Depth J = 14)")
    ax2.set_ylabel("% of Persisting Gaussians\nMatched Without Re-Coding")
    ax2.set_title("B. Option B: Continuous Advection Eliminates 20-Frame Drift")
    ax2.text(
        1.5, 114,
        r"Error bound: $\|\hat{\mathbf{x}}(t) - \mathbf{x}(t)\|_\infty \leq \frac{h}{2} + \frac{q_v \Delta t_{\mathrm{GOP}}}{2} \leq h \;\Leftrightarrow\; q_v \leq \frac{h}{\Delta t_{\mathrm{GOP}}}$",
        ha="center", va="center", fontsize=8.4, color="#0f766e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#0d9488", lw=0.9),
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=True, facecolor="white", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Empirical Motivation for Velocity-Aware & Native-4D LiVoGS on SelfCap", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0.04, 1, 0.955])
    out = OUT_DIR / "fig2_voxel_churn_and_velocity_warp.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _box(ax, x, y, w, h, text, fc, ec, title=None, fontsize=8.1, title_color=None):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.4,
    )
    ax.add_patch(rect)
    if title:
        ax.text(x + w / 2, y + h - 0.016, title, ha="center", va="top",
                fontsize=fontsize + 0.5, fontweight="bold", color=title_color or ec)
        ax.text(x + w / 2, y + (h - 0.028) / 2, text, ha="center", va="center",
                fontsize=fontsize, color="#1e293b", linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color="#1e293b", linespacing=1.28)


def _arrow(ax, x1, y1, x2, y2, color="#475569"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=color, lw=1.6,
    )
    ax.add_patch(arr)


def make_fig3():
    fig, ax = plt.subplots(figsize=(14.2, 7.8))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.98,
        "Pipeline Comparison: Baseline LiVoGS inter_w8 vs. Option A (Native 4D-LiVoGS) vs. Option B (Velocity-Warped MC-LiVoGS)",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color="#0f172a",
    )

    lanes = [
        (0.675, 0.265, "#f8fafc", "#64748b", "BASELINE  |  Per-Frame LiVoGS inter_w8 (Trainer-Agnostic, Static Reference)"),
        (0.360, 0.275, "#f0fdfa", "#0d9488", "OPTION A  |  Native 4D-LiVoGS (TSOG-Continuous Equivalent — 1 Cloud per Clip/GOP, ~10×–40× Smaller)"),
        (0.035, 0.285, "#eff6ff", "#2563eb", "OPTION B  |  Velocity-Warped MC-LiVoGS (Streaming I/P-Frame Codec — Fixes Motion Churn, Generalizes to QUEEN/VideoGS)"),
    ]
    for ly, lh, fc, ec, title in lanes:
        bg = FancyBboxPatch((0.01, ly), 0.98, lh, boxstyle="round,pad=0.008,rounding_size=0.014",
                            facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(bg)
        ax.text(0.025, ly + lh - 0.014, title, ha="left", va="top", fontsize=9.2, fontweight="bold", color=ec)

    # LANE 0
    y0, h0 = 0.698, 0.188
    _box(ax, 0.025, y0, 0.148, h0, "60 Per-Frame PLYs\n(1.4M–1.7M GS/f)\nNo vertex_id,\nvarying N per frame", "#ffffff", "#64748b", "Input")
    _box(ax, 0.205, y0, 0.182, h0, "Voxelize on GOP Grid\nExact Morton match:\nm_curr == m_prev\n& |Δattr| ≤ tol·Q", "#ffffff", "#64748b", "Static Match")
    _box(ax, 0.420, y0, 0.200, h0, "Unchanged → keep_mask\n(~0.1 b/vox ANS)\nMoved (23–58% at J=14–15!)\n→ Re-code Octree + RAHT", "#fee2e2", "#dc2626", "Motion Bottleneck")
    _box(ax, 0.652, y0, 0.168, h0, "0-bit morton_window_nn\n(±8 Morton idx in ref)\nRAHT + KLT + RLGR\non attribute residuals", "#ffffff", "#64748b", "P-Frame Residual")
    _box(ax, 0.850, y0, 0.125, h0, "Per-Frame 3DGS\n~1.7–3.0 MB/f\non corgi1 (J=12–14)", "#f1f5f9", "#334155", "Output")
    _arrow(ax, 0.178, y0 + h0/2, 0.200, y0 + h0/2)
    _arrow(ax, 0.392, y0 + h0/2, 0.415, y0 + h0/2)
    _arrow(ax, 0.625, y0 + h0/2, 0.647, y0 + h0/2)
    _arrow(ax, 0.825, y0 + h0/2, 0.845, y0 + h0/2)

    # LANE 1
    y1, h1 = 0.382, 0.198
    _box(ax, 0.025, y1, 0.155, h1, "FreeTimeGS Checkpoint\n1 Cloud (1.19–1.71× f0)\nor per-GOP union\n(1.07–1.27× f0)", "#ffffff", "#0d9488", "4D Input")
    _box(ax, 0.212, y1, 0.185, h1, "Warp to GOP Midpoint:\nμ_mid = μ + v·(t_mid − μ_t)\nTight spatial locality\nfor Octree & RAHT!", "#ccfbf1", "#0d9488", "Midpoint Re-Anchor")
    _box(ax, 0.430, y1, 0.205, h1, "1× Octree + ANS (μ_mid)\n1× 43-ch RAHT+KLT+RLGR:\n38 std ch + 5 temporal ch\n(μ_t, log s, v_x, v_y, v_z)", "#ffffff", "#0d9488", "Single-Shot 4D Encode")
    _box(ax, 0.668, y1, 0.152, h1, "1× GPU Decode (~50 ms)\nfor entire 20f–60f clip!\nHold 4D splats in VRAM", "#ffffff", "#0d9488", "4D Decode")
    _box(ax, 0.850, y1, 0.125, h1, "Eval μ(t), σ(t) on GPU\n~180–220 KB/f\n(60f amortized!)\nBeats TSOG-cont?", "#ccfbf1", "#0f766e", "4D Render / Slice")
    _arrow(ax, 0.185, y1 + h1/2, 0.207, y1 + h1/2, color="#0d9488")
    _arrow(ax, 0.402, y1 + h1/2, 0.425, y1 + h1/2, color="#0d9488")
    _arrow(ax, 0.640, y1 + h1/2, 0.663, y1 + h1/2, color="#0d9488")
    _arrow(ax, 0.825, y1 + h1/2, 0.845, y1 + h1/2, color="#0d9488")

    # LANE 2
    y2, h2 = 0.058, 0.208
    _box(ax, 0.025, y2, 0.155, h2, "I-Frame (t = t_0):\nOctree + 41-ch RAHT\n(38 std + sparse v_x,y,z)\nq_v ≈ h / Δt_GOP", "#dbeafe", "#2563eb", "I-Frame (+Velocity)")
    _box(ax, 0.212, y2, 0.200, h2, "Continuous Float Advection\n(BOTH Enc & Dec — 0 bits!):\nx̂_ref(t) = x̂_0 + v̂·(t − t_0)\nNo per-step grid snapping!\n95–100% within ≤1 vox!", "#dbeafe", "#1d4ed8", "Zero-Drift Warp")
    _box(ax, 0.444, y2, 0.185, h2, "Continuous-Tol Match:\n‖x_gt(t) − x̂_ref(t)‖_∞ ≤ τ_x\n& |Δattr| ≤ tol·Q\n→ Keep ~90–98% in mask!", "#ffffff", "#2563eb", "Warped Keep-Mask")
    _box(ax, 0.660, y2, 0.162, h2, "Only Births / High-Δα\n(~2–10% of frame!):\nOctree + Warped-NN\nRAHT Residual + v_new", "#ffffff", "#2563eb", "Tiny Sparse P-Frame")
    _box(ax, 0.850, y2, 0.125, h2, "Streaming 3DGS\nFrame-by-Frame\nWorks on FTGS,\nQUEEN & VideoGS!", "#dbeafe", "#1e40af", "Universal Output")
    _arrow(ax, 0.185, y2 + h2/2, 0.207, y2 + h2/2, color="#2563eb")
    _arrow(ax, 0.417, y2 + h2/2, 0.439, y2 + h2/2, color="#2563eb")
    _arrow(ax, 0.634, y2 + h2/2, 0.655, y2 + h2/2, color="#2563eb")
    _arrow(ax, 0.827, y2 + h2/2, 0.845, y2 + h2/2, color="#2563eb")

    out = OUT_DIR / "fig3_optionA_vs_optionB_pipelines.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    print("Loading SelfCap checkpoints...")
    stats = load_selfcap_stats()
    make_fig1(stats)
    make_fig2(stats)
    make_fig3()
    print("All figures generated successfully.")
