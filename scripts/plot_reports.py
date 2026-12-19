"""Generate publication-grade dark-theme Matplotlib scientific charts from outputs/metrics.json."""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "outputs")

# AndyChen Lab Dark Palette
BG = "#0a0b14"
CARD = "#111322"
GRID = "#232742"
TEXT = "#eef1f8"
MUTED = "#94a0b8"
VIOLET = "#8b5cf6"
VIOLET_LT = "#a78bfa"
CYAN = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f43f5e"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(CARD)
    ax.set_title(title, color=TEXT, fontsize=12.5, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#333a5c")
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def plot_fig3_ablations(m: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"SmartOMR 全流程消融实验与训练收敛曲线（{m['dataset']['test_sheets']} 卷 / {m['dataset']['test_bubbles']:,} 填涂格盲测）",
        color=TEXT,
        fontsize=15,
        fontweight="bold",
        y=0.975,
    )

    e2e = m["ablation2_e2e"]
    keys = ["otsu", "adaptive", "plain_cnn", "no_fiducial", "ours"]
    labels = ["全局 Otsu\n阈值", "局部自适应\n阈值", "DSNT +\nPlainCNN", "Ours\n(无角标精校)", "SmartOMR\n(完整版)"]
    colors = ["#64748b", AMBER, VIOLET_LT, CYAN, GREEN]

    # (1,1) Effective-Fill F1 across Clean / Normal / Hard
    ax = axes[0, 0]
    style_ax(ax, "① 不同难度场景有效填涂 F1 对比（↑ 越高越好）", ylabel="Effective-Fill F1 (%)")
    tiers = ["clean", "normal", "hard"]
    tier_lbls = ["Clean (扫描级)", "Normal (常规手机)", "Hard (强阴影/重擦痕)"]
    x = np.arange(len(tiers))
    width = 0.155
    for idx, (k, lbl, col) in enumerate(zip(keys, labels, colors)):
        vals = [e2e[k]["by_tier"][t]["effective_fill_f1"] * 100.0 for t in tiers]
        bars = ax.bar(x + (idx - 2) * width, vals, width=width * 0.92, label=lbl.replace("\n", " "), color=col, alpha=0.92)
        if k in ("otsu", "adaptive", "ours"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", color=col, fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tier_lbls, color=TEXT, fontsize=9.5)
    min_v = min(e2e[k]["by_tier"][t]["effective_fill_f1"] * 100.0 for k in keys for t in tiers)
    ax.set_ylim(max(0, min_v - 12), 104.5)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="lower left", ncol=2)

    # (1,2) Hard-Stress Erased & Crossed False Positive Rates (lower is better!)
    ax = axes[0, 1]
    style_ax(ax, "② Hard 困难集抗误判能力：擦痕与划叉误判率（↓ 越低越好）", ylabel="误判为「已填涂」比例 FPR (%)")
    x2 = np.arange(len(keys))
    erased_fpr = [e2e[k]["by_tier"]["hard"]["erased_fpr"] * 100.0 for k in keys]
    crossed_fpr = [e2e[k]["by_tier"]["hard"]["crossed_fpr"] * 100.0 for k in keys]
    b1 = ax.bar(x2 - 0.19, erased_fpr, width=0.36, label="橡皮擦痕误判率 (Erased FPR)", color=CYAN, alpha=0.9)
    b2 = ax.bar(x2 + 0.19, crossed_fpr, width=0.36, label="划叉作废误判率 (Crossed FPR)", color=RED, alpha=0.9)
    for bars, col in ((b1, CYAN), (b2, "#fda4af")):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", color=col, fontsize=8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, color=TEXT, fontsize=8.5)
    ax.set_ylim(0, max(max(erased_fpr), max(crossed_fpr), 15.0) + 14)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper right")

    # (2,1) Stage-1 CornerNet Validation Convergence
    ax = axes[1, 0]
    style_ax(ax, "③ Stage 1 角点定位验证误差收敛（768px 尺度）", xlabel="Epoch", ylabel="平均角点欧氏误差 (px ↓)")
    h_fc = m["training"]["corner_fc"]["history"]["val_err_px_768"]
    h_dsnt = m["training"]["corner_dsnt"]["history"]["val_err_px_768"]
    ep1 = np.arange(1, len(h_fc) + 1)
    ax.plot(ep1, h_fc, color=AMBER, lw=2.2, label=f"CornerNet-FC 基线 (Best {min(h_fc):.2f} px)")
    ax.plot(ep1, h_dsnt, color=CYAN, lw=2.5, label=f"CornerNet-DSNT + CoordConv (Best {min(h_dsnt):.2f} px)")
    ax.fill_between(ep1, h_dsnt, h_fc, color=CYAN, alpha=0.08)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="upper right")

    # (2,2) Stage-2 BubbleNet Validation Macro-F1 Convergence
    ax = axes[1, 1]
    style_ax(ax, "④ Stage 2 四分类识别验证 Macro-F1 收敛曲线", xlabel="Epoch", ylabel="Validation 4-Class Macro-F1 (%)")
    b_pl = [v * 100.0 for v in m["training"]["bubble_plain"]["history"]["val_macro_f1"]]
    b_se = [v * 100.0 for v in m["training"]["bubble_senet"]["history"]["val_macro_f1"]]
    ep2 = np.arange(1, len(b_pl) + 1)
    ax.plot(ep2, b_pl, color=VIOLET_LT, lw=2.2, linestyle="--", label=f"BubbleCNN-Plain (Best {max(b_pl):.2f}%)")
    ax.plot(ep2, b_se, color=GREEN, lw=2.6, label=f"BubbleSE-Net 双通道抗阴影 (Best {max(b_se):.2f}%)")
    ax.set_ylim(min(min(b_pl), min(b_se)) - 3.0, 100.8)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="lower right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    out = os.path.join(OUT_DIR, "fig3_ablation_benchmarks.png")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_engineering(m: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"SmartOMR 工程可靠性分析：置信度复核曲线、Hard 混淆矩阵与端到端延迟基准（{m['hardware']['gpu_name']}）",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # (1) Risk-Coverage Curve (Operational Region: tau <= 0.90 where Label Smoothing doesn't saturate!)
    ax = axes[0]
    style_ax(ax, "① 置信度复核 Risk-Coverage 曲线（有效工作区）", xlabel="人工复核率 Review Rate (%)", ylabel="自动判分错误率 Auto Error (%)")
    rc_all = [r for r in m["ablation3_risk_coverage"]["overall"] if r["threshold"] <= 0.901]
    rc_hard = [r for r in m["ablation3_risk_coverage"]["hard"] if r["threshold"] <= 0.901]
    rev_all = [r["review_rate"] * 100.0 for r in rc_all]
    err_all = [r["auto_error_rate"] * 100.0 for r in rc_all]
    rev_h = [r["review_rate"] * 100.0 for r in rc_hard]
    err_h = [r["auto_error_rate"] * 100.0 for r in rc_hard]

    ax.plot(rev_all, err_all, marker="o", ms=5.5, lw=2.4, color=GREEN, label="全量测试集 (14,400 题项)")
    ax.plot(rev_h, err_h, marker="s", ms=5.5, lw=2.4, color=CYAN, label="Hard 困难集 (4,800 题项)")
    for r in rc_hard:
        if abs(r["threshold"] - 0.85) < 1e-6:
            ax.annotate(
                f"τ=0.85 (复核{r['review_rate']*100:.1f}%)\n错率降9×至{r['auto_error_rate']*100:.2f}%",
                xy=(r["review_rate"] * 100.0, r["auto_error_rate"] * 100.0),
                xytext=(12, 34),
                textcoords="offset points",
                color=AMBER,
                fontsize=8.0,
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0),
            )
        if abs(r["threshold"] - 0.90) < 1e-6:
            ax.annotate(
                f"τ=0.90 (复核{r['review_rate']*100:.1f}%)\n错率降17×至{r['auto_error_rate']*100:.2f}%",
                xy=(r["review_rate"] * 100.0, r["auto_error_rate"] * 100.0),
                xytext=(-98, 28),
                textcoords="offset points",
                color="#7dd3fc",
                fontsize=8.0,
                arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0),
            )
    ax.set_xlim(-0.4, max(rev_h) + 1.2)
    ax.set_ylim(-0.04, max(err_h) * 1.15)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper right")

    # (2) 4x4 Confusion Matrix on Hard-Stress Test Set (Custom Dark Electric-Violet Colormap!)
    ax = axes[1]
    cm = np.array(m["ablation2_e2e"]["ours"]["by_tier"]["hard"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None) * 100.0
    style_ax(ax, "② Hard 集 4 类混淆矩阵 (24,000 格)", xlabel="预测类别", ylabel="真实类别")
    ax.grid(False)
    dark_cmap = LinearSegmentedColormap.from_list("acl_dark_violet", ["#121426", "#3b1d7a", "#7c3aed", "#38bdf8"])
    ax.imshow(cm_norm, cmap=dark_cmap, vmin=0, vmax=100)
    cls_lbls = ["空白\nBlank", "填涂\nFilled", "擦痕\nErased", "划叉\nCrossed"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(cls_lbls, color=TEXT, fontsize=8.5)
    ax.set_yticklabels(cls_lbls, color=TEXT, fontsize=8.5)
    for r in range(4):
        for c in range(4):
            val = cm_norm[r, c]
            cnt = int(cm[r, c])
            tc = "#07070d" if val > 72 else ("#eef1f8" if val > 10 else "#7c88a6")
            ax.text(c, r, f"{val:.1f}%\n({cnt})", ha="center", va="center", color=tc, fontsize=8.2, fontweight="bold" if r == c else "normal")

    # (3) Hardware Latency Breakdown (Stacked Horizontal Bars)
    ax = axes[2]
    style_ax(ax, "③ 单卷端到端推理耗时分解（240 填涂格）", xlabel="单卷耗时 (ms ↓)")
    lat = m["ablation4_latency"]
    hw_keys = [k for k in ("cpu_fp32", "gpu_fp32", "gpu_fp16") if k in lat]
    hw_names = {
        "cpu_fp32": "CPU\nFP32",
        "gpu_fp32": "RTX 4060 Ti\nFP32",
        "gpu_fp16": "RTX 4060 Ti\nFP16",
    }
    y = np.arange(len(hw_keys))
    stages = [
        ("corner_det", "Stage1 角点检测", VIOLET),
        ("rectify_roi", "透视拉正+240 ROI", CYAN),
        ("bubble_cls", "Stage2 批量分类", GREEN),
        ("decode_score", "判分+复核", AMBER),
    ]
    left = np.zeros(len(hw_keys))
    for sk, slbl, col in stages:
        vals = np.array([lat[hk][sk] for hk in hw_keys])
        ax.barh(y, vals, left=left, height=0.46, label=slbl, color=col, alpha=0.92)
        left += vals
    for idx, hk in enumerate(hw_keys):
        tot = lat[hk]["total"]
        fps = lat[hk]["sheets_per_sec"]
        ax.text(tot + 2.0, idx, f"{tot:.1f} ms ({fps:.0f} 卷/s)", va="center", color=TEXT, fontsize=8.8, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([hw_names[k] for k in hw_keys], color=TEXT, fontsize=9)
    ax.set_ylim(-0.55, 2.85)
    ax.set_xlim(0, max(left) * 1.48)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper right", ncol=2)

    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    out = os.path.join(OUT_DIR, "fig4_risk_coverage_latency.png")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    metrics_path = os.path.join(OUT_DIR, "metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    plot_fig3_ablations(m)
    plot_fig4_engineering(m)


if __name__ == "__main__":
    main()
