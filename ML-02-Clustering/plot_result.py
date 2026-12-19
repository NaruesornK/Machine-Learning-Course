# plot_result.py
# ขั้นที่ 6: อ่านไฟล์ผลลัพธ์ .csv ทั้งหมดแล้ววาดกราฟสรุปเป็นรูปภาพ
# รับเข้า : results/*.csv
# ส่งออก : figures/*.png (ทั้งหมด 12 ภาพ)

import os
import matplotlib
matplotlib.use("Agg")  # วาดและเซฟรูปลงไฟล์โดยไม่ต้องเด้งหน้าต่างกราฟ
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "results"
FIG_DIR = "figures"

CLASS_ORDER = ["AFF", "ARR", "CHF", "NSR"]
CLASS_NAME = {
    "AFF": "AFF: Atrial Fibrillation",
    "ARR": "ARR: Arrhythmia",
    "CHF": "CHF: Congestive Heart Failure",
    "NSR": "NSR: Normal Sinus Rhythm",
}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_data_overview():
    # ภาพที่ 1: จำนวนข้อมูลแต่ละกลุ่ม และร้อยละค่าว่างก่อนทำความสะอาด
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    miss = pd.read_csv(os.path.join(OUT_DIR, "missing_summary.csv"))
    miss_only = miss[miss["missing_count"] > 0].sort_values("missing_pct", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ฝั่งซ้าย: จำนวนตัวอย่างแต่ละภาวะหัวใจ
    counts = raw["ECG_signal"].value_counts().reindex(CLASS_ORDER)
    bars = axes[0].bar(CLASS_ORDER, counts.values, color=COLORS[:4])
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontsize=10)
    axes[0].set_ylim(0, counts.max() * 1.15)
    axes[0].set_title("Class distribution (Total = 1,200 records)")
    axes[0].set_xlabel("ECG Class")
    axes[0].set_ylabel("Count")

    # ฝั่งขวา: ร้อยละค่าว่าง (สีแดง = หายเกิน 50% ตัดทิ้ง, สีส้ม = เติม Median)
    bar_colors = ["tab:red" if p > 50 else "tab:orange" for p in miss_only["missing_pct"]]
    axes[1].barh(miss_only["column"], miss_only["missing_pct"], color=bar_colors)
    axes[1].axvline(50, color="black", linestyle="--", linewidth=1, label="50% drop threshold")
    for idx, val in enumerate(miss_only["missing_pct"]):
        axes[1].text(val + 1, idx, f"{val:.1f}%", va="center", fontsize=8)
    axes[1].set_xlim(0, 78)
    axes[1].set_title("Missing values before preprocessing (9 columns)")
    axes[1].set_xlabel("Missing (%)")
    axes[1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_data_overview.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    # ภาพที่ 2: การกระจายตัวของฟีเจอร์ ECG สำคัญ 6 ตัว แยกตามภาวะหัวใจ
    feat = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    show = ["hbpermin", "QRSseg", "QTseg", "RRmean", "SDRR", "RMSSD"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["label"] == lab][col].values for lab in CLASS_ORDER]
        axes[i].boxplot(data, tick_labels=CLASS_ORDER)
        axes[i].set_title(col)
        axes[i].set_xlabel("ECG Class")
    plt.suptitle("Key ECG feature distributions by cardiac condition")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    # ภาพที่ 3: กราฟ Elbow (Inertia) คู่กับ Silhouette Score สำหรับ k = 2..10
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")
    ax1.set_xticks(elbow["k"])

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method (Inertia) and Silhouette score (k = 2..10)")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    # ภาพที่ 4 และ 5: แผนภาพ PCA 2 มิติ เปรียบเทียบเฉลยจริงกับผล K-Means (k=4 และ k=2)
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # ภาพที่ 4: k = 4 (ซ้าย = เฉลยจริง, ขวา = ผลจัดกลุ่ม K-Means)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, lab in enumerate(CLASS_ORDER):
        sub = res[res["label"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=14, alpha=0.8, color=COLORS[i], label=CLASS_NAME[lab])
    axes[0].set_title("True label (4 ECG classes)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    for c in sorted(res["cluster_k4"].unique()):
        sub = res[res["cluster_k4"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=14, alpha=0.8, color=COLORS[c], label=f"Cluster {c}")
    axes[1].set_title("K-Means result (k = 4)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k4.png"), dpi=150)
    plt.close()

    # ภาพที่ 5: k = 2 พร้อมวงขอบสีดำตรงจุดที่เป็นหัวใจปกติ (NSR)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=15, alpha=0.75, color=COLORS[c], label=f"Cluster {c}")
    normal = res[res["label"] == "NSR"]
    ax.scatter(
        normal["pc1"],
        normal["pc2"],
        s=38,
        facecolors="none",
        edgecolors="black",
        linewidths=0.6,
        label="True Normal (NSR)",
    )
    ax.set_title("K-Means result (k = 2) vs True Normal (NSR)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    # ภาพที่ 6, 7, 12: ตาราง Heatmap เทียบป้ายกำกับจริงกับหมายเลขกลุ่ม
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([f"Cluster {c}" for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color, fontsize=10)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    # ภาพที่ 8: กราฟแท่งเปรียบเทียบคะแนนประเมินผล k=4 กับ k=2
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(v, 0) + 0.015,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("ECG Clustering Evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    # ภาพที่ 9: ผลของ Scaler (3 แบบ) และค่า k (2..6) ต่อ Silhouette, ARI, Purity
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI_4class", "purity_4class"]
    titles = ["Silhouette (no label)", "ARI vs 4 ECG classes", "Purity vs 4 ECG classes"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    # ภาพที่ 10: ผลเฉลี่ยของแต่ละพารามิเตอร์ (init, n_init, max_iter, algorithm) ที่ standard, k=4
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 4)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        ymin, ymax = mean_score["inertia"].min(), mean_score["inertia"].max()
        axes[0, i].set_ylim(ymin * 0.97, ymax * 1.01 if ymax > ymin else ymax * 1.05)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        smin, smax = mean_score["silhouette"].min(), mean_score["silhouette"].max()
        axes[1, i].set_ylim(smin * 0.97, smax * 1.01 if smax > smin else smax * 1.05)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k = 4)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    # ภาพที่ 11: Boxplot แสดงความนิ่งของ init และ n_init เมื่อเปลี่ยน random seed 10 รอบ
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(f"{init}\nn_init={n_init}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_4class"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs 4 ECG classes over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k = 4)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_data_overview()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k4.csv", "True label vs Cluster (k = 4)", "6_crosstab_k4.png")
    plot_crosstab("crosstab_k2.csv", "Normal vs Abnormal vs Cluster (k = 2)", "7_crosstab_k2.png")
    plot_evaluation()

    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("crosstab_tuned.csv", "True label vs Cluster (tuned k = 4)", "12_crosstab_tuned.png")

    print("Saved all figures in folder:", FIG_DIR)
