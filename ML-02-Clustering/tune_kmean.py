# tune_kmean.py
# ขั้นที่ 5: ปรับจูนพารามิเตอร์ K-Means และทดสอบความเสถียร
#
# การทดลองที่ 1 - Grid Search (ลองครบ 540 รูปแบบ):
#   scaler     : standard, minmax, robust  (วิธีปรับสเกลข้อมูล)
#   n_clusters : 2, 3, 4, 5, 6             (จำนวนกลุ่ม k)
#   init       : k-means++, random         (วิธีเลือกจุดศูนย์กลางเริ่มต้น)
#   n_init     : 1, 10, 20                 (จำนวนรอบสุ่มจุดเริ่มต้น)
#   max_iter   : 10, 100, 300              (จำนวนรอบวนซ้ำสูงสุด)
#   algorithm  : lloyd, elkan              (สูตรคำนวณภายใน K-Means)
#
# การทดลองที่ 2 - ทดสอบความเสถียร (Stability Test):
#   รันซ้ำ 10 random seeds (standard scaler, k = 4) เพื่อดูว่า init และ n_init นิ่งแค่ไหน
#
# รับเข้า : results/ecg_features.csv, results/cluster_result.csv
# ส่งออก : results/tuning_*.csv, results/cluster_result_tuned.csv, results/crosstab_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score

OUT_DIR = "results"
RANDOM_STATE = 42
K_MAIN = 4

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, label_4, label_2, k, init, n_init, max_iter, algorithm, seed):
    # รัน K-Means 1 รูปแบบ แล้วคืนค่าคะแนนทุกตัวพร้อมผลการจัดกลุ่ม
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "ARI_4class": adjusted_rand_score(label_4, cluster),
        "NMI_4class": normalized_mutual_info_score(label_4, cluster),
        "purity_4class": purity_score(label_4, cluster),
        "ARI_binary": adjusted_rand_score(label_2, cluster),
        "purity_binary": purity_score(label_2, cluster),
    }, cluster


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["record", "label"]]
    label_4 = df["label"]
    label_2 = df["label"].apply(lambda x: "Normal" if x == "NSR" else "Abnormal")

    # เตรียมข้อมูลที่ปรับสเกลทั้ง 3 แบบไว้ล่วงหน้า
    X_scaled = {s: get_scaler(s).fit_transform(df[feature_cols]) for s in SCALER_LIST}

    # ---------- การทดลองที่ 1: Grid Search 540 รูปแบบ ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(K_LIST)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler],
                                label_4,
                                label_2,
                                k,
                                init,
                                n_init,
                                max_iter,
                                algorithm,
                                RANDOM_STATE,
                            )
                            row = {
                                "scaler": scaler,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print(f"scaler {scaler} done ({count} / {total})")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # เลือกค่าที่ดีที่สุดของแต่ละ (scaler, k) โดยดูจาก Silhouette (ถ้าเท่ากันเลือก n_init กับ max_iter สูงกว่า)
    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    show_cols = [
        "scaler",
        "k",
        "init",
        "n_init",
        "max_iter",
        "algorithm",
        "silhouette",
        "ARI_4class",
        "purity_4class",
        "ARI_binary",
        "purity_binary",
    ]
    print("\nBest setting for each scaler and k (by silhouette):")
    print(best_per_k[show_cols].to_string(index=False))

    # ดู 10 อันดับแรกที่ค่า ARI สูงสุดสำหรับ k = 4 (เก็บไว้อ้างอิง)
    top_ari = tuning[tuning["k"] == K_MAIN].sort_values("ARI_4class", ascending=False).head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)
    print("\nTop 5 settings by ARI (k=4, reference only):")
    print(top_ari[show_cols].head(5).to_string(index=False))

    # ---------- การทดลองที่ 2: ทดสอบความเสถียร 10 Random Seeds ----------
    print(f"\n=== Experiment 2: Stability (10 seeds, standard scaler, k={K_MAIN}) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"],
                    label_4,
                    label_2,
                    K_MAIN,
                    init,
                    n_init,
                    300,
                    "lloyd",
                    seed,
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = (
        stability.groupby(["init", "n_init"])
        .agg(
            inertia_mean=("inertia", "mean"),
            inertia_std=("inertia", "std"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            ARI_mean=("ARI_4class", "mean"),
            ARI_std=("ARI_4class", "std"),
        )
        .round(4)
    )
    print(summary)

    # ---------- ฝึกโมเดลที่ได้ค่า Silhouette สูงสุด (standard, k=4) ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == K_MAIN)].iloc[0]
    print(
        f"\nTuned model (standard, k={K_MAIN}): init={tuned['init']}, "
        f"n_init={int(tuned['n_init'])}, max_iter={int(tuned['max_iter'])}, "
        f"algorithm={tuned['algorithm']}"
    )

    _, cluster = run_one(
        X_scaled["standard"],
        label_4,
        label_2,
        K_MAIN,
        tuned["init"],
        int(tuned["n_init"]),
        int(tuned["max_iter"]),
        tuned["algorithm"],
        RANDOM_STATE,
    )

    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["record", "label", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["label"], result["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)
    print(
        "\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_top10_ari.csv, "
        "tuning_stability.csv, cluster_result_tuned.csv, crosstab_tuned.csv"
    )
