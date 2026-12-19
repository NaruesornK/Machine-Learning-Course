# evaluation.py
# ขั้นที่ 4: ประเมินประสิทธิภาพการจัดกลุ่ม
#   ตัวชี้วัดภายใน (ไม่ใช้เฉลย):
#       - Silhouette score       (ยิ่งเข้าใกล้ 1 ยิ่งดี)
#       - Davies-Bouldin index   (ยิ่งต่ำยิ่งดี)
#       - Calinski-Harabasz      (ยิ่งสูงยิ่งดี)
#   ตัวชี้วัดภายนอก (เทียบกับเฉลยภาวะหัวใจจริง):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity (ความบริสุทธิ์ของแต่ละกลุ่ม)
# รับเข้า : results/ecg_features.csv, results/cluster_result.csv
# ส่งออก : results/evaluation.csv, results/crosstab_k4.csv, results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # นับว่าในแต่ละกลุ่มมีเฉลยหลักมากที่สุดกี่คน แล้วหารด้วยจำนวนข้อมูลทั้งหมด
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    feature_cols = [c for c in features.columns if c not in ["record", "label"]]
    X = StandardScaler().fit_transform(features[feature_cols])

    # เฉลยแบบ 4 กลุ่ม (AFF, ARR, CHF, NSR)
    label_4 = result["label"]
    # เฉลยแบบ 2 กลุ่ม (NSR = ปกติ, อื่นๆ = ผิดปกติ)
    label_2 = result["label"].apply(lambda x: "Normal (NSR)" if x == "NSR" else "Abnormal (ARR/AFF/CHF)")

    scores = [
        evaluate(X, label_4, result["cluster_k4"], "KMeans k=4 vs 4 classes"),
        evaluate(X, label_2, result["cluster_k2"], "KMeans k=2 vs Normal/Abnormal"),
    ]
    scores_df = pd.DataFrame(scores).round(4)
    scores_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    # ตารางไขว้ (Crosstab) เทียบป้ายกำกับจริงกับหมายเลขกลุ่มของ K-Means
    ct4 = pd.crosstab(label_4, result["cluster_k4"])
    ct2 = pd.crosstab(label_2, result["cluster_k2"])
    ct4.to_csv(os.path.join(OUT_DIR, "crosstab_k4.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("\n=== True label vs Cluster (k=4) ===")
    print(ct4)
    print("\n=== Normal vs Abnormal vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/evaluation.csv, results/crosstab_k4.csv, results/crosstab_k2.csv")
