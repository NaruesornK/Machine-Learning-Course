# k_mean.py
# ขั้นที่ 3: จัดกลุ่มข้อมูล ECG ด้วยอัลกอริทึม K-Means
#   3.1 ปรับมาตราส่วนฟีเจอร์ด้วย StandardScaler (ค่าเฉลี่ย = 0, ส่วนเบี่ยงเบน = 1)
#   3.2 หาค่า k ที่เหมาะสมด้วย Elbow Method (Inertia) และ Silhouette Score (k = 2..10)
#   3.3 ฝึก K-Means แบบ k = 4 (4 ภาวะหัวใจ) และ k = 2 (ปกติ NSR vs ผิดปกติ)
#   3.4 ลดมิติจาก 47 ฟีเจอร์เหลือ 2 มิติด้วย PCA (ใช้เฉพาะสำหรับวาดกราฟ)
# รับเข้า : results/ecg_features.csv
# ส่งออก : results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 4
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["record", "label"]]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    # ทดลองรัน K-Means ตั้งแต่ k = 2 ถึง 10 เพื่อเก็บค่า Inertia และ Silhouette
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print(f"k = {k:2d}  inertia = {model.inertia_:10.2f}  silhouette = {sil:.4f}")
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Using", len(feature_cols), "features")

    # 3.1 ปรับสเกลตัวเลขทุกคอลัมน์ให้ระดับเท่ากันก่อนเข้า K-Means
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # 3.2 หาค่า k ด้วย Elbow Method และ Silhouette Score
    print("\n--- Elbow method (k = 2..10) ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # 3.3 ฝึก K-Means แบ่ง 4 กลุ่ม (เทียบ 4 ภาวะหัวใจ)
    print(f"\n--- Train K-Means k = {K_MAIN} ---")
    km4 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k4 = km4.fit_predict(X)

    # ฝึก K-Means แบ่ง 2 กลุ่ม (เทียบปกติ vs ผิดปกติ)
    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    # 3.4 ย่อข้อมูล 47 ฟีเจอร์เหลือ 2 แกน (PC1, PC2) ด้วย PCA เพื่อวาดกราฟ 2 มิติ
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    var_ratio = pca.explained_variance_ratio_
    print(
        f"PCA explained variance: PC1={var_ratio[0]:.3f}, PC2={var_ratio[1]:.3f}, "
        f"Total={var_ratio.sum():.3f}"
    )

    # บันทึกผลการจัดกลุ่มและพิกัด PCA
    result = df[["record", "label"]].copy()
    result["cluster_k4"] = cluster_k4
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # แปลงจุดศูนย์กลางแต่ละกลุ่มกลับเป็นหน่วยเดิมแล้วบันทึกไว้ใช้วิเคราะห์ลักษณะกลุ่ม
    centers = scaler.inverse_transform(km4.cluster_centers_)
    centers = pd.DataFrame(centers, columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (k=4):")
    print(result["cluster_k4"].value_counts().sort_index())
    print("\nCluster size (k=2):")
    print(result["cluster_k2"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")
