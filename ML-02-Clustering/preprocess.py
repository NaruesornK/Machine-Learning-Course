# preprocess.py
# ขั้นที่ 2: ทำความสะอาดข้อมูลและเตรียมฟีเจอร์ตัวเลขก่อนจัดกลุ่ม
#   2.1 แยกคอลัมน์เลขลำดับ (RECORD) และเฉลย (ECG_signal) ออกจากฟีเจอร์
#   2.2 ตัดคอลัมน์ที่มีค่าว่าง (NaN) เกิน 50% ทิ้ง (กันข้อมูลเพี้ยนจากการเติมมากเกินไป)
#   2.3 เติมค่ากลาง (Median) ในคอลัมน์ที่ค่าว่างไม่เกิน 50% (เก็บครบทั้ง 1,200 แถว)
#   2.4 ตรวจสอบและตัดคอลัมน์ค่าคงที่หรือซ้ำกันทุกประการ (ถ้ามี)
# รับเข้า : results/ecg_raw.csv
# ส่งออก : results/ecg_features.csv

import os
import numpy as np
import pandas as pd

OUT_DIR = "results"
MISSING_DROP_THRESHOLD = 0.50


def preprocess_ecg(df):
    id_col = "RECORD"
    label_col = "ECG_signal"
    feature_cols = [c for c in df.columns if c not in [id_col, label_col]]

    X = df[feature_cols].copy()

    # 1. ตัดคอลัมน์ที่มีค่าว่างมากกว่า 50%
    missing_ratio = X.isna().mean()
    drop_missing = missing_ratio[missing_ratio > MISSING_DROP_THRESHOLD].index.tolist()
    if drop_missing:
        print(f"Dropping {len(drop_missing)} columns with >{int(MISSING_DROP_THRESHOLD*100)}% missing:")
        print(" ", drop_missing)
        X = X.drop(columns=drop_missing)

    # 2. เติมค่ากลาง (Median) ให้คอลัมน์ที่ยังเหลือค่าว่าง
    impute_cols = X.columns[X.isna().any()].tolist()
    if impute_cols:
        print(f"Median-imputing {len(impute_cols)} columns with <=50% missing:")
        for col in impute_cols:
            med = X[col].median()
            n_na = int(X[col].isna().sum())
            X[col] = X[col].fillna(med)
            print(f"  {col}: filled {n_na} NaNs with median = {med:.4f}")

    # 3. ตัดคอลัมน์ที่ค่าเหมือนกันทั้งคอลัมน์ (ความแปรปรวน = 0) ถ้ามี
    zero_var_cols = [c for c in X.columns if X[c].nunique() <= 1]
    if zero_var_cols:
        print("Dropping zero-variance columns:", zero_var_cols)
        X = X.drop(columns=zero_var_cols)

    # 4. ตัดคอลัมน์ที่มีตัวเลขซ้ำกับคอลัมน์อื่นทุกประการ ถ้ามี
    dup_cols = []
    cols = list(X.columns)
    for i in range(len(cols)):
        if cols[i] in dup_cols:
            continue
        for j in range(i + 1, len(cols)):
            if cols[j] in dup_cols:
                continue
            if np.allclose(X[cols[i]].values, X[cols[j]].values, rtol=1e-9, atol=1e-9):
                dup_cols.append(cols[j])
    if dup_cols:
        print("Dropping exact-duplicate columns:", dup_cols)
        X = X.drop(columns=dup_cols)

    # ประกอบตารางสะอาดที่มี record, label และฟีเจอร์ที่พร้อมใช้งาน
    out = pd.DataFrame({
        "record": df[id_col].values,
        "label": df[label_col].values,
    })
    out = pd.concat([out, X.reset_index(drop=True)], axis=1)
    return out


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    clean = preprocess_ecg(raw)

    feature_cols = [c for c in clean.columns if c not in ["record", "label"]]
    print("\nClean feature table shape:", clean.shape)
    print("Remaining NaNs:", int(clean.isna().sum().sum()))
    print(f"Final feature count: {len(feature_cols)}")

    clean.to_csv(os.path.join(OUT_DIR, "ecg_features.csv"), index=False)
    print("Saved -> results/ecg_features.csv")
