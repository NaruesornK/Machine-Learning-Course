# load_data.py
# ขั้นที่ 1: โหลดข้อมูลดิบคลื่นไฟฟ้าหัวใจ (ECGCvdata.csv)
# ที่มา: Kaggle - akki2703/ecg-of-cardiac-ailments-dataset
# ป้ายกำกับภาวะหัวใจ (ECG_signal):
#   ARR = Arrhythmia (หัวใจเต้นผิดจังหวะ)
#   AFF = Atrial Fibrillation (หัวใจห้องบนสั่นพลิ้ว)
#   CHF = Congestive Heart Failure (ภาวะหัวใจล้มเหลว)
#   NSR = Normal Sinus Rhythm (หัวใจเต้นปกติ)
# ผลลัพธ์: results/ecg_raw.csv และ results/missing_summary.csv

import os
import pandas as pd

DATA_PATH = os.path.join("ECG-Dataset", "ECGCvdata.csv")
OUT_DIR = "results"


def load_raw_data(path=DATA_PATH):
    # เช็กก่อนว่ามีไฟล์ข้อมูลอยู่ในโฟลเดอร์จริงไหม
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please download ECGCvdata.csv from Kaggle and place it in ECG-Dataset/."
        )
    # เปิดไฟล์ .csv ขึ้นมาเป็นตาราง (DataFrame)
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_raw_data()
    print("Loaded dataset:", DATA_PATH)
    print("Data shape:", df.shape)
    print("\nClass distribution (ECG_signal):")
    print(df["ECG_signal"].value_counts().sort_index())

    # นับจำนวนและร้อยละของช่องว่าง (NaN) ในแต่ละคอลัมน์ก่อนทำความสะอาด
    na_count = df.isna().sum()
    na_pct = (na_count / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({
        "column": df.columns,
        "missing_count": na_count.values,
        "missing_pct": na_pct.values,
    })
    missing_only = missing_summary[missing_summary["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    )
    print("\nColumns with missing values:")
    print(missing_only.to_string(index=False))

    # บันทึกไฟล์ส่งต่อให้ขั้นถัดไป
    df.to_csv(os.path.join(OUT_DIR, "ecg_raw.csv"), index=False)
    missing_summary.to_csv(os.path.join(OUT_DIR, "missing_summary.csv"), index=False)
    print("\nSaved -> results/ecg_raw.csv, results/missing_summary.csv")
