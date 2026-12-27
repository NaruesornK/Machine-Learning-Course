# ML-03-Classification: ทายระดับความเครียดจากข้อมูล EEG ด้วย Decision Tree

ใบงานที่ 3 รายวิชา **Machine Learning (04-624-201)**  
โปรเจกต์นี้เป็นการสร้างโมเดล **Classification (การจำแนกประเภท)** เพื่อทายระดับความเครียด (`stress`: ต่ำ, กลาง, สูง) จากข้อมูลคลื่นสมอง EEG โดยใช้ **Decision Tree** เริ่มตั้งแต่เช็กข้อมูลดิบ เทรนโมเดลตั้งต้น ปรับจูนค่า ลองเทียบกับ **Random Forest** และวาดกราฟสรุปผล

---

## ขั้นตอนการทำงาน (Flowchart)

```mermaid
flowchart TD
    A["01_eda.py<br/>เช็กข้อมูลดิบ ดูค่าว่าง และความสมดุลของเฉลย"] --> B["02_baseline_tree.py<br/>แปลงข้อมูล แบ่ง 80/20 และเทรน Decision Tree ตัวแรก"]
    B --> C["03_train_tune.py<br/>ลองปรับความลึกต้นไม้, จูนหลายค่าพร้อมกัน, เทียบ Random Forest และเช็กความสัมพันธ์ข้อมูล"]
    C --> D["04_evaluate.py<br/>วาดและเซฟรูปกราฟวิเคราะห์ 4 ภาพลง outputs/"]
```

---

## ข้อมูลและการตั้งค่าการทดลอง

| รายการ | รายละเอียด |
| --- | --- |
| **ชุดข้อมูล** | [EEG Emotion and Stress Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) (`Dataset/eeg_dataset.csv`) |
| **จำนวนข้อมูล** | 2,000 แถว, 12 คอลัมน์, ไม่มีข้อมูลหาย (`0 NaN`) |
| **ข้อมูลที่ใช้ทาย (`X`)** | `age`, `gender`, `time_of_day`, `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` *(แปลงข้อความเพศและช่วงเวลาเป็นตัวเลข 0/1 ได้ทั้งหมด 8 คอลัมน์)* |
| **คอลัมน์ที่ตัดออก** | `subject_id`, `session_id` (เป็นแค่รหัสคน/รอบ ไม่ใช่คลื่นสมอง), `valence`, `arousal` (เป็นผลอารมณ์อื่น) |
| **เฉลยที่ต้องการทาย (`y`)** | `stress` 3 ระดับ: ไม่เครียด/ต่ำ (`0`: 645) · กลาง (`1`: 656) · สูง (`2`: 699) |
| **แบ่งชุดเรียน / ข้อสอบ** | 80% / 20% (1,600 / 400 แถว) โดยล็อกค่าสุ่ม (`random_state=42`) และให้สัดส่วนทั้ง 3 ระดับเท่ากัน |
| **โมเดลที่ใช้** | `DecisionTreeClassifier` (ตัวตั้งต้น และหลังจูน) เทียบกับ `RandomForestClassifier` (ต้นไม้ 200 ต้นช่วยกันโหวต) |
| **ตัววัดผล** | Accuracy, Precision, Recall, F1-score, Confusion Matrix และค่าความสัมพันธ์ (Correlation) |

---

## โครงสร้างไฟล์

```text
ML-03-Classification/
├── run_all.py                # สคริปต์รันทุกไฟล์เรียงลำดับ 01 -> 04
├── 01_eda.py                 # เช็กสุขภาพข้อมูลดิบ ค่าว่าง และช่วงตัวเลข
├── 02_baseline_tree.py       # แปลงข้อมูล แบ่ง 80/20 และเทรน Decision Tree ตัวแรก
├── 03_train_tune.py          # ปรับจูนพารามิเตอร์ + เทียบ Random Forest + เช็กความสัมพันธ์ข้อมูล
├── 04_evaluate.py            # วาดและเซฟรูปกราฟ 4 ภาพ
├── requirements.txt          # รายชื่อไลบรารีที่ใช้
├── Dataset/
│   └── eeg_dataset.csv       # ไฟล์ข้อมูลดิบ EEG
└── outputs/                  # รูปกราฟผลลัพธ์ (.png) ทั้งหมด 4 ภาพ
```

---

## ผลการทดลอง

| โมเดล | รายละเอียด | คะแนนชุดเรียน (Train) | คะแนนข้อสอบ (Test) | ความลึกต้นไม้ |
| --- | --- | ---: | ---: | ---: |
| **Decision Tree (ตัวตั้งต้น)** | ยังไม่ปรับแต่งค่าอะไร | 1.0000 | 0.3800 | 38 ชั้น |
| **Decision Tree (จำกัดลึก 20)** | ตั้ง `max_depth=20` | 0.7931 | 0.4000 | 20 ชั้น |
| **Decision Tree (จูนด้วย GridSearchCV)** | `entropy`, ลึก 3 ชั้น, `min_samples_split=20` (CV 5 รอบ = 0.3612) | — | 0.3600 | 3 ชั้น |
| **Random Forest (โมเดลเสริม)** | ต้นไม้ 200 ต้น, ลึก 5 ชั้น | — | **0.4100** | 5 ชั้น |

**หมายเหตุ:** เพิ่ม **Random Forest (200 ต้น)** เข้ามาเทียบเพราะ Decision Tree ต้นเดียวหลังจูนแล้วยังได้ 36% และเทไปทายคลาส `High` เกือบหมด ซึ่ง Random Forest ช่วยแยกทายได้ครบทั้ง 3 ระดับและทำคะแนนข้อสอบได้สูงสุดที่ **41.00%**

<table>
  <tr>
    <td align="center" width="50%"><img src="outputs/1_depth_curve.png" alt="Train vs Test Accuracy by Depth"></td>
    <td align="center" width="50%"><img src="outputs/2_confusion_matrix.png" alt="Confusion Matrix"></td>
  </tr>
  <tr>
    <td align="center"><b>คะแนนชุดเรียน vs ข้อสอบตามความลึกต้นไม้</b><br/>ยิ่งต้นไม้ลึก คะแนนชุดเรียนยิ่งพุ่งไป 100% แต่คะแนนข้อสอบนิ่งอยู่แถว 35–40%</td>
    <td align="center"><b>Confusion Matrix (เทียบ DT กับ RF)</b><br/>Decision Tree ต้นเดียวเทไปทาย High เกือบหมด (ไม่ทาย Low เลย) ส่วน Random Forest แยกทายได้ครบทั้ง 3 ระดับ</td>
  </tr>
</table>

---

## การปรับจูนและการวิเคราะห์สาเหตุ

| ค่าที่ปรับ | ค่าที่ทดลอง | ผลที่พบ |
| --- | --- | --- |
| `max_depth` (ความลึกสูงสุด) | `3, 5, 8, 12, 20, None` | ช่วยลดอาการท่องจำได้ชัดที่สุด ค่าที่นิ่งสุดจากการซ้อมสอบ 5 รอบคือ `3` |
| `criterion` (สูตรเลือกกิ่ง) | `gini`, `entropy` | `entropy` ได้คะแนนเฉลี่ยสูงกว่าเล็กน้อย |
| `min_samples_leaf` (ข้อมูลขั้นต่ำที่ปลายกิ่ง) | `1, 5, 10, 20` | ค่าที่ดีที่สุดคือ `1` |
| `min_samples_split` (ข้อมูลขั้นต่ำก่อนแตกกิ่ง) | `2, 10, 20` | ค่า `20` ช่วยกันไม่ให้แตกกิ่งย่อยเกินจำเป็น |

**ทำไมคะแนนสูงสุดถึงได้แค่ 41%? (วิเคราะห์จาก Correlation):**  
จากการเช็กค่าความสัมพันธ์ (**Correlation**) ระหว่างข้อมูลแต่ละคอลัมน์กับความเครียด พบว่าทุกตัวมีค่าใกล้ศูนย์หมดเลย (ตัวที่สูงที่สุดคือ `eeg_mean = -0.0483`, `eeg_min = -0.0289`, `eeg_max = 0.0232`, `eeg_std = -0.0126`, `age = -0.0078`)  
สรุปได้ว่าข้อจำกัดอยู่ที่ตัวชุดข้อมูลนี้มีเพียงค่าสรุปหยาบๆ 4 ตัว (`mean, std, max, min`) ทำให้แทบแยกความเครียดออกจากกันไม่ได้ ต่างจากข้อมูลคลื่นสมองดิบที่สามารถแยกย่านความถี่ (เช่น Alpha, Beta, Theta) ออกมาวิเคราะห์ได้ละเอียดกว่า

<table>
  <tr>
    <td align="center" width="50%"><img src="outputs/3_feature_importance.png" alt="Feature Importance"></td>
    <td align="center" width="50%"><img src="outputs/4_decision_tree.png" alt="Tuned Decision Tree"></td>
  </tr>
  <tr>
    <td align="center"><b>ความสำคัญของแต่ละคอลัมน์ (Random Forest)</b><br/>ค่าคลื่นสมอง 4 ตัวและอายุมีผลใกล้เคียงกัน ส่วนเพศและช่วงเวลามีผลน้อยมาก</td>
    <td align="center"><b>โครงสร้างต้นไม้ Decision Tree (ลึก 3 ชั้น)</b><br/>แสดงเงื่อนไข if-else ที่โมเดลคิดเอง จะเห็นว่าข้อมูลส่วนใหญ่ (1,451 แถว) ยังปนกันอยู่ทั้ง 3 ระดับ</td>
  </tr>
</table>

---

## เครื่องมือที่ใช้

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## วิธีติดตั้งและรันโปรแกรม

พัฒนาและทดสอบบน **Python 3.15** (รองรับ Python 3.10 ขึ้นไป) รันคำสั่งใน PowerShell จากโฟลเดอร์ `ML-03-Classification/`:

### 1. สร้างกล่องเก็บไลบรารี (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. ลงไลบรารี
```powershell
pip install -r requirements.txt
```

### 3. รันโปรแกรมทั้งหมด
```powershell
python run_all.py
```
*(หรือรันแยกทีละไฟล์ตั้งแต่ `python 01_eda.py` ถึง `python 04_evaluate.py` ก็ได้)*

---

## สรุปผล (Summary)

โมเดล Decision Tree ตัวตั้งต้นเกิด Overfitting (ลึก 38 ชั้น, Train 100%, Test 38%, F1 = 0.38) หลังจูนด้วย GridSearchCV เหลือ 3 ชั้น อาการ Overfitting หายไป (`CV = 36.12%`, `Test = 36.00%`) และเมื่อลองเพิ่ม Random Forest (200 ต้น) ช่วยแยกทายได้ครบทั้ง 3 ระดับและได้คะแนนสูงสุดที่ **41.00%** ส่วนสาเหตุที่คะแนนไม่สูงมาจากข้อจำกัดของชุดข้อมูลที่ค่าความสัมพันธ์ (Correlation) กับความเครียดใกล้ศูนย์ทุกฟีเจอร์

## เอกสารอ้างอิง (References)
1. Kaggle Dataset: *EEG Emotion and Stress Recognition Dataset* (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`)
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
