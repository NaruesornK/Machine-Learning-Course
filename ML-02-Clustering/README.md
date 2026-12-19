# ML-02-Clustering: การจัดกลุ่มข้อมูลคลื่นไฟฟ้าหัวใจ (ECG Clustering)

โปรเจกต์ใบงานที่ 2 รายวิชา **Machine Learning (04-624-201)** ภาควิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มหาวิทยาลัยเทคโนโลยีราชมงคลธัญบุรี (RMUTT)

โปรเจกต์นี้ศึกษาหลักการทำงานและเขียนโปรแกรมภาษา Python สำหรับ **การจัดกลุ่ม (Clustering)** ข้อมูลสัญญาณไฟฟ้าหัวใจ (**Electrocardiogram: ECG**) ด้วยอัลกอริทึม **K-Means** ครอบคลุมตั้งแต่การโหลดข้อมูล การจัดการข้อมูลไม่สมบูรณ์ การปรับมาตราส่วน การหาจำนวนกลุ่มที่เหมาะสม การประเมินประสิทธิภาพ การปรับจูนพารามิเตอร์ และการแสดงผลด้วยแผนภาพ

---

## 1. ความสำคัญของการจัดกลุ่ม (Importance of Clustering)

**การจัดกลุ่ม (Clustering)** เป็นเทคนิคการเรียนรู้แบบไม่มีผู้สอน (*Unsupervised Learning*) ที่มุ่งเน้นการค้นหาโครงสร้างหรือรูปแบบที่ซ่อนอยู่ในข้อมูล โดยจัดกลุ่มตัวอย่างที่มีคุณลักษณะ (Features) คล้ายคลึงกันให้อยู่ในกลุ่มเดียวกัน และแยกตัวอย่างที่มีลักษณะแตกต่างกันออกจากกันโดยไม่จำเป็นต้องใช้ป้ายกำกับ (Labels) ในขั้นตอนการฝึกแบบจำลอง

การจัดกลุ่มมีความสำคัญอย่างยิ่งต่อการวิเคราะห์และจำแนกพฤติกรรมในงานจริงหลากหลายด้าน ได้แก่:
- **สัญญาณไฟฟ้าสมอง (EEG):** จัดกลุ่มรูปแบบคลื่นสมองเพื่อแยกภาวะปกติ ภาวะเครียด หรือภาวะชัก (Seizure)
- **สัญญาณไฟฟ้าหัวใจ (ECG):** จัดกลุ่มลักษณะจังหวะการเต้นและรูปคลื่นหัวใจ เพื่อช่วยคัดกรองภาวะหัวใจเต้นปกติกับภาวะหัวใจผิดปกติ (เช่น หัวใจเต้นผิดจังหวะ หรือหัวใจล้มเหลว)
- **เครื่องจักรอุตสาหกรรม:** จัดกลุ่มรูปแบบการสั่นสะเทือน อุณหภูมิ หรือกระแสไฟฟ้าของเครื่องจักร เพื่อตรวจจับพฤติกรรมผิดปกติและวางแผนการบำรุงรักษาเชิงพยากรณ์ (Predictive Maintenance)
- **การใช้พลังงานไฟฟ้า:** จัดกลุ่มพฤติกรรมการใช้ไฟฟ้าของผู้ใช้ตามช่วงเวลา เพื่อวางแผนจัดการโหลดไฟฟ้าและออกแบบมาตรการประหยัดพลังงาน

### กระบวนการเรียนรู้และการประเมินผลของแบบจำลอง
- **กระบวนการเรียนรู้ (K-Means):** กำหนดจำนวนกลุ่ม `k` → สร้างจุดศูนย์กลางเริ่มต้น (Centroids) → จัดข้อมูลแต่ละจุดเข้าสู่กลุ่มที่มีระยะห่าง (Euclidean Distance) ใกล้จุดศูนย์กลางมากที่สุด → อัปเดตจุดศูนย์กลางใหม่ด้วยค่าเฉลี่ยของสมาชิกในกลุ่ม → ทำซ้ำจนจุดศูนย์กลางไม่เปลี่ยนแปลง (Converge)
- **การประเมินผล:**
  - **ตัวชี้วัดภายใน (Internal Metrics — ไม่ใช้ป้ายกำกับ):** *Silhouette Score* (ยิ่งเข้าใกล้ 1 ยิ่งดี), *Davies-Bouldin Index* (ยิ่งต่ำยิ่งดี), และ *Calinski-Harabasz Index* (ยิ่งสูงยิ่งดี)
  - **ตัวชี้วัดภายนอก (External Metrics — ใช้เมื่อมีป้ายกำกับจริงสำหรับตรวจสอบ):** *Adjusted Rand Index (ARI)*, *Normalized Mutual Information (NMI)*, และ *Purity* เพื่อวัดว่ากลุ่มที่จัดได้สอดคล้องกับภาวะจริงมากน้อยเพียงใด

---

## 2. ผังงานแสดงขั้นตอนการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A(["เริ่มต้น (Start)"]) --> B["Step 1: โหลดข้อมูลดิบ (load_data.py)<br/>ECG-Dataset/ECGCvdata.csv (1,200 แถว, 56 คอลัมน์)"]
    B --> C["Step 2: เตรียมข้อมูล (preprocess.py)<br/>ตัด 7 คอลัมน์ที่ข้อมูลหาย > 50%<br/>เติมค่ากลาง (Median) 2 คอลัมน์ที่หาย <= 50%<br/>ได้ 47 ฟีเจอร์สมบูรณ์ (0 NaN)"]
    C --> D["Step 3.1: ปรับมาตราส่วนข้อมูล<br/>StandardScaler (Mean = 0, Std = 1)"]
    D --> E["Step 3.2: หาค่า k ที่เหมาะสม (k_mean.py)<br/>Elbow Method (Inertia) & Silhouette Score (k = 2..10)"]
    E --> F["Step 3.3: ฝึกแบบจำลอง K-Means<br/>k = 4 (4 ภาวะหัวใจ) และ k = 2 (ปกติ vs ผิดปกติ)<br/>ลดมิติเป็น 2D ด้วย PCA เพื่อแสดงผล"]
    F --> G["Step 4: ประเมินประสิทธิภาพ (evaluation.py)<br/>Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>ARI, NMI, Purity และ Crosstab"]
    G --> H["Step 5: ปรับจูนพารามิเตอร์ (tune_kmean.py)<br/>Grid Search 540 รูปแบบ (Scaler, k, init, n_init, max_iter, algorithm)<br/>ทดสอบความเสถียร 10 Random Seeds"]
    H --> I["Step 6: แสดงผลด้วยกราฟ (plot_result.py)<br/>บันทึกไฟล์ .csv ใน results/ และ .png ใน figures/"]
    I --> J(["สิ้นสุด (End)"])
```

---

## 3. ข้อมูลนำเข้าและการตั้งค่าการทดลอง (Dataset & Experiment Setup)

| รายการ (Setting) | รายละเอียด (Value) |
| --- | --- |
| **ชุดข้อมูล (Dataset)** | [ECG of Cardiac Ailments Dataset (Kaggle)](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) (`ECGCvdata.csv`) |
| **จำนวนตัวอย่าง** | 1,200 รายการ แบ่ง 4 กลุ่มเท่ากัน (กลุ่มละ 300 รายการ) |
| **ป้ายกำกับภาวะหัวใจ (`ECG_signal`)** | `AFF` (Atrial Fibrillation) · `ARR` (Arrhythmia) · `CHF` (Congestive Heart Failure) · `NSR` (Normal Sinus Rhythm) |
| **คุณลักษณะเริ่มต้น** | 54 ฟีเจอร์เชิงตัวเลข (อัตราการเต้นหัวใจ, ระยะช่วงคลื่น P/QRS/ST/T, ระยะห่าง-มุม-ความชันของคลื่น, และค่า HRV เช่น RRmean, SDRR, RMSSD) |
| **การจัดการข้อมูลไม่สมบูรณ์** | ตัด 7 คอลัมน์ที่มีค่าว่าง > 50% (`QRtoQSdur`, `RStoQSdur`, `PQRang`, `QRSang`, `RSTang`, `QRslope`, `RSslope`) และเติมค่ามัธยฐาน (Median) ใน 2 คอลัมน์ที่มีค่าว่าง <= 50% (`PonPQang`, `STToffang`) → เหลือ **47 ฟีเจอร์สมบูรณ์ (0 NaN)** โดยคงไว้ครบทั้ง 1,200 แถว |
| **การปรับมาตราส่วน (Scaling)** | `StandardScaler` (Mean = 0, Std = 1) และเปรียบเทียบกับ `MinMaxScaler`, `RobustScaler` |
| **อัลกอริทึมหลัก** | K-Means (`init="k-means++"`, `n_init=10`, `random_state=42`) |
| **แบบจำลองที่ทดลอง** | `k = 4` (เทียบ 4 ภาวะหัวใจ) และ `k = 2` (เทียบปกติ `NSR` vs ผิดปกติ `AFF/ARR/CHF`) |
| **การเลือกค่า `k`** | Elbow Method (Inertia/WCSS) + Silhouette Score สำหรับ `k = 2..10` |
| **การแสดงผล 2 มิติ** | PCA ลดมิติจาก 47 ฟีเจอร์ → 2D (`PC1 = 53.1%`, `PC2 = 19.2%`, รวม **72.3%** ของความแปรปรวนทั้งหมด) |

---

## 4. โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันทั้งโปรเจกต์ตั้งแต่ Step 1 ถึง Step 6
├── load_data.py          # Step 1: โหลด ECGCvdata.csv -> results/ecg_raw.csv, missing_summary.csv
├── preprocess.py         # Step 2: จัดการค่าว่าง + คัดกรองฟีเจอร์ -> results/ecg_features.csv
├── k_mean.py             # Step 3: StandardScaler + Elbow + K-Means (k=4, k=2) + PCA -> results/cluster_result.csv
├── evaluation.py         # Step 4: คำนวณตัวชี้วัดภายในและภายนอก -> results/evaluation.csv, crosstab_*.csv
├── tune_kmean.py         # Step 5: Grid Search 540 รูปแบบ + ทดสอบเสถียรภาพ 10 seeds -> results/tuning_*.csv
├── plot_result.py        # Step 6: สร้างกราฟทั้งหมด -> figures/*.png
├── requirements.txt      # ไลบรารี Python ที่ต้องใช้
├── README.md             # เอกสารอธิบายการใช้งาน ผังงาน และสรุปผลการทดลอง
├── ECG-Dataset/          # โฟลเดอร์วางไฟล์ ECGCvdata.csv ที่ดาวน์โหลดจาก Kaggle
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # รูปกราฟผลลัพธ์ .png ทั้งหมด (12 ภาพ)
```

---

## 5. ผลการทดลองและการประเมินประสิทธิภาพ (Experimental Results)

### 5.1 ภาพรวมข้อมูลและการกระจายตัวของคุณลักษณะ

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/1_data_overview.png" alt="Class distribution and missing values"></td>
    <td align="center" width="50%"><img src="figures/2_feature_boxplot.png" alt="Key ECG feature distributions"></td>
  </tr>
  <tr>
    <td align="center"><b>ภาพที่ 1:</b> สัดส่วนข้อมูลทั้ง 4 กลุ่ม (กลุ่มละ 300) และร้อยละค่าว่างก่อนทำความสะอาด</td>
    <td align="center"><b>ภาพที่ 2:</b> การกระจายตัวของฟีเจอร์ ECG สำคัญแยกตามภาวะหัวใจ</td>
  </tr>
</table>

### 5.2 การหาจำนวนกลุ่มที่เหมาะสม (Elbow Method & Silhouette Score)

- ค่า Inertia ลดลงอย่างรวดเร็วในช่วง `k = 2` ถึง `k = 4` (จาก `33,654` → `22,889`) ก่อนเริ่มชะลอตัวลง
- ค่า Silhouette สูงสุดที่ `k = 2` (`0.3763`) รองลงมาคือ `k = 6` (`0.3301`) และ `k = 3` (`0.3282`)

<p align="center">
  <img src="figures/3_elbow.png" alt="Elbow method and Silhouette score" width="65%">
</p>

### 5.3 ประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

| แบบจำลอง (Model) | เปรียบเทียบกับ | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Purity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **K-Means, k = 4** | 4 ภาวะหัวใจ (`AFF/ARR/CHF/NSR`) | 0.3068 | 1.3193 | 583.66 | **0.4597** | **0.5809** | **0.6825** |
| **K-Means, k = 2** | ปกติ (`NSR`) vs ผิดปกติ | **0.3763** | **1.1000** | **809.70** | 0.0358 | 0.2249 | 0.7500 |

#### ตาราง Crosstab เปรียบเทียบป้ายกำกับจริงกับกลุ่มของ K-Means (`k = 4`)

| True Label \ Cluster | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 | รวม |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AFF** (Atrial Fibrillation) | 165 | 0 | 0 | 135 | 300 |
| **ARR** (Arrhythmia) | 93 | **186** | 0 | 21 | 300 |
| **CHF** (Congestive Heart Failure) | 198 | 0 | 0 | 102 | 300 |
| **NSR** (Normal Sinus Rhythm) | 0 | 0 | **300** | 0 | 300 |

#### ลักษณะเด่นของแต่ละกลุ่ม (Cluster Profiles จากค่าศูนย์กลาง `cluster_centers.csv`)

| Cluster | จำนวน | กลุ่มภาวะหลักที่พบ | ค่าเฉลี่ยฟีเจอร์สำคัญ (`hbpermin`, `QRSseg`, `RRmean`, `SDRR`, `RMSSD`) |
| :---: | ---: | --- | --- |
| **Cluster 0** | 456 | ผสม `CHF` (198) + `AFF` (165) + `ARR` (93) | `hbpermin ≈ 83.2`, `QRSseg` แคบมาก (`0.015 s`), `RRmean ≈ 208.8`, `SDRR ≈ 30.8` |
| **Cluster 1** | 186 | **`ARR` ล้วน 100%** (186/186) | `hbpermin` ต่ำสุด (`73.0`), `QRSseg` กว้างสุด (`0.085 s`), `RRmean` สูงสุด (`311.6`), `SDRR` สูงสุด (`61.3` — จังหวะแปรปรวนสูงมาก) |
| **Cluster 2** | 300 | **`NSR` ล้วน 100%** (300/300) | `hbpermin ≈ 82.6`, `QRSseg ≈ 0.055 s`, `RRmean` ต่ำสุด (`95.4`), `SDRR` ต่ำสุด (`12.4` — จังหวะสม่ำเสมอที่สุด) |
| **Cluster 3** | 258 | ผสม `AFF` (135) + `CHF` (102) + `ARR` (21) | `hbpermin` สูงสุด (`85.0`), `QRSseg` กว้าง (`0.073 s`), `RRmean ≈ 191.1`, `SDRR ≈ 31.7` |

<table>
  <tr>
    <td align="center" width="60%"><img src="figures/4_cluster_pca_k4.png" alt="PCA true label vs K-Means k=4"></td>
    <td align="center" width="40%"><img src="figures/6_crosstab_k4.png" alt="Crosstab heatmap k=4"></td>
  </tr>
  <tr>
    <td align="center"><b>ภาพที่ 4:</b> PCA 2D เปรียบเทียบป้ายกำกับจริงกับผล K-Means (k = 4)</td>
    <td align="center"><b>ภาพที่ 5:</b> Heatmap แสดงความสอดคล้อง (Cluster 2 แยก NSR ได้ 300/300)</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/5_cluster_pca_k2.png" alt="PCA K-Means k=2"></td>
    <td align="center" width="50%"><img src="figures/8_evaluation.png" alt="Evaluation metrics comparison"></td>
  </tr>
  <tr>
    <td align="center"><b>ภาพที่ 6:</b> ผลการจัดกลุ่มเมื่อ k = 2 (แยกตามความต่างของกลุ่ม ARR เป็นหลัก)</td>
    <td align="center"><b>ภาพที่ 7:</b> เปรียบเทียบคะแนนประเมินประสิทธิภาพ k = 4 vs k = 2</td>
  </tr>
</table>

---

### 5.4 การปรับจูนพารามิเตอร์และทดสอบความเสถียร (Fine-Tuning & Stability)

ทดสอบ Grid Search ทั้งหมด **540 รูปแบบ** (`3 scalers × 5 k × 2 init × 3 n_init × 3 max_iter × 2 algorithm`) และทดสอบความเสถียร 10 Random Seeds:

| พารามิเตอร์ | ค่าที่ทดลอง | ผลกระทบต่อผลลัพธ์ |
| --- | --- | --- |
| `scaler` | `standard`, `minmax`, `robust` | `MinMaxScaler` ให้ค่า Silhouette สูงสุด แต่ `StandardScaler` (`k = 4`) ให้ค่า **ARI สูงสุด (0.4597)** และแยก `NSR` ได้ 100% |
| `n_clusters (k)` | `2, 3, 4, 5, 6` | `k = 2` ได้ Silhouette สูงสุด แต่ยังไม่แยก `NSR` ออกจากกลุ่มโรค ส่วน `k = 4` ตรงกับ 4 ภาวะหัวใจและแยก `NSR` ได้สมบูรณ์ |
| `n_init` | `1, 10, 20` | **มีผลต่อความเสถียรมากที่สุด:** `n_init = 1` ค่า Inertia แกว่งสูง (`std ≈ 465–588`) และ ARI เฉลี่ยเหลือ ~0.27–0.31 แต่เมื่อ `n_init >= 10` ค่าแกว่งลดเหลือ `std < 0.13` และ ARI เสถียรที่ `0.457` |
| `init` | `k-means++`, `random` | `k-means++` ให้ผลเฉลี่ยดีกว่าเมื่อ `n_init = 1` และเมื่อ `n_init >= 10` ทั้งสองแบบลู่เข้าผลลัพธ์เดียวกัน |
| `max_iter` | `10, 100, 300` | `100` รอบเพียงพอสำหรับการลู่เข้าของชุดข้อมูลนี้ |
| `algorithm` | `lloyd`, `elkan` | ให้ผลการจัดกลุ่มและค่าตัวชี้วัดเหมือนกันทุกประการ |

> **ข้อค้นพบสำคัญจากการปรับจูน:** การเลือกโมเดลจากค่า Silhouette สูงสุดเพียงอย่างเดียว (`random`, `n_init = 1` ได้ Silhouette `0.3364`) กลับติด Local Minimum ทำให้ค่า ARI ลดลงจาก `0.4597` เหลือ `0.3693` สะท้อนว่า **ค่า Silhouette ที่สูงกว่าไม่ได้หมายความว่ากลุ่มจะตรงกับภาวะทางการแพทย์จริงเสมอไป** การใช้ `StandardScaler` + `k-means++` + `n_init >= 10` จึงเหมาะสมและเสถียรที่สุด

<table>
  <tr>
    <td align="center" width="55%"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler and k"></td>
    <td align="center" width="45%"><img src="figures/11_tuning_stability.png" alt="Stability over 10 seeds"></td>
  </tr>
  <tr>
    <td align="center"><b>ภาพที่ 8:</b> ผลของ Scaler และค่า k ต่อ Silhouette, ARI และ Purity</td>
    <td align="center"><b>ภาพที่ 9:</b> ความเสถียรของ `init` และ `n_init` ตลอด 10 Random Seeds</td>
  </tr>
</table>

---

## 6. อภิปรายผล ข้อจำกัด และแนวทางการประยุกต์ใช้งาน

### สรุปผลการทดลองและผลลัพธ์ที่ได้รับ
- แบบจำลอง **K-Means (`k = 4`, `StandardScaler`)** สามารถแยกกลุ่มสัญญาณหัวใจปกติ (**NSR**) ออกจากกลุ่มโรคหัวใจทั้ง 3 ชนิดได้อย่างสมบูรณ์แบบ **300 จาก 300 รายการ (100% Purity สำหรับ Normal vs Abnormal)** โดยไม่ได้ใช้ป้ายกำกับในการฝึก
- สามารถแยกกลุ่มย่อยของ **ARR (Arrhythmia)** ที่มีค่าความแปรปรวนจังหวะหัวใจ (`SDRR`, `RMSSD`) และความกว้างคลื่น `QRSseg` สูงออกเป็น Cluster 1 ได้อย่างบริสุทธิ์ **186/186 รายการ**
- กลุ่ม **AFF** และ **CHF** มีคุณลักษณะบางส่วนซ้อนทับกันในพื้นที่ฟีเจอร์ จึงถูกจัดรวมกันใน Cluster 0 และ Cluster 3 ทำให้ Purity รวม 4 กลุ่มอยู่ที่ **68.25%** (`ARI = 0.4597`, `NMI = 0.5809`)

### ข้อจำกัดของวิธีการ
1. **ต้องกำหนดค่า `k` ล่วงหน้า:** K-Means ไม่สามารถหาจำนวนกลุ่มที่แท้จริงเองได้ และค่า `k` ที่ให้ Silhouette สูงสุด (`k = 2`) ไม่จำเป็นต้องตรงกับจำนวนกลุ่มโรคจริง (`k = 4`)
2. **สมมติฐานรูปทรงกลุ่มแบบทรงกลม:** K-Means วัดระยะห่างแบบ Euclidean จึงแยกกลุ่มที่ซ้อนทับกันหรือไม่เป็นทรงกลม (เช่น `AFF` กับ `CHF`) ได้ไม่ดีเท่าที่ควร
3. **ความอ่อนไหวต่อค่าผิดปกติ (Outliers) และข้อมูลสูญหาย:** ต้องตัดฟีเจอร์ที่หายเกิน 50% ออก ซึ่งอาจทำให้สูญเสียข้อมูลความชัน/มุมของคลื่น `QRS` ที่มีประโยชน์ต่อการแยก `AFF` กับ `CHF`

### แนวทางการประยุกต์ใช้งานและพัฒนาต่อ
- **การคัดกรองเบื้องต้น (Anomaly/Pre-Screening):** ใช้จัดกลุ่มสัญญาณ ECG จากอุปกรณ์สวมใส่ (Smartwatch / Wearable ECG) เพื่อแจ้งเตือนเบื้องต้นเมื่อสัญญาณเบี่ยงเบนออกจากกลุ่ม `NSR` ปกติ
- **แนวทางพัฒนาต่อ:** ทดลองคัดเลือกฟีเจอร์ที่สำคัญ (Feature Selection / PCA ก่อนจัดกลุ่ม) หรือเปรียบเทียบกับอัลกอริทึมอื่น เช่น **Gaussian Mixture Model (GMM)**, **Hierarchical Clustering**, และ **DBSCAN** เพื่อแยกกลุ่ม `AFF` กับ `CHF` ให้ชัดเจนยิ่งขึ้น

---

## 7. วิธีติดตั้งและรันโปรแกรม (Installation & Usage)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

รันคำสั่งต่อไปนี้ใน PowerShell จากโฟลเดอร์ `ML-02-Clustering/`:

### 1. สร้าง Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. เตรียมชุดข้อมูล
ดาวน์โหลดไฟล์ `ECGCvdata.csv` จาก [Kaggle: ECG of Cardiac Ailments Dataset](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) แล้วนำไปวางที่:
```text
ECG-Dataset/ECGCvdata.csv
```

### 4. รันโปรแกรมทั้งหมด
```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```
เมื่อรันเสร็จ ไฟล์ตารางผลลัพธ์จะถูกบันทึกไว้ในโฟลเดอร์ `results/` และรูปกราฟทั้งหมดในโฟลเดอร์ `figures/`

---

## เอกสารอ้างอิง (References)

1. Kaggle Dataset: *ECG of Cardiac Ailments Dataset* (`akki2703/ecg-of-cardiac-ailments-dataset`) — รวบรวมสัญญาณ ECG จากฐานข้อมูล PhysioNet (MIT-BIH Arrhythmia, MIT-BIH Atrial Fibrillation, BIDMC Congestive Heart Failure, MIT-BIH Normal Sinus Rhythm)
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
3. ตัวอย่างโครงสร้างรายวิชา Machine Learning (04-624-201), ภาควิชาวิศวกรรมคอมพิวเตอร์ มหาวิทยาลัยเทคโนโลยีราชมงคลธัญบุรี ([aproot-en/Machine-Learning](https://github.com/aproot-en/Machine-Learning))
