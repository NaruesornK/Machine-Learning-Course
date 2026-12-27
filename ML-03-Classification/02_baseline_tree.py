import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("Dataset/eeg_dataset.csv")

# แยกข้อมูลที่ใช้ทาย (X) ออกจากเฉลยความเครียด (y)
X = df[["age", "gender", "time_of_day", "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]]
y = df["stress"]

# แปลงคอลัมน์ข้อความ (gender, time_of_day) เป็นตัวเลข 0/1
X = pd.get_dummies(X, drop_first=True)
print("ขนาดของ X หลังแปลงเป็นตัวเลข:", X.shape)
print("\nตัวอย่าง X 5 แถวแรก (สังเกตคอลัมน์ใหม่ที่แปลงจากข้อความ):")
print(X.head())



# แบ่งข้อมูลเป็นชุดเรียน 80% (1,600 แถว) และข้อสอบ 20% (400 แถว)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,              # แบ่ง 20% (0.2) เป็นข้อสอบ,Test  ที่เหลือ 80% (0.8) เป็นชุดเรียน ,Train
    random_state=42,            # random_state=42 คือล็อกค่าสุ่มให้ได้ชุดเดิมทุกครั้ง 
    stratify=y                  # stratify=y คือบังคับให้สัดส่วนระดับความเครียด 0, 1, 2 ในชุดเรียนและข้อสอบเท่ากัน
)
print("\nขนาดชุดเรียน (X_train):", X_train.shape)
print("ขนาดข้อสอบ  (X_test) :", X_test.shape)



# สร้างโมเดลต้นไม้ตัดสินใจแบบยังไม่ปรับแต่งค่าอะไร แล้วสั่งให้เริ่มเรียนจากชุดเรียน 80%
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# ให้โมเดลลองทายทั้งชุดเรียนและชุดข้อสอบ เพื่อดูว่าเป็นการท่องจำ หรือ Overfitting เกินไปไหม
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print(f"\nความลึกต้นไม้ (Depth): {model.get_depth()} ชั้น")
print(f"คะแนนชุดเรียน (Train Accuracy): {accuracy_score(y_train, train_pred):.4f}")
print(f"คะแนนข้อสอบ  (Test  Accuracy): {accuracy_score(y_test, test_pred):.4f}")
print("\n=== คะแนนละเอียดแยกตามระดับความเครียด (Test Set) ===")
print(classification_report(y_test, test_pred))
