import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier


# Code ชุดเดียวกับ 02 เอามาใช้เพราะชุด 02 ไม่ได้กำหนด ความลึกของต้นไม้ 
df = pd.read_csv("Dataset/eeg_dataset.csv")
X = df[["age", "gender", "time_of_day", "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]]
y = df["stress"]
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



# 1.ลองจำกัดความลึกของต้นไม้ทีละค่า เพราะไฟล์ 02 ไม่ได้จำกัดความลึกจนเกิด Overfitting
print("ความลึก (max_depth) | คะแนนชุดเรียน (Train) | คะแนนข้อสอบ (Test)")
print("-" * 62)

for depth in [2, 3, 4, 5, 8, 12, 20, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{str(depth):>19} | {train_acc:>21.4f} | {test_acc:>18.4f}")




# 2.ลองจำกัดความลึกอย่างเดียวแล้วคะแนนยังใกล้เคียงเดิม เลยลองใช้ GridSearchCV ปรับหลายพารามิเตอร์พร้อมกัน
param_grid = {
    "criterion": ["gini", "entropy"],       # สูตรคำนวณการแตกกิ่ง
    "max_depth": [3, 5, 8, 12, 20, None],   # ความลึกสูงสุดของต้นไม้
    "min_samples_leaf": [1, 5, 10, 20],     # จำนวนข้อมูลขั้นต่ำในแต่ละใบ
    "min_samples_split": [2, 10, 20],       # จำนวนข้อมูลขั้นต่ำก่อนแตกกิ่ง
}
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,                # แบ่งชุดเรียนซ้อมสอบ 5 รอบเพื่อวัดความนิ่ง
    scoring="accuracy",  # เลือกชุดที่คะแนน Accuracy เฉลี่ยสูงสุด
    n_jobs=-1            # ใช้ทุกแกน CPU ช่วยคำนวณให้เร็วขึ้น
)
grid.fit(X_train, y_train)

best_dt = grid.best_estimator_
print("\n=== ผลจูน Decision Tree (GridSearchCV) ===")
print("ค่าพารามิเตอร์ที่ดีที่สุด:", grid.best_params_)
print(f"คะแนนซ้อมสอบเฉลี่ย (CV Accuracy): {grid.best_score_:.4f}")
print(f"คะแนนข้อสอบจริง   (Test Accuracy): {accuracy_score(y_test, best_dt.predict(X_test)):.4f}")


# 3. ลองใช้ Random Forest (ต้นไม้ 200 ต้นช่วยกันโหวต) เพื่อเช็กว่าที่คะแนนต่ำเป็นที่โมเดลหรือเป็นที่ข้อมูล
rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_test_acc = accuracy_score(y_test, rf.predict(X_test))

print("\n=== เทียบกับโมเดลเสริม (Random Forest 200 ต้น) ===")
print(f"Random Forest Test Accuracy: {rf_test_acc:.4f}")

# 4. เช็กค่าความสัมพันธ์ (Correlation) ของแต่ละฟีเจอร์กับความเครียด (ใกล้ 0 = แทบไม่เกี่ยวกันเลย)
print("\n=== ค่าความสัมพันธ์ของแต่ละฟีเจอร์กับ stress (Correlation) ===")
corr = df.corr(numeric_only=True)["stress"].drop("stress").sort_values(key=abs, ascending=False)
print(corr.round(4))
