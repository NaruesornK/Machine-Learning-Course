import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # เซฟรูปลงไฟล์ได้เลยโดยไม่ต้องเด้งหน้าต่างกราฟ
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from sklearn.tree import DecisionTreeClassifier, plot_tree


# สร้างโฟลเดอร์ outputs เอาไว้เก็บรูปกราฟ .png
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("Dataset/eeg_dataset.csv")
X = df[["age", "gender", "time_of_day", "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]]
y = df["stress"]
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ฟังก์ชันที่ 1: วาดกราฟเส้นเทียบคะแนนชุดเรียน (Train) vs ข้อสอบ (Test) ตามความลึกต้นไม้
def plot_depth_curve():
    depths = [2, 3, 4, 5, 8, 12, 20, 38]
    train_scores = []
    test_scores = []

    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=42)
        m.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, m.predict(X_train)))
        test_scores.append(accuracy_score(y_test, m.predict(X_test)))

    plt.figure(figsize=(8, 5))
    plt.plot(depths, train_scores, "o-", label="Train Accuracy")
    plt.plot(depths, test_scores, "s--", label="Test Accuracy")
    plt.xlabel("max_depth (Tree Depth)")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree: Train vs Test Accuracy by Depth")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "1_depth_curve.png"), dpi=150)
    plt.close()
    print("Saved -> outputs/1_depth_curve.png")



# เรียกใช้งานฟังก์ชันวาดกราฟที่ 1
plot_depth_curve()


# เทรนโมเดล 2 ตัวที่ดีที่สุดจากไฟล์ 03 เก็บไว้ใช้วาดกราฟที่ 2, 3, 4
best_dt = DecisionTreeClassifier(
    criterion="entropy", max_depth=3, min_samples_leaf=1, min_samples_split=20, random_state=42
)
best_dt.fit(X_train, y_train)

best_rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)
best_rf.fit(X_train, y_train)


# ฟังก์ชันที่ 2: วาด Confusion Matrix เทียบ Decision Tree (จูนแล้ว) กับ Random Forest
def plot_confusion_matrix():
    labels = ["Low (0)", "Medium (1)", "High (2)"]
    cm_dt = confusion_matrix(y_test, best_dt.predict(X_test))
    cm_rf = confusion_matrix(y_test, best_rf.predict(X_test))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Decision Tree (Tuned, depth=3)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Random Forest (200 trees, depth=5)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "2_confusion_matrix.png"), dpi=150)
    plt.close()
    print("Saved -> outputs/2_confusion_matrix.png")

plot_confusion_matrix()



# ฟังก์ชันที่ 3: วาดกราฟแท่งดูว่าฟีเจอร์ไหนมีผลต่อการทายความเครียดมากที่สุด
def plot_feature_importance():
    imp = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values()

    plt.figure(figsize=(8, 5))
    imp.plot(kind="barh", color="teal")
    plt.xlabel("Importance Score")
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3_feature_importance.png"), dpi=150)
    plt.close()
    print("Saved -> outputs/3_feature_importance.png")


# ฟังก์ชันที่ 4: วาดรูปต้นไม้ Decision Tree ที่จูนแล้ว (ลึก 3 ชั้น) เพื่อดูเงื่อนไข if-else
def plot_decision_tree():
    plt.figure(figsize=(16, 8))
    plot_tree(
        best_dt,
        feature_names=X.columns,
        class_names=["Low", "Medium", "High"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Tuned Decision Tree (max_depth=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "4_decision_tree.png"), dpi=150)
    plt.close()
    print("Saved -> outputs/4_decision_tree.png")


plot_feature_importance()
plot_decision_tree()