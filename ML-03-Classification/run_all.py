import subprocess
import sys

# รายชื่อไฟล์ทั้งหมดที่จะรันเรียงตามลำดับ
files = [
    "01_eda.py",
    "02_baseline_tree.py",
    "03_train_tune.py",
    "04_evaluate.py",
]

for f in files:
    print(f"\n========== Running {f} ==========")
    # สั่งให้ Python ตัวปัจจุบัน (.venv) รันทีละไฟล์ ถ้าไฟล์ไหนพังให้หยุดทันที (check=True)
    subprocess.run([sys.executable, f], check=True)

print("\nDone! รูปกราฟทั้งหมดถูกเซฟไว้ในโฟลเดอร์ outputs/ เรียบร้อยแล้ว")