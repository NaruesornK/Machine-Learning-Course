import pandas as pd

df = pd.read_csv("Dataset/eeg_dataset.csv")

print("ขนาดตาราง (แถว, คอลัมน์):", df.shape)
print("\n5 แถวแรก:")
print(df.head())
print("\nจำนวนคนไม่เครียด (0) vs เครียดกลาง (1) vs เครียดสูง (2):")
print(df["stress"].value_counts())

#เช็คข้อมูล มีข้อมูลหาย หรือช่องว่างไหม
print("\nจำนวนค่าว่างแต่ละคอลัมน์:")
print(df.isna().sum())

#เช็กดูว่าตัวเลขในตารางมีค่าแปลกๆ ไหม (เช่น อายุติดลบ ค่ากระโดดสูงผิดปกติ หรือเลขซ้ำกันทั้งคอลัมน์)
print("\nค่าสถิติเบื้องต้น (min / mean / max):")
print(df.describe().round(2))