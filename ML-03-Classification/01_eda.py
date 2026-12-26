import pandas as pd

df = pd.read_csv("Dataset/eeg_dataset.csv")

print("ขนาดตาราง (แถว, คอลัมน์):", df.shape)
print("\n5 แถวแรก:")
print(df.head())
print("\nจำนวนคนไม่เครียด (0) vs เครียด (1):")
print(df["stress"].value_counts())