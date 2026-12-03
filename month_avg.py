from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
ASSETS = ["SPY", "QQQ"]

for ticker in ASSETS:
    # 1. โหลดข้อมูลรายวัน โดยตั้งคอลัมน์ Date เป็น Index
    file_path = DATA_DIR / f"{ticker}_daily.csv"
    df = pd.read_csv(file_path, index_col="Date", parse_dates=True)

    # 2. จัดกลุ่มตามสิ้นเดือน ("ME") และหาค่าเฉลี่ย (.mean())
    df_monthly_mean = df.resample("ME").mean()

    # (ทางเลือก) หากต้องการให้ Index แสดงเป็น "ปี-เดือน" (เช่น 2005-01) แทนวันที่สิ้นเดือน ให้เปิดใช้บรรทัดด้านล่างนี้:
    # df_monthly_mean.index = df_monthly_mean.index.to_period("M")

    # 3. แสดงตัวอย่างผลลัพธ์และบันทึกไฟล์
    print(f"\n=== ค่าเฉลี่ยรายเดือน: {ticker} ===")
    print(df_monthly_mean.head())

    out_path = DATA_DIR / f"{ticker}_monthly_mean.csv"
    df_monthly_mean.to_csv(out_path)
    print(f"บันทึกไฟล์แล้ว: {out_path}")