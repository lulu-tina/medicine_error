# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 資料載入與前處理
"""
import glob
import io
import re

import numpy as np
import pandas as pd

WEEK_MAP = {
    "Monday": "星期一", "Tuesday": "星期二", "Wednesday": "星期三",
    "Thursday": "星期四", "Friday": "星期五", "Saturday": "星期六", "Sunday": "星期日",
}

_ERROR_COLS = [
    "開藥日", "領藥號",
    "對的藥品", "錯的藥品",
    "對的藥品代碼", "錯的藥品代碼",
    "調劑人員代碼", "調劑人員", "扣庫別",
    "錯誤狀態", "錯誤原因", "錯誤類型",
]

# 選填欄位：部分月份檔案可能沒有這些欄位，讀取前需先偵測是否存在
_ERROR_COLS_OPTIONAL = ["對的數量", "錯的數量"]


# ─────────────────────────────────────────────────────────────────────────────
# 調劑錯誤資料
# ─────────────────────────────────────────────────────────────────────────────

def _read_error_file(file):
    """檔案路徑或 file-like 物件 → 原始 DataFrame（支援 .xlsx / .csv）。"""
    name = getattr(file, "name", str(file))
    is_csv = str(name).lower().endswith(".csv")
    reader = pd.read_csv if is_csv else pd.read_excel

    # 先偵測實際存在的欄位，選填欄位（對的數量/錯的數量）不一定每個檔案都有
    header_cols = set(reader(file, nrows=0).columns)
    if hasattr(file, "seek"):
        file.seek(0)
    usecols = _ERROR_COLS + [c for c in _ERROR_COLS_OPTIONAL if c in header_cols]

    kwargs = dict(dtype={"開藥日": str, "領藥號": str}, usecols=usecols)
    return reader(file, **kwargs)


def preprocess_excel(file):
    """
    讀取單一調劑錯誤資料（.xlsx 或 .csv），回傳 (df_all, df_ud, df_opd)。
    file 可為檔案路徑字串或 file-like 物件（包含 UploadedFile）。
    """
    df = _read_error_file(file)

    # 日期處理（民國年 7 碼 → datetime）
    df["開藥日"] = df["開藥日"].astype(str).str.strip()
    df["領藥號"] = df["領藥號"].astype(str)
    df = df[df["開藥日"].str.len() == 7]

    year  = pd.to_numeric(df["開藥日"].str[:3], errors="coerce") + 1911
    month = pd.to_numeric(df["開藥日"].str[3:5], errors="coerce")
    day   = pd.to_numeric(df["開藥日"].str[5:7], errors="coerce")
    df["開藥日"] = pd.to_datetime(dict(year=year, month=month, day=day), errors="coerce")
    df = df.dropna(subset=["開藥日"])

    df["星期"] = df["開藥日"].dt.day_name().map(WEEK_MAP)

    # 調劑來源（依扣庫別與領藥號首碼判斷）
    df["調劑來源"] = df["扣庫別"]
    mask = df["扣庫別"] == "住院"
    df.loc[mask & (df["領藥號"].str[0] == "6"),                    "調劑來源"] = "藥車"
    df.loc[mask & df["領藥號"].str[0].isin(["4", "7", "8"]),       "調劑來源"] = "住院線上"
    df.loc[mask & ~df["領藥號"].str[0].isin(["4", "6", "7", "8"]), "調劑來源"] = "住院其他"

    df["錯誤類型"] = df["錯誤類型"].replace("", np.nan).fillna("數量錯")

    # 藥品組合（排序後的 tuple，使 A↔B = B↔A）
    df["藥品組合"] = df.apply(
        lambda row: tuple(sorted([str(row["對的藥品代碼"]), str(row["錯的藥品代碼"])]))
        if pd.notna(row["對的藥品代碼"]) and pd.notna(row["錯的藥品代碼"])
        else np.nan,
        axis=1,
    )
    # Keep code columns — needed for directional error counting in analysis

    df_ud  = df[df["扣庫別"].isin(["住院", "急診"])]
    df_opd = df[df["扣庫別"] == "門診"]
    return df, df_ud, df_opd


def _concat_results(results):
    df_all    = pd.concat([r[0] for r in results], ignore_index=True)
    df_ud_all = pd.concat([r[1] for r in results], ignore_index=True)
    df_opd_all = pd.concat([r[2] for r in results], ignore_index=True)
    print(f"df_all: {df_all.shape}，df_ud_all: {df_ud_all.shape}，df_opd_all: {df_opd_all.shape}")
    print(f"日期範圍：{df_all['開藥日'].min().date()} ~ {df_all['開藥日'].max().date()}")
    return df_all, df_ud_all, df_opd_all


def load_all_error_data(input_glob="./00_input/*.xlsx"):
    """載入所有調劑錯誤 Excel / CSV（glob 路徑），回傳 (df_all, df_ud_all, df_opd_all)。"""
    files = glob.glob(input_glob)
    if not files:
        raise FileNotFoundError(f"找不到任何檔案：{input_glob}")
    return _concat_results([preprocess_excel(f) for f in files])


def load_from_uploaded_files(uploaded_files):
    """
    Streamlit 用：接受 UploadedFile 物件的 list，回傳 (df_all, df_ud_all, df_opd_all)。
    請先以 [(f.name, f.read()) for f in files] 讀取後再呼叫此函式（避免重複讀取）。
    """
    results = []
    for name, data in uploaded_files:
        buf = io.BytesIO(data)
        buf.name = name
        results.append(preprocess_excel(buf))
    return _concat_results(results)


def build_quarterly_windows(df_all, end_period="2026-02"):
    """
    從 end_period 往回，每 3 個月切一組，直到視窗終點早於最早資料為止。
    跳過中間的空視窗（資料有缺口時不中斷），回傳 {name: DataFrame}。
    """
    df = df_all.copy()
    df["年月"] = df["開藥日"].dt.to_period("M")
    end = pd.Period(end_period, freq="M")
    data_min = df["年月"].min()   # 資料實際最早月份，作為迴圈終止基準
    dfs_named = {}

    while end >= data_min:
        start = end - 2
        name  = f"{start.strftime('%Y-%m')}_{end.strftime('%Y-%m')}"
        temp  = df[(df["年月"] >= start) & (df["年月"] <= end)]
        if not temp.empty:
            dfs_named[name] = temp
        end = start - 1

    for name, g in dfs_named.items():
        print(f"  {name}: {len(g)} 筆")
    return dfs_named


# ─────────────────────────────────────────────────────────────────────────────
# 處方量 & 達成率
# ─────────────────────────────────────────────────────────────────────────────

def _parse_medication_files(file_list):
    """
    解析處方量 Excel/CSV 清單（支援檔案路徑或 file-like 物件）。
    回傳合併後的 DataFrame（欄位：開藥日、處方總計、<10達成率）。
    """
    all_dataframes = []

    for file in file_list:
        try:
            name = getattr(file, "name", str(file))
            if str(name).lower().endswith(".csv"):
                # CSV 格式：直接讀取，需有「開藥日」「處方總計」欄
                df = pd.read_csv(file)
                df.columns = df.columns.astype(str).str.strip().str.replace("＜", "<")
                rate_col = next((c for c in df.columns if "10" in c and "達成率" in c), None)
                if "處方總計" not in df.columns:
                    print(f"⚠️ {name} 缺少「處方總計」欄，略過。")
                    continue
                cols = ["開藥日", "處方總計"] + ([rate_col] if rate_col else [])
                temp_df = df[cols].copy()
                temp_df["開藥日"] = pd.to_datetime(temp_df["開藥日"], errors="coerce").dt.normalize()
                temp_df["處方總計"] = pd.to_numeric(temp_df["處方總計"], errors="coerce")
                if rate_col:
                    temp_df[rate_col] = (pd.to_numeric(temp_df[rate_col], errors="coerce") * 100).round(1)
                all_dataframes.append(temp_df)
            else:
                # Excel 格式：可能含多個年份 sheet
                xls = pd.ExcelFile(file)
                target_sheets = [s for s in xls.sheet_names if "年處方數" in s]
                for sheet in target_sheets:
                    year_match = re.search(r"(\d+)年", sheet)
                    year_num = int(year_match.group(1)) if year_match else 2025
                    if year_num < 1000:
                        year_num += 1911

                    df = pd.read_excel(xls, sheet_name=sheet, header=7)
                    df.columns = df.columns.astype(str).str.strip().str.replace("＜", "<")
                    df.rename(columns={df.columns[1]: "開藥日"}, inplace=True)

                    target_col = "處方總計"
                    rate_col = next((c for c in df.columns if "10" in c and "達成率" in c), None)
                    if target_col not in df.columns:
                        continue

                    cols = ["開藥日", target_col] + ([rate_col] if rate_col else [])
                    temp_df = df[cols].copy()
                    temp_df = temp_df.dropna(subset=["開藥日"])
                    temp_df = temp_df[~temp_df["開藥日"].astype(str).str.contains("計|總")]
                    temp_df["開藥日"]   = pd.to_datetime(temp_df["開藥日"], errors="coerce").dt.normalize()
                    temp_df[target_col] = pd.to_numeric(temp_df[target_col], errors="coerce")
                    if rate_col:
                        temp_df[rate_col] = (pd.to_numeric(temp_df[rate_col], errors="coerce") * 100).round(1)
                    all_dataframes.append(temp_df)

        except Exception as e:
            print(f"[錯誤] {getattr(file, 'name', file)}: {e}")

    if all_dataframes:
        final_df = pd.concat(all_dataframes, ignore_index=True)
        print("處方量資料整理完成")
    else:
        final_df = pd.DataFrame()
        print("沒有讀取到處方量資料")
    return final_df


def preprocess_medication_summary(input_glob="./00_input/MedicationSummary/*.xlsx"):
    """讀取門診處方量 + 達成率（glob 路徑），回傳合併後的 DataFrame。"""
    files = glob.glob(input_glob)
    print("抓到檔案:", files)
    return _parse_medication_files(files)


def preprocess_medication_from_buffers(files_data):
    """
    Streamlit 用：接受 list[tuple[str, bytes]]（filename, file_bytes），
    回傳合併後的 DataFrame。
    """
    file_list = []
    for name, data in files_data:
        buf = io.BytesIO(data)
        buf.name = name
        file_list.append(buf)
    return _parse_medication_files(file_list)


def build_opd_error_rate(df_opd_all, medication_summary_df):
    """
    將門診每日錯誤次數與處方量合併，計算每日錯誤率。
    回傳含 錯誤次數、錯誤率、錯誤率(%) 欄位的 DataFrame。
    """
    error_daily = (
        df_opd_all
        .groupby("開藥日")
        .size()
        .reset_index(name="錯誤次數")
    )
    merged = pd.merge(medication_summary_df, error_daily, on="開藥日", how="left")
    merged["錯誤次數"]  = merged["錯誤次數"].fillna(0)
    merged["錯誤率"]    = merged["錯誤次數"] / merged["處方總計"]
    merged["錯誤率(%)"] = merged["錯誤率"] * 100
    return merged
