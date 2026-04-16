# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 統計分析函式
"""
import numpy as np
import pandas as pd

WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
SOURCES = ["藥車", "住院線上", "急診", "門診"]
_WEEKDAY_NUM_MAP = {0: "一", 1: "二", 2: "三", 3: "四", 4: "五", 5: "六", 6: "日"}


def calc_monthly_error_rate(df_all):
    """回傳每月 Dispensing Error 佔比的 Series（index 為 Period）。"""
    df = df_all.copy()
    df["月份"] = df["開藥日"].dt.to_period("M")
    table = pd.crosstab(df["月份"], df["錯誤狀態"], normalize="index")
    return table["Dispensing Error"].sort_index()


def get_top_drug_pairs_per_window(dfs_named, top_n=10):
    """各區間最常錯的藥品組合，回傳 {name: DataFrame}。"""
    results = {}
    for name, df in dfs_named.items():
        results[name] = (
            df.dropna(subset=["藥品組合"])
            .groupby("藥品組合")
            .agg(
                錯誤次數=("藥品組合", "size"),
                對的藥品=("對的藥品", "first"),
                錯的藥品=("錯的藥品", "first"),
            )
            .reset_index()
            .sort_values("錯誤次數", ascending=False)
            .head(top_n)
        )
    return results


def get_cross_window_drug_pairs(dfs_named, top_n=20):
    """跨區間重複出現的高風險藥品組合，依出現區間數、總錯次數排序。"""
    all_df = pd.concat(
        [df.dropna(subset=["藥品組合"]).assign(區間=name) for name, df in dfs_named.items()]
    )
    return (
        all_df.groupby("藥品組合")
        .agg(
            總錯次數=("藥品組合", "size"),
            出現區間數=("區間", "nunique"),
            對的藥品=("對的藥品", "first"),
            錯的藥品=("錯的藥品", "first"),
        )
        .reset_index()
        .sort_values(["出現區間數", "總錯次數"], ascending=False)
        .head(top_n)
    )


def get_new_staff_errors_per_window(dfs_named, top_n_staff=3, top_n_pairs=10):
    """
    各區間員編最新的新人（調劑人員代碼以 F 開頭，數字最大者最新）的常見錯誤。
    回傳 {name: DataFrame}，含新人代碼與姓名欄位。
    """
    results = {}
    for name, df in dfs_named.items():
        df_new = df[df["調劑人員代碼"].str.startswith("F", na=False)].copy()
        df_new["人員編號"] = df_new["調劑人員代碼"].str[1:].astype(int)

        top_staff = (
            df_new.sort_values("人員編號", ascending=False)
            .drop_duplicates(subset=["調劑人員代碼"])
            .head(top_n_staff)
        )
        top_codes = top_staff["調劑人員代碼"]
        top_names = top_staff["調劑人員"]

        df_clean = df_new[df_new["調劑人員代碼"].isin(top_codes)].dropna(subset=["藥品組合"])
        result = (
            df_clean.groupby("藥品組合")
            .agg(
                總錯次數=("藥品組合", "size"),
                對的藥品=("對的藥品", "first"),
                錯的藥品=("錯的藥品", "first"),
            )
            .reset_index()
            .sort_values("總錯次數", ascending=False)
            .head(top_n_pairs)
        )
        result["新人代碼"] = ", ".join(top_codes.astype(str))
        result["新人姓名"] = ", ".join(top_names.astype(str))
        results[name] = result[["對的藥品", "錯的藥品", "總錯次數", "新人代碼", "新人姓名"]]
    return results


def get_cross_window_new_staff_summary(new_staff_results, top_n=10):
    """匯總新人跨區間常見錯誤，依出現區間數與總錯次數排序。"""
    all_data = [res.copy().assign(區間=name) for name, res in new_staff_results.items()]
    all_df = pd.concat(all_data, ignore_index=True)
    return (
        all_df.assign(
            藥品組合=lambda d: d[["對的藥品", "錯的藥品"]].apply(
                lambda x: tuple(sorted(x)), axis=1
            )
        )
        .groupby("藥品組合")
        .agg(
            總錯次數=("總錯次數", "sum"),
            出現區間數=("區間", "nunique"),
            對的藥品=("對的藥品", "first"),
            錯的藥品=("錯的藥品", "first"),
        )
        .reset_index()
        .sort_values(["出現區間數", "總錯次數"], ascending=False)
        .head(top_n)
    )


def calc_weekday_source_trend(dfs_named, min_sample=3):
    """
    計算各區間星期×調劑來源的錯誤比例趨勢。
    低於 min_sample 的格子設為 NaN（樣本不足，不討論來源分布）。

    回傳:
        trend_df   — 長表（用於折線圖），含「星期」「區間」及各來源比例欄
        heatmap_df — 長表（用於熱圖），比例以分數表示
    """
    trend_rows = []
    for name, df in dfs_named.items():
        temp_count = df.groupby(["星期", "調劑來源"]).size().unstack(fill_value=0)
        temp_ratio = temp_count.div(temp_count.sum(axis=1), axis=0)
        temp_ratio["總數"] = temp_count.sum(axis=1)
        temp_ratio["區間"] = name
        for src in SOURCES:
            if src in temp_ratio.columns:
                temp_ratio.loc[temp_ratio["總數"] < min_sample, src] = np.nan
        trend_rows.append(temp_ratio.reset_index())

    trend_df = pd.concat(trend_rows, ignore_index=True)
    trend_df["星期"] = pd.Categorical(trend_df["星期"], categories=WEEKDAY_ORDER, ordered=True)
    trend_df["_sort"] = pd.to_datetime(trend_df["區間"].str[:7])
    trend_df = trend_df.sort_values("_sort").drop(columns="_sort")

    heatmap_rows = []
    for name, df in dfs_named.items():
        temp_count = df.groupby(["星期", "調劑來源"]).size().unstack(fill_value=0)
        temp_count = temp_count.where(temp_count >= min_sample)
        temp_ratio = temp_count.div(temp_count.sum(axis=1), axis=0)
        temp_ratio["區間"] = name
        heatmap_rows.append(temp_ratio.reset_index())
    heatmap_df = pd.concat(heatmap_rows, ignore_index=True)

    return trend_df, heatmap_df


def calc_error_reason_trend(dfs_named):
    """
    計算各區間錯誤原因佔比，回傳百分比 DataFrame。
    行 = 區間（依時間排序），列 = 各錯誤原因。
    """
    all_tables = []
    for name, df in dfs_named.items():
        table = df.dropna(subset=["錯誤原因"])["錯誤原因"].value_counts(normalize=True)
        table.name = name
        all_tables.append(table)
    final = pd.concat(all_tables, axis=1).T.fillna(0) * 100
    final["_sort"] = pd.to_datetime(final.index.str[:7])
    return final.sort_values("_sort").drop(columns="_sort")


def get_high_risk_days(merged, top_n=5):
    """錯誤率最高的前 N 天，回傳格式化顯示用的 DataFrame。"""
    clean = merged.dropna(subset=["錯誤率", "<10達成率"]).copy()
    clean["開藥日"] = pd.to_datetime(clean["開藥日"])
    top = clean.sort_values("錯誤率", ascending=False).head(top_n).copy()
    top["星期"] = top["開藥日"].dt.weekday.map(_WEEKDAY_NUM_MAP)
    return pd.DataFrame({
        "開藥日":          top["開藥日"].dt.strftime("%Y-%m-%d"),
        "星期":            top["星期"],
        "處方量 (量)":     top["處方總計"].astype(int),
        "10min達成率 (%)": top["<10達成率"].map(lambda x: f"{x:.2f}%"),
        "錯誤率 (%)":      top["錯誤率"].map(lambda x: f"{x:.2%}"),
    })


def get_low_volume_high_error_days(merged, max_volume=3000, top_n=10):
    """處方量低（≤ max_volume）但錯誤率高的日期清單。"""
    clean = merged.dropna(subset=["錯誤率", "<10達成率"]).copy()
    clean["開藥日"] = pd.to_datetime(clean["開藥日"])
    filtered = clean[clean["處方總計"] <= max_volume].copy()
    filtered["星期"] = filtered["開藥日"].dt.weekday.map(_WEEKDAY_NUM_MAP)
    display_table = pd.DataFrame({
        "開藥日":          filtered["開藥日"].dt.strftime("%Y-%m-%d"),
        "星期":            filtered["星期"],
        "處方量 (量)":     filtered["處方總計"].astype(int),
        "10min達成率 (%)": filtered["<10達成率"].map(lambda x: f"{x:.2f}%"),
        "錯誤率 (%)":      filtered["錯誤率"].map(lambda x: f"{x:.2%}"),
    })
    return display_table.sort_values("錯誤率 (%)", ascending=False).head(top_n)
