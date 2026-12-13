# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 主程式（終端機版）

執行方式：
    python main.py
"""
import os
import warnings

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from data_processing import (
    load_all_error_data,
    build_quarterly_windows,
    preprocess_medication_summary,
    build_opd_error_rate,
)
from analysis import (
    calc_monthly_error_rate,
    get_top_drug_pairs_per_window,
    get_cross_window_drug_pairs,
    get_new_staff_errors_per_window,
    get_cross_window_new_staff_summary,
    calc_weekday_source_trend,
    calc_error_reason_trend,
    get_high_risk_days,
    get_low_volume_high_error_days,
    get_top_error_drugs,
    get_controlled4_pair_errors,
    slice_period,
)
from visualization import (
    setup_font,
    plot_monthly_error_trend,
    plot_weekday_trend_lines,
    plot_weekday_heatmap,
    plot_weekday_source_trend_lines,
    plot_weekday_source_heatmaps,
    plot_error_reason_pies,
    plot_error_reason_trend,
    plot_prescription_scatter,
    plot_top_error_drugs,
    plot_controlled4_pairs,
)


def _show(fig):
    """顯示單張圖並釋放記憶體。"""
    plt.figure(fig.number)
    plt.show()
    plt.close(fig)


def _show_many(fig_list):
    """顯示 list[tuple[label, Figure]] 並逐張釋放記憶體。"""
    for _, fig in fig_list:
        _show(fig)


def main():
    # ── 字型 ──────────────────────────────────────────────────────────────
    font_prop = setup_font(BASE_DIR)

    # ── 資料載入 ──────────────────────────────────────────────────────────
    df_all, df_ud_all, df_opd_all = load_all_error_data("./00_input/*.xlsx")
    end_period = df_all["開藥日"].max().to_period("M").strftime("%Y-%m")  # 依資料自動偵測
    dfs_named = build_quarterly_windows(df_all, end_period=end_period)

    # ── 近 12 個月：錯誤率最高的藥 / 4 級管制藥品配錯組合 ────────────────────
    df_year, p_start, p_end = slice_period(df_all, months=12)
    top_drugs, total_year = get_top_error_drugs(df_year, top_n=20)
    print(f"\n=== 錯誤率最高的藥品 Top 20（{p_start}～{p_end}，共 {total_year} 筆錯誤）===")
    print(top_drugs.assign(錯誤率=top_drugs["錯誤率"].map("{:.2%}".format)).to_string(index=False))
    if not top_drugs.empty:
        _show(plot_top_error_drugs(top_drugs, font_prop, save_path="./content/top_error_drugs.png"))

    c4_pairs, c4_sum = get_controlled4_pair_errors(df_year)
    print(f"\n=== 4 級管制藥品配錯組合（{p_start}～{p_end}）===")
    print(f"管4⇄管4 配錯 {c4_sum['管4組合錯誤']} 次，佔全部錯誤 "
          f"{c4_sum['管4組合錯誤'] / max(c4_sum['全部錯誤'], 1):.2%}")
    if not c4_pairs.empty:
        print(c4_pairs[["藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A", "佔管4組合錯誤"]]
              .assign(佔管4組合錯誤=lambda d: d["佔管4組合錯誤"].map("{:.1%}".format))
              .to_string(index=False))
        _show(plot_controlled4_pairs(c4_pairs.head(15), font_prop, save_path="./content/controlled4_pairs.png"))

    # ── 月趨勢（Dispensing Error 比例） ────────────────────────────────────
    monthly_error_rate = calc_monthly_error_rate(df_all)
    _show(plot_monthly_error_trend(monthly_error_rate, font_prop, save_path="./content/trend.png"))

    # ── 各區間最常錯的藥品組合 ────────────────────────────────────────────
    top_pairs = get_top_drug_pairs_per_window(dfs_named)
    for name, res in top_pairs.items():
        print(f"\n=== {name} ===")
        print(res[["對的藥品", "錯的藥品", "錯誤次數"]].to_string(index=False))

    # ── 跨區間高風險藥品組合 ──────────────────────────────────────────────
    cross_pairs = get_cross_window_drug_pairs(dfs_named)
    print("\n=== 跨區間高風險藥品組合 (Top 20) ===")
    print(cross_pairs[["對的藥品", "錯的藥品", "總錯次數"]].to_string(index=False))

    # ── 新人（F 開頭員編）常見錯誤 ────────────────────────────────────────
    new_staff = get_new_staff_errors_per_window(dfs_named)
    for name, res in new_staff.items():
        print(f"\n=== {name} 新人常見錯誤 ===")
        print(res.to_string(index=False))

    new_staff_summary = get_cross_window_new_staff_summary(new_staff)
    print("\n=== 新人跨區間常見錯誤 (Top 10) ===")
    print(new_staff_summary[["對的藥品", "錯的藥品", "總錯次數"]].to_string(index=False))

    # ── 星期分析 ──────────────────────────────────────────────────────────
    _show(plot_weekday_trend_lines(dfs_named, font_prop))
    _show(plot_weekday_heatmap(dfs_named, font_prop))

    trend_df, _ = calc_weekday_source_trend(dfs_named)
    _show_many(plot_weekday_source_trend_lines(trend_df, font_prop))
    _show_many(plot_weekday_source_heatmaps(trend_df, font_prop))

    # ── 錯誤原因分析 ──────────────────────────────────────────────────────
    _show_many(plot_error_reason_pies(dfs_named, font_prop, save_dir="./content"))
    error_reason_df = calc_error_reason_trend(dfs_named)
    _show(plot_error_reason_trend(error_reason_df, font_prop))

    # ── 處方量 × 達成率 × 錯誤率（門診） ─────────────────────────────────
    medication_summary_df = preprocess_medication_summary("./00_input/MedicationSummary/*.xlsx")
    merged = build_opd_error_rate(df_opd_all, medication_summary_df)
    _show(plot_prescription_scatter(merged, font_prop))

    print("\n=== 高風險異常日期清單 (Top 5) ===")
    print(get_high_risk_days(merged).to_string(index=False))

    print("\n=== 處方量 ≤ 3000 高錯誤率日期清單 (Top 10) ===")
    print(get_low_volume_high_error_days(merged).to_string(index=False))

    # ── 匯出 ──────────────────────────────────────────────────────────────
    df_all.to_excel("merged.xlsx", index=False)
    print("\n✅ merged.xlsx 已匯出")


if __name__ == "__main__":
    main()
