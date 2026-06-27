# -*- coding: utf-8 -*-
"""
調劑錯誤分析系統 — Streamlit 介面

執行方式：
    streamlit run app.py
"""
import io
import logging
import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.ERROR, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from data_processing import (
    build_opd_error_rate,
    build_quarterly_windows,
    load_from_uploaded_files,
    preprocess_medication_from_buffers,
)
from analysis import (
    calc_error_reason_trend,
    calc_monthly_error_rate,
    calc_weekday_source_trend,
    get_cross_window_drug_pairs,
    get_cross_window_new_staff_summary,
    get_high_risk_days,
    get_low_volume_high_error_days,
    get_new_staff_errors_per_window,
    get_top_drug_pairs_per_window,
)
from visualization import (
    plot_error_reason_pies,
    plot_error_reason_trend,
    plot_monthly_error_trend,
    plot_prescription_scatter,
    plot_weekday_heatmap,
    plot_weekday_source_facetgrid,
    plot_weekday_source_heatmaps,
    plot_weekday_source_trend_lines,
    plot_weekday_trend_lines,
    setup_font,
)

# ─────────────────────────────────────────────────────────────────────────────
# 頁面設定
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="調劑錯誤分析系統",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("💊 調劑錯誤分析系統")

font_prop = setup_font(BASE_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# 側邊欄：檔案上傳 & 設定
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📂 資料上傳")

    error_files = st.file_uploader(
        "調劑錯誤資料",
        type=["xlsx", "csv"],
        accept_multiple_files=True,
        help="每月一檔或合併檔皆可，支援 .xlsx 與 .csv 格式",
    )

    st.divider()

    med_files = st.file_uploader(
        "處方量 & 達成率資料（選填）",
        type=["xlsx", "csv"],
        accept_multiple_files=True,
        help="用於「處方量分析」頁籤，通常為年度 Excel 檔",
    )

if not error_files:
    st.info("請在左側上傳調劑錯誤資料後開始分析。")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# 資料讀取（快取）
# ─────────────────────────────────────────────────────────────────────────────

# UploadedFile.read() 是一次性的，在快取函式外先讀成 bytes，
# 這樣 st.cache_data 才能正確以內容做快取鍵。
_error_files_data = [(f.name, f.read()) for f in error_files]
_med_files_data   = [(f.name, f.read()) for f in med_files] if med_files else []


@st.cache_data(show_spinner="載入並前處理調劑錯誤資料中…")
def _load_raw(files_data):
    """讀取原始調劑錯誤資料，不建立季度視窗（可獨立快取）。"""
    return load_from_uploaded_files(files_data)


@st.cache_data(show_spinner="建立分析時間區間中…")
def _build_windows(df_all, end_period):
    """依 end_period 切割季度視窗（獨立快取，end_period 改變時不重新讀檔）。"""
    return build_quarterly_windows(df_all, end_period=end_period)


@st.cache_data(show_spinner="載入處方量資料中…")
def _load_medication(files_data, df_opd_all):
    medication_df = preprocess_medication_from_buffers(files_data)
    return build_opd_error_rate(df_opd_all, medication_df)


# ── Step 1：讀取原始資料 ──────────────────────────────────────────────────────
try:
    df_all, df_ud_all, df_opd_all = _load_raw(_error_files_data)
except Exception as e:
    st.error(f"資料載入失敗：{e}")
    st.stop()

date_min = df_all["開藥日"].min().date()
date_max = df_all["開藥日"].max().date()

# ── Step 2：依資料自動推算截止年月，掛回 sidebar 供使用者確認或覆寫 ──────────────
_auto_end = df_all["開藥日"].max().to_period("M").strftime("%Y-%m")

with st.sidebar:
    st.divider()
    st.header("⚙️ 分析設定")
    end_period = st.text_input(
        "分析截止年月 (YYYY-MM)",
        value=_auto_end,
        help=f"已依上傳資料自動偵測為 {_auto_end}，如需分析至不同區間可手動修改",
    )

# ── Step 3：切割季度視窗 ──────────────────────────────────────────────────────
dfs_named = _build_windows(df_all, end_period)

st.success(
    f"✅ 已載入 **{len(error_files)}** 個檔案，共 **{len(df_all):,}** 筆記錄，"
    f"日期範圍：**{date_min}** ～ **{date_max}**　｜　"
    f"分析截止：**{end_period}**，共切出 **{len(dfs_named)}** 個區間"
)

if not dfs_named:
    st.warning(
        f"⚠️ 找不到任何 3 個月分析區間（資料最晚至 {date_max}，截止設定為 {end_period}）。"
        "請確認「分析截止年月」設定是否正確。"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 輔助函式
# ─────────────────────────────────────────────────────────────────────────────

def _show(fig):
    st.pyplot(fig)
    plt.close(fig)


def _show_grid(fig_list, ncols=2):
    """將 list[tuple[label, Figure]] 以網格方式顯示。"""
    cols = st.columns(ncols)
    for i, (label, fig) in enumerate(fig_list):
        with cols[i % ncols]:
            st.markdown(f"**{label}**")
            st.pyplot(fig)
            plt.close(fig)


def _color_risk(val):
    if val >= 4:   return "background-color: #e74c3c; color: white"
    elif val == 3: return "background-color: #f39c12"
    elif val == 2: return "background-color: #f1c40f"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# 頁籤
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📈 月趨勢",
    "💊 藥品組合",
    "👤 新人錯誤",
    "📅 星期分析",
    "❗ 錯誤原因",
    "📊 處方量分析",
    "🔍 藥品搜尋",
])


# ── Tab 1：月趨勢 ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Dispensing Error 月趨勢")
    st.caption("各月份 Dispensing Error 佔所有調劑事件的比例")

    monthly_rate = calc_monthly_error_rate(df_all)
    _show(plot_monthly_error_trend(monthly_rate, font_prop))

    with st.expander("📋 數據明細"):
        st.dataframe(
            monthly_rate.rename("錯誤率").reset_index()
            .assign(錯誤率=lambda d: d["錯誤率"].map("{:.2%}".format)),
            use_container_width=True,
            hide_index=True,
        )


# ── Tab 2：藥品組合 ───────────────────────────────────────────────────────────
with tab2:
    try:
        st.subheader("各區間最常錯的藥品組合")

        top_pairs = get_top_drug_pairs_per_window(dfs_named)

        _TOP_COLS  = ["對的藥品", "錯的藥品", "錯誤次數", "配錯次數", "錯誤來源"]
        _CROSS_COLS = ["對的藥品", "錯的藥品", "總錯次數", "配錯次數", "錯誤來源"]

        cols = st.columns(2)
        for i, (name, res) in enumerate(top_pairs.items()):
            with cols[i % 2]:
                st.markdown(f"**{name}**")
                if not res.empty and all(c in res.columns for c in _TOP_COLS):
                    st.dataframe(
                        res[_TOP_COLS]
                        .style
                        .background_gradient(subset=["錯誤次數"], cmap="Reds"),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning(f"工作表【{name}】格式不符或無資料，已自動跳過處理。")

        st.divider()
        st.subheader("跨區間高風險藥品組合")

        cross = get_cross_window_drug_pairs(dfs_named)
        if not cross.empty and all(c in cross.columns for c in _CROSS_COLS):
            st.dataframe(
                cross[_CROSS_COLS]
                .style
                .background_gradient(subset=["總錯次數"], cmap="Reds"),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("暫無跨區間高風險藥品組合資料（可能所有區間均缺少必要欄位）。")

    except Exception as e:
        logger.error("Tab 2 (藥品組合) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【藥品組合】格式不符或無資料，已自動跳過處理。")


# ── Tab 3：新人錯誤 ───────────────────────────────────────────────────────────
with tab3:
    try:
        st.subheader("新人（員編最新）常見錯誤")
        st.caption("調劑人員代碼以 F 開頭，取數字最大的前 3 位新人")

        new_staff = get_new_staff_errors_per_window(dfs_named)

        cols = st.columns(2)
        for i, (name, res) in enumerate(new_staff.items()):
            with cols[i % 2]:
                st.markdown(f"**{name}**")
                if not res.empty and "總錯次數" in res.columns:
                    st.dataframe(
                        res.style.background_gradient(subset=["總錯次數"], cmap="Reds"),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning(f"工作表【{name}】格式不符或無資料，已自動跳過處理。")

        st.divider()
        st.subheader("新人跨區間常見錯誤彙整")

        _SUMMARY_COLS = ["對的藥品", "錯的藥品", "總錯次數"]
        new_staff_summary = get_cross_window_new_staff_summary(new_staff)
        if not new_staff_summary.empty and all(c in new_staff_summary.columns for c in _SUMMARY_COLS):
            st.dataframe(
                new_staff_summary[_SUMMARY_COLS]
                .style
                .background_gradient(subset=["總錯次數"], cmap="Reds"),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("暫無新人跨區間錯誤彙整資料。")

    except Exception as e:
        logger.error("Tab 3 (新人錯誤) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【新人錯誤】格式不符或無資料，已自動跳過處理。")


# ── Tab 4：星期分析 ───────────────────────────────────────────────────────────
with tab4:
    try:
        if not dfs_named:
            st.info("目前無可分析的時間區間，請確認分析截止年月是否與資料日期相符。")
        else:
            trend_df, heatmap_df = calc_weekday_source_trend(dfs_named)

            st.subheader("各區間星期錯誤趨勢")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("折線圖（各區間疊加）")
                _show(plot_weekday_trend_lines(dfs_named, font_prop))
            with c2:
                st.caption("熱圖（區間 × 星期）")
                _show(plot_weekday_heatmap(dfs_named, font_prop))

            if not trend_df.empty:
                st.divider()
                st.subheader("各調劑來源 × 星期的錯誤比例趨勢")
                st.caption("折線圖 — 每個調劑來源一張圖")
                _show_grid(plot_weekday_source_trend_lines(trend_df, font_prop), ncols=2)

                st.divider()
                st.subheader("各調劑來源 × 星期的錯誤比例熱圖")
                st.caption("熱圖 — 星期（列）× 區間（欄）")
                _show_grid(plot_weekday_source_heatmaps(trend_df, font_prop), ncols=2)

            if not heatmap_df.empty:
                st.divider()
                st.subheader("調劑來源別趨勢對比（分面折線圖）")
                _show(plot_weekday_source_facetgrid(heatmap_df, font_prop))

    except Exception as e:
        logger.error("Tab 4 (星期分析) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【星期分析】格式不符或無資料，已自動跳過處理。")


# ── Tab 5：錯誤原因 ───────────────────────────────────────────────────────────
with tab5:
    try:
        if not dfs_named:
            st.info("目前無可分析的時間區間，請確認分析截止年月是否與資料日期相符。")
        else:
            st.subheader("各區間錯誤原因比例")

            pie_figs = plot_error_reason_pies(dfs_named, font_prop)
            if pie_figs:
                st.caption("圓餅圖（< 5% 的原因合併為「其他」）")
                _show_grid(pie_figs, ncols=2)
            else:
                st.info("暫無錯誤原因圓餅圖資料。")

            st.divider()
            st.subheader("錯誤原因比例趨勢")

            error_reason_df = calc_error_reason_trend(dfs_named)
            if not error_reason_df.empty:
                _show(plot_error_reason_trend(error_reason_df, font_prop))
                with st.expander("📋 數據明細（%）"):
                    st.dataframe(
                        error_reason_df.style.background_gradient(cmap="YlOrRd", axis=None),
                        use_container_width=True,
                    )
            else:
                st.info("暫無錯誤原因趨勢資料。")

    except Exception as e:
        logger.error("Tab 5 (錯誤原因) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【錯誤原因】格式不符或無資料，已自動跳過處理。")


# ── Tab 6：處方量分析 ─────────────────────────────────────────────────────────
with tab6:
    st.subheader("門診處方量 × <10分鐘達成率 × 錯誤率")

    if not med_files:
        st.info("請在左側上傳「處方量 & 達成率資料」以啟用此分析。")
    else:
        try:
            merged = _load_medication(_med_files_data, df_opd_all)
        except Exception as e:
            st.error(f"處方量資料載入失敗：{e}")
            merged = None

        if merged is not None:
            st.caption("散點顏色深淺代表錯誤率，標記為前 5% 高風險日期")
            _show(plot_prescription_scatter(merged, font_prop))

            st.divider()
            col_a, col_b = st.columns(2)

            with col_a:
                st.subheader("高風險異常日期 (Top 5)")
                st.dataframe(
                    get_high_risk_days(merged),
                    use_container_width=True,
                    hide_index=True,
                )

            with col_b:
                st.subheader("低處方量高錯誤率日期 (Top 10)")
                st.caption("處方量 ≤ 3,000 的日期")
                st.dataframe(
                    get_low_volume_high_error_days(merged),
                    use_container_width=True,
                    hide_index=True,
                )

            st.divider()
            st.subheader("匯出處方量合併資料")

            @st.cache_data
            def _to_excel_merged(df):
                buf = io.BytesIO()
                df.to_excel(buf, index=False)
                return buf.getvalue()

            st.download_button(
                label="⬇ 下載處方量合併資料 (prescription.xlsx)",
                data=_to_excel_merged(merged),
                file_name="prescription.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


# ── Tab 7：藥品搜尋 ───────────────────────────────────────────────────────────
with tab7:
    st.subheader("動態搜尋藥品配錯橫條圖")

    # ── 欄位名稱設定（依實際資料欄位名稱修改以下四個變數）────────────────────
    right_drug_name = "對的藥品"       # 對的藥品「名稱」欄位
    right_drug_code = "對的藥品代碼"   # 對的藥品「代碼」欄位
    wrong_drug_name = "錯的藥品"       # 錯的藥品「名稱」欄位
    wrong_drug_code = "錯的藥品代碼"   # 錯的藥品「代碼」欄位
    # ─────────────────────────────────────────────────────────────────────────

    # 每個藥品代碼只保留一個代表名稱，避免同代碼多名稱在選單中重複出現
    _right_dedup = (
        df_all[[right_drug_code, right_drug_name]].dropna()
        .drop_duplicates(subset=[right_drug_code])
        .set_index(right_drug_code)[right_drug_name].astype(str)
    )
    _wrong_dedup = (
        df_all[[wrong_drug_code, wrong_drug_name]].dropna()
        .drop_duplicates(subset=[wrong_drug_code])
        .set_index(wrong_drug_code)[wrong_drug_name].astype(str)
    )
    # 對的藥品名稱優先；若同代碼在兩欄都有名稱，取對的藥品那一筆
    _code_to_display = {**_wrong_dedup.to_dict(), **_right_dedup.to_dict()}
    _all_drug_names = sorted(set(_code_to_display.values()))

    # 搜尋介面（包在 st.form 內：選取下拉選單時不會觸發整頁 rerun，
    # 只有按下「搜尋」送出表單時才會真正執行 filter/groupby）
    with st.form(key="drug_search_form"):
        _selected_drug = st.selectbox(
            "選擇藥品名稱（可直接輸入文字模糊篩選）",
            options=_all_drug_names,
            index=None,
            placeholder="例如：Aspirin...",
            help="點選後直接打字可逐步篩選藥品名稱",
        )
        _search_clicked = st.form_submit_button("🔍 搜尋")

    if _search_clicked:
        if not _selected_drug:
            st.warning("請先從下拉選單選擇一個藥品名稱。")
        else:
            # 找出選取藥品對應的藥品代碼（先從對的藥品找，再從錯的藥品找）
            _code_from_right = df_all.loc[
                df_all[right_drug_name] == _selected_drug, right_drug_code
            ].dropna()
            _code_from_wrong = df_all.loc[
                df_all[wrong_drug_name] == _selected_drug, wrong_drug_code
            ].dropna()
            _target_code_series = pd.concat([_code_from_right, _code_from_wrong])

            if _target_code_series.empty:
                st.warning(f"找不到藥品「{_selected_drug}」的對應代碼，請確認資料欄位設定。")
            else:
                target_code = str(_target_code_series.iloc[0])
                _selected_display = f"{_selected_drug} ({target_code})"
                st.info(f"搜尋藥品：**{_selected_display}**")

                # ── 別的藥品 → 選取的藥 ─────────────────────────────────────
                # 條件：錯的藥品代碼 == target_code
                # 統計：各「對的藥品代碼」發生次數（由大到小）
                _df_to = df_all[df_all[wrong_drug_code].astype(str) == target_code]
                _to_counts = (
                    _df_to.groupby(right_drug_code)
                    .size()
                    .reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
                # 合入對的藥品名稱（代碼對應多個名稱時取第一筆）
                _name_map_right = (
                    df_all[[right_drug_code, right_drug_name]]
                    .dropna(subset=[right_drug_code])
                    .drop_duplicates(subset=[right_drug_code])
                )
                _to_counts = _to_counts.merge(_name_map_right, on=right_drug_code, how="left")
                _to_counts["顯示名稱"] = (
                    _to_counts[right_drug_name]
                    .fillna(_to_counts[right_drug_code].astype(str))
                )
                # 「別的藥品→選取的藥」的總和（獨立計算）
                total_to_target = int(_to_counts["次數"].sum())

                # ── 選取的藥 → 別的藥品 ─────────────────────────────────────
                # 條件：對的藥品代碼 == target_code
                # 統計：各「錯的藥品代碼」發生次數（由大到小）
                _df_from = df_all[df_all[right_drug_code].astype(str) == target_code]
                _from_counts = (
                    _df_from.groupby(wrong_drug_code)
                    .size()
                    .reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
                # 合入錯的藥品名稱（代碼對應多個名稱時取第一筆）
                _name_map_wrong = (
                    df_all[[wrong_drug_code, wrong_drug_name]]
                    .dropna(subset=[wrong_drug_code])
                    .drop_duplicates(subset=[wrong_drug_code])
                )
                _from_counts = _from_counts.merge(_name_map_wrong, on=wrong_drug_code, how="left")
                _from_counts["顯示名稱"] = (
                    _from_counts[wrong_drug_name]
                    .fillna(_from_counts[wrong_drug_code].astype(str))
                )
                # 「選取的藥→別的藥品」的總和（獨立計算）
                total_from_target = int(_from_counts["次數"].sum())

                # ── 摘要統計（兩個總和分別顯示）──────────────────────────────
                st.divider()
                _m1, _m2 = st.columns(2)
                with _m1:
                    st.metric(
                        f"別的藥品 → {_selected_display} 總次數",
                        f"{total_to_target} 次",
                    )
                with _m2:
                    st.metric(
                        f"{_selected_display} → 別的藥品 總次數",
                        f"{total_from_target} 次",
                    )

                # ── 橫條圖繪製函式（區域內定義，使用已載入的 font_prop）────────
                _BAR_H    = 0.50   # 每根 bar 的厚度（data 單位）
                _SLOT_H   = 0.80   # 每個 bar slot 佔的 data 單位（含名稱標籤空間）
                _IN_PER_SLOT = 0.72  # 每個 slot 對應的圖高（英寸）

                def _plot_drug_hbar(counts_df, title, bar_color,
                                    top_n=15, xlim_max=None, fig_n_bars=None):
                    if counts_df.empty:
                        return None
                    _top = counts_df.head(top_n)
                    n = len(_top)
                    # fig_n_bars：左右兩圖共用相同 slot 數 → bar 厚度一致
                    _n_slots = fig_n_bars if (fig_n_bars and fig_n_bars >= n) else n
                    _fig_h = max(4.0, _n_slots * _IN_PER_SLOT + 1.5)

                    _fig, _ax = plt.subplots(figsize=(8, _fig_h))

                    # y 座標：最大值置頂，由上往下排列
                    _y_pos = [_n_slots - 1 - i for i in range(n)]

                    _bars = _ax.barh(_y_pos, _top["次數"].values,
                                     height=_BAR_H, color=bar_color)

                    # 次數標籤（bar 右端）
                    _ax.bar_label(_bars, padding=3, fontproperties=font_prop)

                    # 藥品名稱：顯示在 bar 左上角（bar 頂邊上方一點點）
                    for _y, _name in zip(_y_pos, _top["顯示名稱"].values):
                        _ax.text(
                            0.0, _y + _BAR_H / 2 + 0.04,
                            str(_name),
                            ha="left", va="bottom",
                            fontproperties=font_prop,
                            fontsize=9,
                            clip_on=False,
                        )

                    # 隱藏 Y 軸刻度與左、上、右邊框
                    _ax.set_yticks([])
                    for _spine in ("left", "top", "right"):
                        _ax.spines[_spine].set_visible(False)

                    _ax.set_xlabel("次數", fontproperties=font_prop)
                    _ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    if xlim_max:
                        _ax.set_xlim(0, xlim_max * 1.15)

                    # y 範圍：頂端多留空間給名稱文字
                    _ax.set_ylim(-0.5, _n_slots - 1 + _BAR_H / 2 + 0.5)

                    _ax.set_title(title, fontproperties=font_prop, fontsize=12, pad=10)
                    for _lbl in _ax.get_xticklabels():
                        _lbl.set_fontproperties(font_prop)
                    _fig.tight_layout()
                    return _fig

                # 共用 x 軸上限（兩圖刻度一致）
                _shared_xlim_max = max(
                    _to_counts["次數"].head(15).max() if not _to_counts.empty else 0,
                    _from_counts["次數"].head(15).max() if not _from_counts.empty else 0,
                )
                # 共用 slot 數（兩圖 bar 厚度一致）
                _shared_n_bars = max(
                    len(_to_counts.head(15)) if not _to_counts.empty else 0,
                    len(_from_counts.head(15)) if not _from_counts.empty else 0,
                )

                # ── 橫條圖 + 明細表格 ─────────────────────────────────────────
                st.divider()
                _c1, _c2 = st.columns(2)

                with _c1:
                    if not _to_counts.empty:
                        _fig_to = _plot_drug_hbar(
                            _to_counts,
                            f"哪些藥被配成 {_selected_display}",
                            "#e74c3c",
                            xlim_max=_shared_xlim_max,
                            fig_n_bars=_shared_n_bars,
                        )
                        if _fig_to:
                            _show(_fig_to)
                        with st.expander("📋 數據明細"):
                            st.dataframe(
                                _to_counts[[right_drug_code, "顯示名稱", "次數"]]
                                .rename(columns={right_drug_code: "代碼", "顯示名稱": "藥品名稱"})
                                .assign(
                                    百分比=lambda d: (
                                        d["次數"] / total_to_target * 100
                                        if total_to_target > 0 else 0
                                    ).map("{:.1f}%".format)
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                    else:
                        st.info(f"無資料：沒有其他藥品被配成 {_selected_display}。")

                with _c2:
                    if not _from_counts.empty:
                        _fig_from = _plot_drug_hbar(
                            _from_counts,
                            f"{_selected_display} 被配成哪些藥",
                            "#3498db",
                            xlim_max=_shared_xlim_max,
                            fig_n_bars=_shared_n_bars,
                        )
                        if _fig_from:
                            _show(_fig_from)
                        with st.expander("📋 數據明細"):
                            st.dataframe(
                                _from_counts[[wrong_drug_code, "顯示名稱", "次數"]]
                                .rename(columns={wrong_drug_code: "代碼", "顯示名稱": "藥品名稱"})
                                .assign(
                                    百分比=lambda d: (
                                        d["次數"] / total_from_target * 100
                                        if total_from_target > 0 else 0
                                    ).map("{:.1f}%".format)
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                    else:
                        st.info(f"無資料：{_selected_display} 未曾被配成其他藥品。")


# ─────────────────────────────────────────────────────────────────────────────
# 頁面底部：匯出調劑錯誤資料（永遠可用）
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
st.subheader("⬇ 匯出調劑錯誤彙整資料")


@st.cache_data
def _to_excel(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


st.download_button(
    label="⬇ 下載調劑錯誤彙整資料 (merged.xlsx)",
    data=_to_excel(df_all),
    file_name="merged.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
