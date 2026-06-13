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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 月趨勢",
    "💊 藥品組合",
    "👤 新人錯誤",
    "📅 星期分析",
    "❗ 錯誤原因",
    "📊 處方量分析",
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
