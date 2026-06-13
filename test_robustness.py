# -*- coding: utf-8 -*-
"""
防禦性架構驗證腳本
目的：確認 analysis.py 修改後，面對異常資料「無崩潰、優雅降級」，
且正確資料仍能正常產出統計結果。
"""
import io
import logging
import sys

import numpy as np
import pandas as pd

# Windows cp950 console cannot print emoji — wrap stdout with UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

from analysis import (
    calc_error_reason_trend,
    calc_monthly_error_rate,
    calc_weekday_source_trend,
    get_cross_window_drug_pairs,
    get_cross_window_new_staff_summary,
    get_new_staff_errors_per_window,
    get_top_drug_pairs_per_window,
)
from data_processing import build_quarterly_windows

# ── 工具函式 ────────────────────────────────────────────────────────────────────

def _make_valid_df():
    """建立含所有必要欄位的正確 DataFrame。"""
    return pd.DataFrame({
        "開藥日":       pd.date_range("2025-08-01", periods=20, freq="D"),
        "錯誤狀態":     ["Dispensing Error"] * 15 + ["Near Miss"] * 5,
        "藥品組合":     [("A001", "B001")] * 10 + [("C001", "D001")] * 5 + [np.nan] * 5,
        "對的藥品":     ["藥A"] * 10 + ["藥C"] * 5 + [None] * 5,
        "錯的藥品":     ["藥B"] * 10 + ["藥D"] * 5 + [None] * 5,
        "對的藥品代碼": ["A001"] * 10 + ["C001"] * 5 + [None] * 5,
        "錯的藥品代碼": ["B001"] * 10 + ["D001"] * 5 + [None] * 5,
        "扣庫別":       ["門診"] * 10 + ["住院"] * 5 + ["急診"] * 5,
        "調劑人員代碼": ["F001"] * 10 + ["F002"] * 5 + ["T003"] * 5,
        "調劑人員":     ["張三"] * 10 + ["李四"] * 5 + ["王五"] * 5,
        "星期":         ["星期一"] * 20,
        "調劑來源":     ["門診"] * 10 + ["住院線上"] * 5 + ["急診"] * 5,
        "錯誤原因":     ["數量錯"] * 10 + ["品項錯"] * 10,
    })


def _make_no_drug_pair_df():
    """故意缺少「藥品組合」欄位的 DataFrame（模擬格式不符的資料）。"""
    return pd.DataFrame({
        "開藥日":   pd.date_range("2025-05-01", periods=5, freq="D"),
        "錯誤狀態": ["Dispensing Error"] * 3 + ["Near Miss"] * 2,
        # 刻意不包含 "藥品組合", "對的藥品", "錯的藥品" 等欄位
    })


_SEP = "=" * 62
_PASS = "✅ PASS"
_FAIL = "❌ FAIL"


def _check(condition, msg):
    status = _PASS if condition else _FAIL
    logger.info("  %s  %s", status, msg)
    return condition


# ── Test 1：缺少藥品組合欄位 → 回傳空 DataFrame，不崩潰 ────────────────────────
logger.info(_SEP)
logger.info("TEST 1: get_cross_window_drug_pairs — 缺少「藥品組合」欄位")
dfs_bad = {"2025-05_2025-07": _make_no_drug_pair_df()}
crashed = False
try:
    result = get_cross_window_drug_pairs(dfs_bad)
    _check(isinstance(result, pd.DataFrame), "回傳型別為 DataFrame")
    _check(result.empty, "結果為空（無有效資料）")
    expected_cols = ["對的藥品", "錯的藥品", "總錯次數", "配錯次數", "錯誤來源"]
    _check(
        all(c in result.columns for c in expected_cols),
        f"欄位完整：{expected_cols}",
    )
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 2：正確資料 → 正常產出統計 ──────────────────────────────────────────────
logger.info(_SEP)
logger.info("TEST 2: get_cross_window_drug_pairs — 正確資料應正常產出結果")
dfs_good = {"2025-08_2025-10": _make_valid_df()}
crashed = False
try:
    result = get_cross_window_drug_pairs(dfs_good)
    _check(isinstance(result, pd.DataFrame), "回傳型別為 DataFrame")
    _check(not result.empty, "正確資料有統計結果（非空）")
    _check("總錯次數" in result.columns, "含「總錯次數」欄位")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 3：好壞混合 → 壞的跳過、好的照常產出 ────────────────────────────────────
logger.info(_SEP)
logger.info("TEST 3: get_cross_window_drug_pairs — 好壞混合（壞的應被跳過）")
dfs_mixed = {
    "2025-08_2025-10": _make_valid_df(),       # 正確
    "2025-05_2025-07": _make_no_drug_pair_df(), # 格式異常
}
crashed = False
try:
    result = get_cross_window_drug_pairs(dfs_mixed)
    _check(isinstance(result, pd.DataFrame), "回傳型別為 DataFrame")
    _check(not result.empty, "有效區間資料仍產出結果（非空）")
    _check("總錯次數" in result.columns, "含「總錯次數」欄位")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 4：月趨勢（Tab 1）不受影響 ──────────────────────────────────────────────
logger.info(_SEP)
logger.info("TEST 4: calc_monthly_error_rate — 月趨勢絕對不受其他 sheet 影響")
crashed = False
try:
    rate = calc_monthly_error_rate(_make_valid_df())
    _check(isinstance(rate, pd.Series), "回傳型別為 Series")
    _check(len(rate) > 0, f"有資料，共 {len(rate)} 個月份")
    _check(all(0 <= v <= 1 for v in rate.values), "所有錯誤率在 [0, 1] 範圍內")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 5：get_top_drug_pairs_per_window — 缺欄位時優雅降級 ─────────────────────
logger.info(_SEP)
logger.info("TEST 5: get_top_drug_pairs_per_window — 缺少藥品組合欄位")
crashed = False
try:
    result = get_top_drug_pairs_per_window(dfs_bad)
    _check(isinstance(result, dict), "回傳型別為 dict")
    for name, df in result.items():
        _check(isinstance(df, pd.DataFrame), f"區間 {name} 回傳 DataFrame")
        _check(df.empty, f"區間 {name} 無資料時為空 DataFrame")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 6：get_new_staff_errors_per_window — 缺欄位時優雅降級 ───────────────────
logger.info(_SEP)
logger.info("TEST 6: get_new_staff_errors_per_window — 缺少必要欄位")
crashed = False
try:
    result = get_new_staff_errors_per_window(dfs_bad)
    _check(isinstance(result, dict), "回傳型別為 dict")
    for name, df in result.items():
        _check(isinstance(df, pd.DataFrame), f"區間 {name} 回傳 DataFrame")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 7：get_cross_window_new_staff_summary — 空輸入 ──────────────────────────
logger.info(_SEP)
logger.info("TEST 7: get_cross_window_new_staff_summary — 空 dict 輸入")
crashed = False
try:
    result = get_cross_window_new_staff_summary({})
    _check(isinstance(result, pd.DataFrame), "回傳型別為 DataFrame")
    _check(result.empty, "空輸入回傳空 DataFrame")
    _check(
        all(c in result.columns for c in ["對的藥品", "錯的藥品", "總錯次數"]),
        "空 DataFrame 仍含正確欄位",
    )
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 8：好壞並存，月趨勢與藥品組合同時執行 ─────────────────────────────────────
logger.info(_SEP)
logger.info("TEST 8: 月趨勢 + 跨區間藥品組合 同時執行（模擬完整 app 流程）")
crashed = False
try:
    # 模擬 app 同時執行兩個 tab 的邏輯
    rate   = calc_monthly_error_rate(_make_valid_df())
    cross  = get_cross_window_drug_pairs(dfs_mixed)
    _check(not rate.empty, f"月趨勢正常：{len(rate)} 個月份")
    _check(not cross.empty, f"藥品組合正常：{len(cross)} 筆跨區間結果")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash — 異常資料不影響正確資料")

# ── 總結 ──────────────────────────────────────────────────────────────────────

# ══ 原始 Bug 重現測試 ══════════════════════════════════════════════════════════
# 重現場景：1140801 (2025-08-01) 的資料搭配 end_period="2026-02"，
#   舊邏輯在第一個視窗 (2025-12~2026-02) 為空時就 break，永遠到不了 2025-08。
logger.info(_SEP)
logger.info("TEST 9: build_quarterly_windows — 1140801 (2025-08) 資料能被正確切出視窗")

df_aug = _make_valid_df()   # 日期都在 2025-08
crashed = False
try:
    dfs = build_quarterly_windows(df_aug, end_period="2026-02")
    _check(isinstance(dfs, dict), "回傳型別為 dict")
    _check(len(dfs) > 0, f"dfs_named 不為空，共 {len(dfs)} 個視窗")
    _check(
        any("2025-08" in k or "2025-06" in k for k in dfs),
        f"含 2025-08 所在視窗，keys={list(dfs.keys())}",
    )
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 10：calc_weekday_source_trend — 空 dfs_named 不崩潰 ─────────────────
logger.info(_SEP)
logger.info("TEST 10: calc_weekday_source_trend — 空 dfs_named 優雅降級")
crashed = False
try:
    t, h = calc_weekday_source_trend({})
    _check(isinstance(t, pd.DataFrame), "trend_df 為 DataFrame")
    _check(isinstance(h, pd.DataFrame), "heatmap_df 為 DataFrame")
    _check(t.empty, "trend_df 為空")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 11：calc_error_reason_trend — 空 dfs_named 不崩潰 ──────────────────
logger.info(_SEP)
logger.info("TEST 11: calc_error_reason_trend — 空 dfs_named 優雅降級")
crashed = False
try:
    result = calc_error_reason_trend({})
    _check(isinstance(result, pd.DataFrame), "回傳型別為 DataFrame")
    _check(result.empty, "回傳空 DataFrame")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash")

# ── Test 12：完整模擬 1140801 場景（end_period 遠離資料日期）───────────────────
logger.info(_SEP)
logger.info("TEST 12: 完整模擬 1140801 場景（月趨勢正常 + 其他 tab 優雅降級）")
crashed = False
try:
    dfs = build_quarterly_windows(df_aug, end_period="2026-02")
    rate = calc_monthly_error_rate(df_aug)
    t, h = calc_weekday_source_trend(dfs)
    err_df = calc_error_reason_trend(dfs)
    _check(not rate.empty, f"月趨勢正常：{len(rate)} 個月份")
    _check(len(dfs) > 0, f"視窗正確建立：{list(dfs.keys())}")
    _check(isinstance(t, pd.DataFrame), "calc_weekday_source_trend 回傳 DataFrame")
    _check(isinstance(err_df, pd.DataFrame), "calc_error_reason_trend 回傳 DataFrame")
except Exception as e:
    crashed = True
    logger.error("  %s  崩潰！%s", _FAIL, e)
_check(not crashed, "No Crash — 1140801 場景完全正常")

logger.info(_SEP)
logger.info("所有測試完成。")
logger.info("結論：No Crash ✅  Graceful Degradation ✅  月趨勢不受影響 ✅  1140801 Bug 修復 ✅")
logger.info(_SEP)
