# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 統計分析函式
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
SOURCES = ["藥車", "住院線上", "急診", "門診"]
_WEEKDAY_NUM_MAP = {0: "一", 1: "二", 2: "三", 3: "四", 4: "五", 5: "六", 6: "日"}


def calc_monthly_error_rate(df_all):
    """回傳每月 Dispensing Error 佔比的 Series（index 為 Period）。"""
    df = df_all.copy()
    df["月份"] = df["開藥日"].dt.to_period("M")
    table = pd.crosstab(df["月份"], df["錯誤狀態"], normalize="index")
    return table["Dispensing Error"].sort_index()


def _add_direction_and_source(base, sub, total_col):
    """
    Adds 配錯次數 and 錯誤來源 to `base`, replacing its 對的藥品 / 錯的藥品 with the
    names from the majority-direction perspective.

    Direction is determined from 對的藥品代碼 / 錯的藥品代碼:
      pair = (code_x, code_y) where code_x ≤ code_y (sorted)
      cnt_xy = rows where 對的藥品代碼 == code_x  (code_x was correct, code_y dispensed wrong)
      cnt_yx = rows where 對的藥品代碼 == code_y  (code_y was correct, code_x dispensed wrong)
      primary = whichever direction has the higher count (ties go to xy)
      配錯次數 = primary_count / total
    """
    sub = sub.copy()

    # Tag direction: is this row the X→Y direction?
    # pair[0] is code_x (the lexicographically smaller code)
    sub["_code_x"] = sub["藥品組合"].map(lambda p: p[0])
    sub["_is_xy"] = sub["對的藥品代碼"].astype(str) == sub["_code_x"]

    # Per-pair direction counts
    cnt = (
        sub.groupby("藥品組合")["_is_xy"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "_cnt_xy", "count": "_total"})
        .reset_index()
    )
    cnt["_cnt_xy"]     = cnt["_cnt_xy"].astype(int)
    cnt["_cnt_yx"]     = cnt["_total"] - cnt["_cnt_xy"]
    cnt["_primary_xy"] = cnt["_cnt_xy"] >= cnt["_cnt_yx"]
    cnt["_primary_cnt"] = cnt[["_cnt_xy", "_cnt_yx"]].max(axis=1).astype(int)

    # Drug names for each direction
    names_xy = (
        sub[sub["_is_xy"]]
        .groupby("藥品組合")
        .agg(_correct_xy=("對的藥品", "first"), _wrong_xy=("錯的藥品", "first"))
        .reset_index()
    )
    names_yx = (
        sub[~sub["_is_xy"]]
        .groupby("藥品組合")
        .agg(_correct_yx=("對的藥品", "first"), _wrong_yx=("錯的藥品", "first"))
        .reset_index()
    )
    cnt = cnt.merge(names_xy, on="藥品組合", how="left").merge(names_yx, on="藥品組合", how="left")

    # Resolve to primary-direction names
    cnt["對的藥品"] = cnt.apply(
        lambda r: r["_correct_xy"] if r["_primary_xy"] else r["_correct_yx"], axis=1
    )
    cnt["錯的藥品"] = cnt.apply(
        lambda r: r["_wrong_xy"] if r["_primary_xy"] else r["_wrong_yx"], axis=1
    )

    # Replace the .first()-based names in base with code-determined names
    base = base.drop(columns=["對的藥品", "錯的藥品"]).merge(
        cnt[["藥品組合", "_primary_cnt", "對的藥品", "錯的藥品"]],
        on="藥品組合",
        how="left",
    )
    base["配錯次數"] = base.apply(
        lambda r: f"{r['_primary_cnt']}/{r[total_col]}({r['_primary_cnt'] / r[total_col]:.1%})",
        axis=1,
    )
    base = base.drop(columns=["_primary_cnt"])

    # Source distribution (門診 / 住院 / 急診 from 扣庫別)
    src = (
        sub.groupby(["藥品組合", "扣庫別"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for cat in ["門診", "住院", "急診"]:
        if cat not in src.columns:
            src[cat] = 0
    base = base.merge(src[["藥品組合", "門診", "住院", "急診"]], on="藥品組合", how="left")
    for cat in ["門診", "住院", "急診"]:
        base[cat] = base[cat].fillna(0).astype(int)
    base["錯誤來源"] = base.apply(
        lambda r: " / ".join(
            f"{cat} {r[cat] / r[total_col] * 100:.0f}%"
            for cat in ["門診", "住院", "急診"]
        ),
        axis=1,
    )
    return base.drop(columns=["門診", "住院", "急診"])


_TOP_PAIR_COLS = ["對的藥品", "錯的藥品", "錯誤次數", "配錯次數", "錯誤來源"]
_CROSS_PAIR_COLS = ["對的藥品", "錯的藥品", "總錯次數", "配錯次數", "錯誤來源"]
_STAFF_COLS = ["對的藥品", "錯的藥品", "總錯次數", "新人代碼", "新人姓名"]
_STAFF_SUMMARY_COLS = ["對的藥品", "錯的藥品", "總錯次數"]
_PAIR_AGG_COLS = ["藥品組合", "對的藥品", "錯的藥品"]


def get_top_drug_pairs_per_window(dfs_named, top_n=10):
    """各區間最常錯的藥品組合，回傳 {name: DataFrame}。
    若某區間缺少必要欄位或無資料，該區間回傳空 DataFrame，其他區間不受影響。
    """
    results = {}
    for name, df in dfs_named.items():
        try:
            if "藥品組合" not in df.columns:
                logger.error("區間 %s 缺少「藥品組合」欄位，跳過", name)
                results[name] = pd.DataFrame(columns=_TOP_PAIR_COLS)
                continue

            clean = df.dropna(subset=["藥品組合"]).copy()
            if clean.empty:
                results[name] = pd.DataFrame(columns=_TOP_PAIR_COLS)
                continue

            if not all(c in clean.columns for c in _PAIR_AGG_COLS):
                logger.error("區間 %s 缺少必要藥品欄位，跳過", name)
                results[name] = pd.DataFrame(columns=_TOP_PAIR_COLS)
                continue

            base = (
                clean.groupby("藥品組合")
                .agg(
                    錯誤次數=("藥品組合", "size"),
                    對的藥品=("對的藥品", "first"),
                    錯的藥品=("錯的藥品", "first"),
                )
                .reset_index()
                .sort_values("錯誤次數", ascending=False)
                .head(top_n)
            )

            sub = clean[clean["藥品組合"].isin(set(base["藥品組合"]))]
            results[name] = _add_direction_and_source(base, sub, "錯誤次數")
        except Exception as e:
            logger.error("區間 %s 藥品組合處理失敗：%s", name, e, exc_info=True)
            results[name] = pd.DataFrame(columns=_TOP_PAIR_COLS)

    return results


def get_cross_window_drug_pairs(dfs_named, top_n=20):
    """跨區間重複出現的高風險藥品組合，總錯次數排序。
    若所有區間均缺少「藥品組合」欄位或無資料，回傳帶正確欄位的空 DataFrame。
    """
    _empty = pd.DataFrame(columns=_CROSS_PAIR_COLS)

    if not dfs_named:
        return _empty

    valid_dfs = []
    for name, df in dfs_named.items():
        if "藥品組合" not in df.columns:
            logger.error("跨區間彙總：區間 %s 缺少「藥品組合」欄位，略過", name)
            continue
        sub = df.dropna(subset=["藥品組合"])
        if not sub.empty:
            valid_dfs.append(sub)

    if not valid_dfs:
        logger.error("跨區間彙總：所有區間均無有效藥品組合資料，回傳空結果")
        return _empty

    all_df = pd.concat(valid_dfs, ignore_index=True)
    if all_df.empty:
        return _empty

    if not all(c in all_df.columns for c in _PAIR_AGG_COLS):
        logger.error("跨區間彙總：缺少必要欄位，回傳空結果")
        return _empty

    base = (
        all_df.groupby("藥品組合")
        .agg(
            總錯次數=("藥品組合", "size"),
            對的藥品=("對的藥品", "first"),
            錯的藥品=("錯的藥品", "first"),
        )
        .reset_index()
        .sort_values(["總錯次數"], ascending=False)
        .head(top_n)
    )

    sub = all_df[all_df["藥品組合"].isin(set(base["藥品組合"]))]
    return _add_direction_and_source(base, sub, "總錯次數")


_NEW_STAFF_REQUIRED = ["調劑人員代碼", "調劑人員", "藥品組合", "對的藥品", "錯的藥品"]


def get_new_staff_errors_per_window(dfs_named, top_n_staff=3, top_n_pairs=10):
    """
    各區間員編最新的新人（調劑人員代碼以 F 開頭，數字最大者最新）的常見錯誤。
    回傳 {name: DataFrame}，含新人代碼與姓名欄位。
    若某區間缺少必要欄位，回傳空 DataFrame，不影響其他區間。
    """
    results = {}
    for name, df in dfs_named.items():
        try:
            missing = [c for c in _NEW_STAFF_REQUIRED if c not in df.columns]
            if missing:
                logger.error("區間 %s 新人分析缺少欄位 %s，跳過", name, missing)
                results[name] = pd.DataFrame(columns=_STAFF_COLS)
                continue

            df_new = df[df["調劑人員代碼"].str.startswith("F", na=False)].copy()
            if df_new.empty:
                results[name] = pd.DataFrame(columns=_STAFF_COLS)
                continue

            df_new["人員編號"] = df_new["調劑人員代碼"].str[1:].astype(int)
            top_staff = (
                df_new.sort_values("人員編號", ascending=False)
                .drop_duplicates(subset=["調劑人員代碼"])
                .head(top_n_staff)
            )
            top_codes = top_staff["調劑人員代碼"]
            top_names = top_staff["調劑人員"]

            df_clean = df_new[df_new["調劑人員代碼"].isin(top_codes)].dropna(subset=["藥品組合"])
            if df_clean.empty:
                results[name] = pd.DataFrame(columns=_STAFF_COLS)
                continue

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
            results[name] = result[_STAFF_COLS]
        except Exception as e:
            logger.error("區間 %s 新人錯誤處理失敗：%s", name, e, exc_info=True)
            results[name] = pd.DataFrame(columns=_STAFF_COLS)

    return results


def get_cross_window_new_staff_summary(new_staff_results, top_n=10):
    """匯總新人跨區間常見錯誤，依總錯次數排序。
    若輸入為空或所有區間均無資料，回傳帶正確欄位的空 DataFrame。
    """
    _empty = pd.DataFrame(columns=_STAFF_SUMMARY_COLS)
    if not new_staff_results:
        return _empty

    valid = [res for res in new_staff_results.values() if not res.empty]
    if not valid:
        return _empty

    all_df = pd.concat(valid, ignore_index=True)
    if all_df.empty:
        return _empty

    if not all(c in all_df.columns for c in _STAFF_SUMMARY_COLS):
        logger.error("新人彙總：缺少必要欄位，回傳空結果")
        return _empty

    return (
        all_df.assign(
            藥品組合=lambda d: d[["對的藥品", "錯的藥品"]].apply(
                lambda x: tuple(sorted(x)), axis=1
            )
        )
        .groupby("藥品組合")
        .agg(
            總錯次數=("總錯次數", "sum"),
            對的藥品=("對的藥品", "first"),
            錯的藥品=("錯的藥品", "first"),
        )
        .reset_index()
        .sort_values(["總錯次數"], ascending=False)
        .head(top_n)
    )


def calc_weekday_source_trend(dfs_named, min_sample=3):
    """
    計算各區間星期×調劑來源的錯誤比例趨勢。
    低於 min_sample 的格子設為 NaN（樣本不足，不討論來源分布）。

    回傳:
        trend_df   — 長表（用於折線圖），含「星期」「區間」及各來源比例欄
        heatmap_df — 長表（用於熱圖），比例以分數表示
    若 dfs_named 為空或缺少必要欄位，回傳兩個空 DataFrame。
    """
    _empty = pd.DataFrame(), pd.DataFrame()
    if not dfs_named:
        logger.error("calc_weekday_source_trend：dfs_named 為空，跳過計算")
        return _empty

    trend_rows = []
    for name, df in dfs_named.items():
        if "星期" not in df.columns or "調劑來源" not in df.columns:
            logger.error("區間 %s 缺少「星期」或「調劑來源」欄位，跳過", name)
            continue
        temp_count = df.groupby(["星期", "調劑來源"]).size().unstack(fill_value=0)
        temp_ratio = temp_count.div(temp_count.sum(axis=1), axis=0)
        temp_ratio["總數"] = temp_count.sum(axis=1)
        temp_ratio["區間"] = name
        for src in SOURCES:
            if src in temp_ratio.columns:
                temp_ratio.loc[temp_ratio["總數"] < min_sample, src] = np.nan
        trend_rows.append(temp_ratio.reset_index())

    if not trend_rows:
        return _empty

    trend_df = pd.concat(trend_rows, ignore_index=True)
    trend_df["星期"] = pd.Categorical(trend_df["星期"], categories=WEEKDAY_ORDER, ordered=True)
    trend_df["_sort"] = pd.to_datetime(trend_df["區間"].str[:7])
    trend_df = trend_df.sort_values("_sort").drop(columns="_sort")

    heatmap_rows = []
    for name, df in dfs_named.items():
        if "星期" not in df.columns or "調劑來源" not in df.columns:
            continue
        temp_count = df.groupby(["星期", "調劑來源"]).size().unstack(fill_value=0)
        temp_count = temp_count.where(temp_count >= min_sample)
        temp_ratio = temp_count.div(temp_count.sum(axis=1), axis=0)
        temp_ratio["區間"] = name
        heatmap_rows.append(temp_ratio.reset_index())
    heatmap_df = pd.concat(heatmap_rows, ignore_index=True) if heatmap_rows else pd.DataFrame()

    return trend_df, heatmap_df


def calc_error_reason_trend(dfs_named):
    """
    計算各區間錯誤原因佔比，回傳百分比 DataFrame。
    行 = 區間（依時間排序），列 = 各錯誤原因。
    若 dfs_named 為空或缺少「錯誤原因」欄位，回傳空 DataFrame。
    """
    if not dfs_named:
        logger.error("calc_error_reason_trend：dfs_named 為空，跳過計算")
        return pd.DataFrame()

    all_tables = []
    for name, df in dfs_named.items():
        if "錯誤原因" not in df.columns:
            logger.error("區間 %s 缺少「錯誤原因」欄位，跳過", name)
            continue
        table = df.dropna(subset=["錯誤原因"])["錯誤原因"].value_counts(normalize=True)
        table.name = name
        all_tables.append(table)

    if not all_tables:
        return pd.DataFrame()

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


# ─────────────────────────────────────────────────────────────────────────────
# 年度統計：錯誤率最高的藥 / 4 級管制藥品組合
# ─────────────────────────────────────────────────────────────────────────────

# 藥名中出現「管4」即視為第四級管制藥品（同時接受全形 ４ 與 國字 四）
CONTROLLED4_PATTERN = r"管\s*[4４四]"


def slice_period(df_all, end_period=None, months=12):
    """
    取 end_period（含）往回 months 個月的資料。end_period 未給時取資料最後一個月。
    回傳 (子集 DataFrame, 起始 Period, 結束 Period)。
    """
    ym = df_all["開藥日"].dt.to_period("M")
    end = pd.Period(end_period, freq="M") if end_period else ym.max()
    start = end - (months - 1)
    return df_all[(ym >= start) & (ym <= end)].copy(), start, end


def slice_year(df_all, year):
    """取某一西元年（1/1–12/31）的資料。"""
    sub = df_all[df_all["開藥日"].dt.year == int(year)].copy()
    return sub, pd.Period(f"{year}-01", freq="M"), pd.Period(f"{year}-12", freq="M")


def _code_name_map(df):
    """藥品代碼 → 藥品名稱（同代碼多種寫法時取最常出現者）。"""
    long = pd.concat([
        df[["對的藥品代碼", "對的藥品"]].set_axis(["代碼", "名稱"], axis=1),
        df[["錯的藥品代碼", "錯的藥品"]].set_axis(["代碼", "名稱"], axis=1),
    ]).dropna()
    long["代碼"] = long["代碼"].astype(str)
    return long.groupby("代碼")["名稱"].agg(lambda s: s.astype(str).value_counts().idxmax())


_TOP_DRUG_COLS = [
    "藥品代碼", "藥品名稱", "涉及錯誤筆數", "錯誤率",
    "應給此藥卻配錯", "誤給成此藥", "數量劑量錯",
    "Dispensing Error", "Near Miss", "門診", "住院", "急診",
]


def get_top_error_drugs(df, top_n=20):
    """
    期間內「錯誤率」最高的藥品。

    資料只有錯誤紀錄、沒有各藥品的總調劑量，因此錯誤率定義為：
        錯誤率 = 該藥品涉及的錯誤筆數 ÷ 期間內全部錯誤筆數
    一筆錯誤會同時涉及「對的藥」與「錯的藥」兩個藥品，所以各藥錯誤率加總會超過 100%。
    同一筆紀錄中對錯藥相同或沒有錯的藥（數量錯 / 劑量錯）只算一次。

    回傳 (DataFrame, 期間總錯誤筆數)。
    """
    total = len(df)
    if total == 0:
        return pd.DataFrame(columns=_TOP_DRUG_COLS), 0

    d = df.reset_index(drop=True).copy()
    d["_rid"] = d.index
    r_code = d["對的藥品代碼"].astype("string")
    w_code = d["錯的藥品代碼"].astype("string")
    # 錯的藥品代碼空白 = 數量錯 / 劑量錯（沒有拿錯藥），與對錯代碼相同一樣處理
    same = (r_code == w_code).fillna(False) | w_code.isna()

    right = d[r_code.notna()].assign(
        代碼=r_code[r_code.notna()].astype(str),
        角色=np.where(same[r_code.notna()], "數量劑量錯", "應給此藥卻配錯"),
    )
    wrong = d[w_code.notna() & ~same].assign(
        代碼=w_code[w_code.notna() & ~same].astype(str), 角色="誤給成此藥",
    )
    long = pd.concat([right, wrong], ignore_index=True)
    long = long.drop_duplicates(subset=["_rid", "代碼"])  # 每筆錯誤每個藥最多算一次
    if long.empty:
        return pd.DataFrame(columns=_TOP_DRUG_COLS), total

    out = long.groupby("代碼").size().rename("涉及錯誤筆數").to_frame()
    for part in ["角色", "錯誤狀態", "扣庫別"]:
        out = out.join(long.groupby(["代碼", part]).size().unstack(fill_value=0))
    for c in _TOP_DRUG_COLS[4:]:
        if c not in out.columns:
            out[c] = 0
    out = out.fillna(0)

    out["錯誤率"] = out["涉及錯誤筆數"] / total
    names = _code_name_map(d)
    out = out.reset_index().rename(columns={"代碼": "藥品代碼"})
    out["藥品名稱"] = out["藥品代碼"].map(names).fillna(out["藥品代碼"])
    out = out.sort_values(["涉及錯誤筆數", "Dispensing Error"], ascending=False).head(top_n)
    for c in _TOP_DRUG_COLS:
        if c not in ("藥品代碼", "藥品名稱", "錯誤率"):
            out[c] = out[c].astype(int)
    return out[_TOP_DRUG_COLS].reset_index(drop=True), total


_C4_COLS = [
    "藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A",
    "Dispensing Error", "Near Miss",
    "佔管4組合錯誤", "佔全部錯誤", "門診", "住院", "急診",
    "藥品A代碼", "藥品B代碼",
]


def is_controlled4(names):
    """藥名 Series → 是否為第四級管制藥（名稱含「管4」）。"""
    return names.astype(str).str.contains(CONTROLLED4_PATTERN, regex=True, na=False)


def get_controlled4_pair_errors(df):
    """
    第四級管制藥品互相配錯的組合統計（例如 Xanax ⇄ Ativan、Eurodin ⇄ Erispan-S）。

    條件：「對的藥品」與「錯的藥品」名稱都含「管4」，且兩者是不同藥品（排除數量錯）。
    組合不分方向（A→B 與 B→A 視為同一組），藥品A 為較常「應給卻被配錯」的那一方。

        佔管4組合錯誤 = 該組合次數 ÷ 期間內所有管4⇄管4 組合錯誤次數
        佔全部錯誤     = 該組合次數 ÷ 期間內全部錯誤筆數

    回傳 (DataFrame, 摘要 dict)。
    """
    total_all = len(df)
    summary = {"全部錯誤": total_all, "管4組合錯誤": 0, "管4數量錯": 0, "涉及管4錯誤": 0}
    if total_all == 0:
        return pd.DataFrame(columns=_C4_COLS), summary

    r4 = is_controlled4(df["對的藥品"])
    w4 = is_controlled4(df["錯的藥品"])
    r_code = df["對的藥品代碼"].astype(str)
    w_code = df["錯的藥品代碼"].astype(str)
    same = r_code == w_code

    summary["涉及管4錯誤"] = int((r4 | w4).sum())
    summary["管4數量錯"] = int((r4 & ((w4 & same) | df["錯的藥品代碼"].isna())).sum())

    c4 = df[r4 & w4 & ~same & df["藥品組合"].notna()].copy()
    summary["管4組合錯誤"] = len(c4)
    if c4.empty:
        return pd.DataFrame(columns=_C4_COLS), summary

    # 以「藥名」組成不分方向的組合鍵：同一藥品即使有不同代碼也會合併在同一組
    _norm = lambda s: s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    c4["_rn"] = _norm(c4["對的藥品"])
    c4["_wn"] = _norm(c4["錯的藥品"])
    c4 = c4[c4["_rn"] != c4["_wn"]]
    summary["管4組合錯誤"] = len(c4)
    if c4.empty:
        return pd.DataFrame(columns=_C4_COLS), summary
    c4["_x"] = np.where(c4["_rn"] < c4["_wn"], c4["_rn"], c4["_wn"])
    c4["_y"] = np.where(c4["_rn"] < c4["_wn"], c4["_wn"], c4["_rn"])
    c4["_pair"] = c4["_x"] + "\x1f" + c4["_y"]
    c4["_xy"] = c4["_rn"] == c4["_x"]

    g = c4.groupby("_pair")
    out = pd.DataFrame({
        "錯誤次數": g.size(),
        "_x": g["_x"].first(),
        "_y": g["_y"].first(),
        "_n_xy": g["_xy"].sum().astype(int),
    })
    out["_n_yx"] = out["錯誤次數"] - out["_n_xy"]
    for part in ["錯誤狀態", "扣庫別"]:
        out = out.join(c4.groupby(["_pair", part]).size().unstack(fill_value=0))
    for c in ["Dispensing Error", "Near Miss", "門診", "住院", "急診"]:
        if c not in out.columns:
            out[c] = 0
    out = out.fillna(0)

    # 以較常見的方向決定 A / B（A = 較常「應給卻被配錯」的藥）
    swap = out["_n_yx"] > out["_n_xy"]
    out["藥品A"] = np.where(swap, out["_y"], out["_x"])
    out["藥品B"] = np.where(swap, out["_x"], out["_y"])
    out["A配成B"] = np.where(swap, out["_n_yx"], out["_n_xy"])
    out["B配成A"] = np.where(swap, out["_n_xy"], out["_n_yx"])

    name_codes = pd.concat([
        c4[["_rn", "對的藥品代碼"]].set_axis(["n", "c"], axis=1),
        c4[["_wn", "錯的藥品代碼"]].set_axis(["n", "c"], axis=1),
    ]).dropna().astype(str).groupby("n")["c"].agg(lambda x: "/".join(sorted(set(x))))
    out["藥品A代碼"] = out["藥品A"].map(name_codes)
    out["藥品B代碼"] = out["藥品B"].map(name_codes)
    out["佔管4組合錯誤"] = out["錯誤次數"] / len(c4)
    out["佔全部錯誤"] = out["錯誤次數"] / total_all
    for c in ["錯誤次數", "A配成B", "B配成A", "Dispensing Error", "Near Miss", "門診", "住院", "急診"]:
        out[c] = out[c].astype(int)

    out = out.sort_values(["錯誤次數", "Dispensing Error"], ascending=False)
    return out[_C4_COLS].reset_index(drop=True), summary
