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


_PAIR_COLS = [
    "藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A",
    "Dispensing Error", "Near Miss",
    "佔配錯組合", "佔全部錯誤", "門診", "住院", "急診",
    "藥品A代碼", "藥品B代碼",
]
_C4_COLS = [c if c != "佔配錯組合" else "佔管4組合錯誤" for c in _PAIR_COLS]


def is_controlled4(names):
    """藥名 Series → 是否為第四級管制藥（名稱含「管4」）。"""
    return names.astype(str).str.contains(CONTROLLED4_PATTERN, regex=True, na=False)


def _norm_name(s):
    return s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def _drug_key(s):
    """
    比對「是不是同一個藥」用的鍵：全形轉半形、去掉 [口服] 之類標籤、< > * ☆ ▲ 與空白、轉小寫。
    例如「[口錠] Perampanel (Fycompa) F.C. <２mg>/tab」與「Perampanel (Fycompa) F.C. 2mg/tab」視為同一藥。
    空值回傳空字串。
    """
    import unicodedata
    k = s.astype("string").fillna("").astype(str).map(lambda x: unicodedata.normalize("NFKC", x))
    k = k.str.replace(r"\[[^\]]*\]", "", regex=True)
    k = k.str.replace(r"[<>*☆★▲△\s]", "", regex=True)
    return k.str.lower()


def wrong_drug_mask(df):
    """
    哪些錯誤是「拿錯藥」（對、錯藥是不同藥品）。
    - 對、錯藥代碼都有填：代碼不同，且藥名（正規化後）也不同。
    - 錯的藥品代碼空白，但錯的藥品名稱有填：依藥名判斷，名稱（正規化後）與對的藥不同才算拿錯藥。
    - 錯的藥品代碼與名稱都空白：數量錯 / 劑型錯等，不算拿錯藥。
    """
    rc = df["對的藥品代碼"].astype("string")
    wc = df["錯的藥品代碼"].astype("string")
    rk, wk = _drug_key(df["對的藥品"]), _drug_key(df["錯的藥品"])
    same_code = (rc.notna() & wc.notna() & (rc == wc)).fillna(False).astype(bool)
    has_wrong = wc.notna() | (wk != "")
    diff_name = (wk == "") | (rk != wk)
    return (has_wrong & ~same_code & diff_name).astype(bool)


def get_drug_pair_errors(df, controlled4_only=False):
    """
    「藥品組合」配錯排名：對的藥品 ⇄ 錯的藥品，不分方向（A→B 與 B→A 合併為同一組）。

    只計「拿錯藥」的錯誤（對、錯藥是不同藥品）；數量錯 / 劑量錯不列入。
    controlled4_only=True 時只取兩邊名稱都含「管4」的組合。
    藥品A 為較常「應給卻被配錯」的那一方。

        佔配錯組合 = 該組合次數 ÷ 期間內所有（符合條件的）配錯組合次數
        佔全部錯誤 = 該組合次數 ÷ 期間內全部錯誤筆數

    回傳 (DataFrame, 摘要 dict：全部錯誤 / 配錯組合錯誤)。
    """
    total_all = len(df)
    summary = {"全部錯誤": total_all, "配錯組合錯誤": 0}
    if total_all == 0:
        return pd.DataFrame(columns=_PAIR_COLS), summary

    mask = wrong_drug_mask(df)
    if controlled4_only:
        mask &= is_controlled4(df["對的藥品"]) & is_controlled4(df["錯的藥品"])
    p = df[mask].copy()

    # 以「藥名」組成不分方向的組合鍵：同一藥品即使有不同代碼也會合併在同一組
    p["_rn"] = _norm_name(p["對的藥品"])
    # 錯的藥品名稱空白（只有代碼）時以代碼代替，避免組合名稱是 nan
    p["_wn"] = _norm_name(p["錯的藥品"].fillna(p["錯的藥品代碼"]))
    summary["配錯組合錯誤"] = len(p)
    if p.empty:
        return pd.DataFrame(columns=_PAIR_COLS), summary
    p["_x"] = np.where(p["_rn"] < p["_wn"], p["_rn"], p["_wn"])
    p["_y"] = np.where(p["_rn"] < p["_wn"], p["_wn"], p["_rn"])
    p["_pair"] = p["_x"] + "\x1f" + p["_y"]
    p["_xy"] = p["_rn"] == p["_x"]

    g = p.groupby("_pair")
    out = pd.DataFrame({
        "錯誤次數": g.size(),
        "_x": g["_x"].first(),
        "_y": g["_y"].first(),
        "_n_xy": g["_xy"].sum().astype(int),
    })
    out["_n_yx"] = out["錯誤次數"] - out["_n_xy"]
    for part in ["錯誤狀態", "扣庫別"]:
        if part in p.columns:
            out = out.join(p.groupby(["_pair", part]).size().unstack(fill_value=0))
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
        p[["_rn", "對的藥品代碼"]].set_axis(["n", "c"], axis=1),
        p[["_wn", "錯的藥品代碼"]].set_axis(["n", "c"], axis=1),
    ]).dropna().astype(str).groupby("n")["c"].agg(lambda x: "/".join(sorted(set(x))))
    out["藥品A代碼"] = out["藥品A"].map(name_codes)
    out["藥品B代碼"] = out["藥品B"].map(name_codes)
    out["佔配錯組合"] = out["錯誤次數"] / len(p)
    out["佔全部錯誤"] = out["錯誤次數"] / total_all
    for c in ["錯誤次數", "A配成B", "B配成A", "Dispensing Error", "Near Miss", "門診", "住院", "急診"]:
        out[c] = out[c].astype(int)

    out = out.sort_values(["錯誤次數", "Dispensing Error"], ascending=False)
    return out[_PAIR_COLS].reset_index(drop=True), summary


def get_controlled4_pair_errors(df):
    """
    第四級管制藥品互相配錯的組合統計（例如 Xanax ⇄ Ativan、Eurodin ⇄ Erispan-S）。
    條件：「對的藥品」與「錯的藥品」名稱都含「管4」，且兩者是不同藥品（排除數量錯）。

        佔管4組合錯誤 = 該組合次數 ÷ 期間內所有管4⇄管4 組合錯誤次數

    回傳 (DataFrame, 摘要 dict)。
    """
    pairs, s = get_drug_pair_errors(df, controlled4_only=True)
    pairs = pairs.rename(columns={"佔配錯組合": "佔管4組合錯誤"})
    summary = {"全部錯誤": s["全部錯誤"], "管4組合錯誤": s["配錯組合錯誤"],
               "管4數量錯": 0, "管4與非管4搞混": 0, "管4其他": 0, "涉及管4錯誤": 0}
    if len(df):
        r4 = is_controlled4(df["對的藥品"])
        w4 = is_controlled4(df["錯的藥品"])
        wrong = wrong_drug_mask(df)
        involved = r4 | w4
        summary["涉及管4錯誤"] = int(involved.sum())
        # 涉及管4 的錯誤 = 管4⇄管4 互相配錯 + 管4 與非管4 藥搞混 + 管4 品項正確但數量/劑型錯（+ 其他）
        summary["管4數量錯"] = int((involved & ~wrong).sum())
        summary["管4與非管4搞混"] = int((involved & wrong & (r4 ^ w4)).sum())
        summary["管4其他"] = (summary["涉及管4錯誤"] - summary["管4組合錯誤"]
                            - summary["管4數量錯"] - summary["管4與非管4搞混"])
    return pairs[_C4_COLS], summary


# ─────────────────────────────────────────────────────────────────────────────
# 近期警示：錯誤上升的藥品組合 / 藥品、疑似換廠（同代碼商品名改變）
# ─────────────────────────────────────────────────────────────────────────────

ALERT_NEW, ALERT_UP, ALERT_HIGH = "🆕 新出現", "📈 上升", "🔁 持續高發"
_ALERT_ORDER = {ALERT_NEW: 0, ALERT_UP: 1, ALERT_HIGH: 2}


def _alert_windows(df_all, recent_months, base_months, end_period=None):
    ym = df_all["開藥日"].dt.to_period("M")
    end = pd.Period(end_period, freq="M") if end_period else ym.max()
    r_start = end - (recent_months - 1)
    b_start = r_start - base_months
    months = pd.period_range(b_start, end, freq="M")
    return ym, end, r_start, b_start, months


def _classify(recent, base, recent_months, base_months, min_recent, ratio):
    r_avg = recent / recent_months
    b_avg = base / base_months
    if recent < min_recent:
        return None, r_avg, b_avg, np.nan
    if base == 0:
        return ALERT_NEW, r_avg, b_avg, np.inf
    x = r_avg / b_avg
    return (ALERT_UP if x >= ratio else ALERT_HIGH), r_avg, b_avg, x


def _alert_frame(keys_df, key_col, ym, r_start, b_start, months, recent_months, base_months,
                 min_recent, ratio):
    """keys_df: 每列一筆（錯誤 × 鍵）的長表，含 key_col 與 _ym。"""
    d = keys_df[(keys_df["_ym"] >= b_start)]
    if d.empty:
        return pd.DataFrame()
    monthly = d.groupby([key_col, "_ym"]).size().unstack(fill_value=0)
    monthly = monthly.reindex(columns=months, fill_value=0)
    rec_cols = [m for m in months if m >= r_start]
    base_cols = [m for m in months if m < r_start]
    rows = []
    for k, row in monthly.iterrows():
        rc, bc = int(row[rec_cols].sum()), int(row[base_cols].sum())
        status, r_avg, b_avg, x = _classify(rc, bc, recent_months, base_months, min_recent, ratio)
        if status is None:
            continue
        rows.append({key_col: k, "狀態": status, "近期次數": rc, "前期次數": bc,
                     "近期月均": r_avg, "前期月均": b_avg, "倍數": x,
                     "每月趨勢": row.tolist(),
                     "最近發生": d.loc[d[key_col] == k, "開藥日"].max()})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_o"] = out["狀態"].map(_ALERT_ORDER)
    out = out.sort_values(["_o", "近期次數", "倍數"], ascending=[True, False, False]).drop(columns="_o")
    return out.reset_index(drop=True)


def get_rising_pair_alerts(df_all, recent_months=3, base_months=9, min_recent=3, ratio=2.0,
                           end_period=None):
    """
    近期錯誤上升的「藥品組合」（A⇄B，不分方向；只計拿錯藥）。
      近期 = 最後 recent_months 個月；前期 = 再往前 base_months 個月。
      🆕 新出現：前期 0 次、近期 ≥ min_recent 次
      📈 上升：近期月均 ≥ ratio × 前期月均，且近期 ≥ min_recent 次
      🔁 持續高發：近期 ≥ min_recent 次，但沒有明顯上升
    """
    ym, end, r_start, b_start, months = _alert_windows(df_all, recent_months, base_months, end_period)
    d = df_all[(ym >= b_start) & (ym <= end) & wrong_drug_mask(df_all)].copy()
    if d.empty:
        return pd.DataFrame()
    d["_ym"] = d["開藥日"].dt.to_period("M")
    rn = _norm_name(d["對的藥品"])
    wn = _norm_name(d["錯的藥品"].fillna(d["錯的藥品代碼"]))
    d["_pair"] = np.where(rn < wn, rn + "\x1f" + wn, wn + "\x1f" + rn)
    out = _alert_frame(d, "_pair", ym, r_start, b_start, months, recent_months, base_months,
                       min_recent, ratio)
    if out.empty:
        return out
    # 以整段期間較常見的方向決定 A / B
    pairs, _ = get_drug_pair_errors(d)
    ab = {"\x1f".join(sorted([a, b])): (a, b, x, y)
          for a, b, x, y in zip(pairs["藥品A"], pairs["藥品B"], pairs["A配成B"], pairs["B配成A"])}
    out["藥品A"] = out["_pair"].map(lambda k: ab.get(k, k.split("\x1f"))[0])
    out["藥品B"] = out["_pair"].map(lambda k: ab.get(k, k.split("\x1f"))[1])
    cols = ["狀態", "藥品A", "藥品B", "近期次數", "前期次數", "近期月均", "前期月均", "倍數",
            "每月趨勢", "最近發生"]
    return out[cols]


def get_rising_drug_alerts(df_all, recent_months=3, base_months=9, min_recent=3, ratio=2.0,
                           end_period=None):
    """近期錯誤上升的「單一藥品」（該藥是對的藥或錯的藥都算，每筆錯誤每個藥只算一次）。"""
    ym, end, r_start, b_start, months = _alert_windows(df_all, recent_months, base_months, end_period)
    d = df_all[(ym >= b_start) & (ym <= end)].reset_index(drop=True).copy()
    if d.empty:
        return pd.DataFrame()
    d["_rid"] = d.index
    d["_ym"] = d["開藥日"].dt.to_period("M")
    long = pd.concat([
        d.assign(代碼=d["對的藥品代碼"], 名稱=d["對的藥品"]),
        d[d["錯的藥品代碼"].notna()].assign(代碼=d["錯的藥品代碼"], 名稱=d["錯的藥品"]),
    ]).dropna(subset=["代碼"])
    long["代碼"] = long["代碼"].astype(str)
    long = long.drop_duplicates(subset=["_rid", "代碼"])
    out = _alert_frame(long, "代碼", ym, r_start, b_start, months, recent_months, base_months,
                       min_recent, ratio)
    if out.empty:
        return out
    latest = (long.dropna(subset=["名稱"]).sort_values("開藥日")
              .groupby("代碼")["名稱"].last().map(lambda s: " ".join(str(s).split())))
    out["藥品名稱"] = out["代碼"].map(latest)
    # 近期跟誰配錯：→ X 應給本藥卻給成 X；← X 應給 X 卻給成本藥；數量錯等 = 品項正確
    rec = d[d["_ym"] >= r_start].assign(_wrong=lambda x: wrong_drug_mask(x))

    def _partners(code):
        pr = _partner_rows(rec, code)
        return "；".join(f"{k} {v}次" for k, v in pr["對象"].value_counts().items())

    out["近期跟誰配錯"] = out["代碼"].map(_partners)
    out = out.rename(columns={"代碼": "藥品代碼"})
    cols = ["狀態", "藥品代碼", "藥品名稱", "近期跟誰配錯", "近期次數", "前期次數", "近期月均",
            "前期月均", "倍數", "每月趨勢", "最近發生"]
    return out[cols]


def _brand_tokens(name):
    """
    從藥名括號內取出「商品名」鍵：只留英文字母，去掉劑型縮寫；
    與括號外學名相同的字（如 Aspirin、Atorvastatin）或「成份:」說明不算商品名。
    """
    import re
    import unicodedata
    n = unicodedata.normalize("NFKC", str(name))
    outside = re.sub(r"\([^()]*\)", " ", n).lower()
    outside_words = set(re.findall(r"[a-z]{4,}", outside))
    toks = set()
    for t in re.findall(r"\(([^()]*)\)", n):
        if "成份" in t or "成分" in t:
            continue
        t = re.sub(r"[^A-Za-z\- ]", " ", t).lower()
        words = [w for w in re.split(r"[\s\-]+", t)
                 if w and w not in {"sol", "oint", "cream", "tab", "cap", "fc", "ma", "n", "p",
                                    "xl", "sr", "la", "pr", "od", "xr", "inhalation", "easy",
                                    "orabase", "protect", "chrono", "respules", "f", "c"}]
        words = [w for w in words if w not in outside_words]
        key = "".join(words)
        if len(key) >= 4:
            toks.add(key)
    return frozenset(toks)


def _partner_rows(d, code, since=None):
    """
    某藥品代碼的每筆錯誤，及「跟誰配錯」：
      → X：應給本藥，卻給成 X
      ← X：應給 X，卻給成本藥
      數量錯等：品項正確（數量 / 劑型等錯）
    d 需含 wrong_drug_mask 結果欄 _wrong（沒有時自動計算）。
    """
    if "_wrong" not in d.columns:
        d = d.assign(_wrong=wrong_drug_mask(d))
    rc = d["對的藥品代碼"].astype("string")
    wc = d["錯的藥品代碼"].astype("string")
    sel = (rc == code).fillna(False) | (wc == code).fillna(False)
    if since is not None:
        sel &= d["開藥日"].dt.to_period("M") >= since
    x = d[sel].copy()
    if x.empty:
        return x.assign(方向=pd.Series(dtype=str), 對象=pd.Series(dtype=str))
    clean = _norm_name
    is_right = (x["對的藥品代碼"].astype("string") == code).fillna(False)
    wn = clean(x["錯的藥品"].fillna(x["錯的藥品代碼"]))
    rn = clean(x["對的藥品"])
    x["方向"] = np.where(~x["_wrong"], "數量錯等",
                np.where(is_right, "給成：應給此藥，卻給成對方", "應給：應給對方，卻給成此藥"))
    x["對象"] = np.where(~x["_wrong"], "數量錯等",
                np.where(is_right, "→ " + wn, "← " + rn))
    x["配錯對象"] = np.where(~x["_wrong"], "（品項正確）", np.where(is_right, wn, rn))
    return x.sort_values("開藥日")


def get_drug_errors_after(df_all, code, since):
    """某藥品代碼自 since（YYYY-MM）起的每筆錯誤明細，含「跟誰配錯」與方向。"""
    x = _partner_rows(df_all, str(code), since=pd.Period(since, freq="M"))
    if x.empty:
        return pd.DataFrame(columns=["開藥日", "方向", "配錯對象", "錯誤類型", "對的數量", "錯的數量",
                                     "扣庫別", "錯誤狀態"])
    cols = [c for c in ["開藥日", "方向", "配錯對象", "錯誤類型", "對的數量", "錯的數量",
                        "扣庫別", "調劑來源", "錯誤狀態"] if c in x.columns]
    out = x[cols].copy()
    out["開藥日"] = out["開藥日"].dt.strftime("%Y-%m-%d")
    return out.reset_index(drop=True)


def detect_brand_changes(df_all, lookback_months=12, end_period=None):
    """
    疑似換廠 / 換商品名：同一個藥品代碼，前後出現不同的商品名（括號內名稱）。

    注意：資料只有錯誤紀錄，所以「新名稱首次出現」是指新名稱第一次出現在錯誤紀錄的月份，
    不一定是實際換廠日；請以藥庫的換廠紀錄確認。
    只列出新名稱在最近 lookback_months 個月內才出現的代碼。
    回傳欄位：藥品代碼、舊名稱、新名稱、新名稱首次出現、換名前月均、換名後月均、換名後次數、每月趨勢、變化。
    """
    if df_all.empty:
        return pd.DataFrame()
    ym_all = df_all["開藥日"].dt.to_period("M")
    end = pd.Period(end_period, freq="M") if end_period else ym_all.max()
    first_month = ym_all.min()
    d = df_all[ym_all <= end].reset_index(drop=True).copy()
    d["_rid"] = d.index
    d["_ym"] = d["開藥日"].dt.to_period("M")
    long = pd.concat([
        d[["_rid", "_ym", "開藥日", "對的藥品代碼", "對的藥品"]].set_axis(["_rid", "_ym", "日", "代碼", "名稱"], axis=1),
        d[["_rid", "_ym", "開藥日", "錯的藥品代碼", "錯的藥品"]].set_axis(["_rid", "_ym", "日", "代碼", "名稱"], axis=1),
    ]).dropna(subset=["代碼", "名稱"])
    long["代碼"] = long["代碼"].astype(str)
    long = long.drop_duplicates(subset=["_rid", "代碼"])
    long["_b"] = long["名稱"].map(_brand_tokens)
    d["_wrong"] = wrong_drug_mask(d)

    since = end - (lookback_months - 1)
    trend_months = pd.period_range(end - 11, end, freq="M")
    rows = []
    for code, g in long.groupby("代碼"):
        gb = g[g["_b"].map(len) > 0].sort_values("日")
        if gb.empty:
            continue
        first_b = gb["_b"].iloc[0]
        newer = gb[gb["_b"].map(lambda b: not (b & first_b))]
        if newer.empty:
            continue
        sw = newer["_ym"].min()
        if sw < since:
            continue
        old_name = " ".join(str(gb[gb["_ym"] < sw]["名稱"].iloc[-1] if (gb["_ym"] < sw).any()
                                else gb["名稱"].iloc[0]).split())
        new_name = " ".join(str(newer["名稱"].iloc[-1]).split())
        before_m = max(1, (sw - first_month).n)
        after_m = max(1, (end - sw).n + 1)
        n_before = int((g["_ym"] < sw).sum())
        n_after = int((g["_ym"] >= sw).sum())
        b_avg, a_avg = n_before / before_m, n_after / after_m
        trend = g.groupby("_ym").size().reindex(trend_months, fill_value=0).tolist()
        change = ("⚠️ 換名後錯誤變多" if (a_avg >= 1.5 * b_avg and n_after >= 2) else "—")
        after = _partner_rows(d, code, since=sw)
        parts = [f"{k} {v}次" for k, v in after["對象"].value_counts().items()]
        rows.append({"變化": change, "藥品代碼": code, "舊名稱": old_name, "新名稱": new_name,
                     "換名後跟誰配錯": "；".join(parts),
                     "新名稱首次出現": sw.strftime("%Y-%m"),
                     "換名前月均": b_avg, "換名後月均": a_avg,
                     "換名前次數": n_before, "換名後次數": n_after, "每月趨勢": trend})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_o"] = (out["變化"] == "—").astype(int)
    return (out.sort_values(["_o", "換名後次數"], ascending=[True, False])
               .drop(columns="_o").reset_index(drop=True))
