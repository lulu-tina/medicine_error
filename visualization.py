# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 視覺化函式

所有 plot_* 函式回傳 Figure 物件（單張圖）或 list[tuple[str, Figure]]（多張圖），
呼叫端負責 plt.show() / st.pyplot(fig) 與 plt.close(fig)。
"""
import os
import warnings

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
SOURCES = ["藥車", "住院線上", "急診", "門診"]


# ─────────────────────────────────────────────────────────────────────────────
# 字型設定
# ─────────────────────────────────────────────────────────────────────────────

def setup_font(base_dir):
    """
    載入中文字型並設定 matplotlib 全域 rcParams。
    優先使用 fonts/NotoSansCJK-Regular.otf；找不到時 fallback 至微軟正黑體。
    回傳 font_prop（FontProperties 物件）。
    """
    font_path = os.path.join(base_dir, "fonts", "NotoSansCJK-Regular.otf")
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        font_prop = fm.FontProperties(fname=font_path)
        print(f"成功載入字體：{font_path}")
    else:
        font_prop = fm.FontProperties(family="Microsoft JhengHei")
        print("警告：找不到指定字體檔，已切換至系統預設中文字體。")

    font_name = font_prop.get_name()
    plt.rcParams["font.sans-serif"]    = [font_name, "Microsoft JhengHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    return font_prop


# ─────────────────────────────────────────────────────────────────────────────
# 月趨勢
# ─────────────────────────────────────────────────────────────────────────────

def plot_monthly_error_trend(monthly_error_rate, font_prop, save_path=None):
    """
    Dispensing Error 月趨勢折線圖。
    save_path 指定時才存檔（例如 "./content/trend.png"）。
    回傳 Figure。
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    y_values = monthly_error_rate.values
    x_labels = monthly_error_rate.index.astype(str)

    ax.plot(x_labels, y_values, marker="o")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    for i, y in enumerate(y_values):
        ax.text(i, y, f"{y * 100:.1f}%", ha="center", va="bottom")

    ax.set_title("Dispensing Error 月趨勢", fontproperties=font_prop)
    ax.set_xlabel("月份", fontproperties=font_prop)
    ax.set_ylabel("錯誤比例 (%)", fontproperties=font_prop)
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 星期分析
# ─────────────────────────────────────────────────────────────────────────────

def plot_weekday_trend_lines(dfs_named, font_prop):
    """各區間調劑錯誤星期趨勢折線圖（所有區間畫在同一張圖上）。回傳 Figure。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in dfs_named.items():
        weekday_error = df["星期"].value_counts(normalize=True).reindex(WEEKDAY_ORDER)
        ax.plot(weekday_error.index, weekday_error.values, marker="o", label=name)

    ax.set_title("各區間調劑錯誤星期趨勢", fontproperties=font_prop)
    ax.set_xlabel("星期", fontproperties=font_prop)
    ax.set_ylabel("比例", fontproperties=font_prop)
    ax.legend(prop=font_prop)
    plt.tight_layout()
    return fig


def plot_weekday_heatmap(dfs_named, font_prop):
    """各區間調劑錯誤星期分布熱圖（區間×星期）。回傳 Figure。"""
    heatmap_data = {
        name: df["星期"].value_counts(normalize=True).reindex(WEEKDAY_ORDER)
        for name, df in dfs_named.items()
    }
    heatmap_df = pd.DataFrame(heatmap_data).T

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(heatmap_df, annot=True, fmt=".1%", cmap="YlOrRd", ax=ax)
    ax.set_title("各區間調劑錯誤星期分布", fontproperties=font_prop)
    ax.set_xlabel("星期", fontproperties=font_prop)
    ax.set_ylabel("時間區間", fontproperties=font_prop)
    plt.tight_layout()
    return fig


def plot_weekday_source_trend_lines(trend_df, font_prop):
    """
    各調劑來源×星期的錯誤比例趨勢折線圖（每個來源一張）。
    回傳 list[tuple[str, Figure]]，tuple 為 (來源名稱, Figure)。
    """
    figures = []
    for src in SOURCES:
        if src not in trend_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.lineplot(data=trend_df, x="區間", y=src, hue="星期", marker="o", sort=False, ax=ax)
        plt.xticks(rotation=45)
        ax.set_title(f"{src}錯誤比例趨勢", fontproperties=font_prop)
        ax.set_xlabel("區間", fontproperties=font_prop)
        ax.set_ylabel("比例", fontproperties=font_prop)
        ax.legend(prop=font_prop)
        plt.tight_layout()
        figures.append((src, fig))
    return figures


def plot_weekday_source_heatmaps(trend_df, font_prop):
    """
    各調劑來源錯誤比例熱圖（星期×區間，每個來源一張）。
    回傳 list[tuple[str, Figure]]，tuple 為 (來源名稱, Figure)。
    """
    figures = []
    for src in SOURCES:
        if src not in trend_df.columns:
            continue
        pivot = (
            trend_df.pivot(index="星期", columns="區間", values=src)
            .reindex(WEEKDAY_ORDER)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(
            pivot, annot=True, fmt=".2f", cmap="YlOrRd",
            annot_kws={"fontproperties": font_prop}, mask=pivot.isna(), ax=ax,
        )
        for label in ax.get_xticklabels():
            label.set_fontproperties(font_prop)
            label.set_rotation(45)
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)
            label.set_rotation(0)
        ax.set_title(f"{src}錯誤比例熱圖", fontproperties=font_prop)
        ax.set_xlabel("區間", fontproperties=font_prop)
        ax.set_ylabel("星期", fontproperties=font_prop)
        plt.tight_layout()
        figures.append((src, fig))
    return figures


def plot_weekday_source_facetgrid(heatmap_df, font_prop):
    """調劑來源別：各區間與星期之錯誤率趨勢分面折線圖（精美版）。回傳 Figure。"""
    font_name = font_prop.get_name()

    df_plot = heatmap_df.copy()
    available_sources = [s for s in SOURCES if s in df_plot.columns]
    for src in available_sources:
        df_plot[src] = df_plot[src] * 100

    df_melted = df_plot.melt(
        id_vars=["星期", "區間"],
        value_vars=available_sources,
        var_name="來源",
        value_name="錯誤比例(%)",
    )
    df_melted["星期"] = pd.Categorical(df_melted["星期"], categories=WEEKDAY_ORDER, ordered=True)

    sns.set_style("whitegrid", {"font.sans-serif": [font_name]})
    g = sns.FacetGrid(
        df_melted, col="來源", hue="星期", col_wrap=2,
        height=5, aspect=1.3, sharey=True,
    )
    g.map(sns.lineplot, "區間", "錯誤比例(%)", marker="o", linewidth=3, markersize=10)

    for ax in g.axes.flat:
        curr_title = ax.get_title().replace("來源 = ", "")
        ax.set_title(
            curr_title, fontproperties=font_prop, fontsize=20, fontweight="bold",
            color="white", bbox=dict(facecolor="#1F4E78", alpha=0.9, pad=8),
        )
        ax.set_xlabel("分析區間 (YYYY-MM)", fontproperties=font_prop, fontsize=16)
        ax.set_ylabel("錯誤比例 (%)", fontproperties=font_prop, fontsize=14)
        for label in ax.get_xticklabels():
            label.set_fontproperties(font_prop)
            label.set_fontsize(12)
            label.set_rotation(45)
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)
            label.set_fontsize(12)

    g.add_legend(title="發生星期", prop=font_prop)
    g._legend.get_title().set_fontproperties(font_prop)
    g._legend.get_title().set_fontsize(15)
    plt.subplots_adjust(top=0.85, hspace=0.5, wspace=0.2)
    g.fig.suptitle(
        "調劑來源別：各區間與星期之錯誤率趨勢深度對比",
        fontproperties=font_prop, fontsize=24, fontweight="bold",
    )
    return g.fig


# ─────────────────────────────────────────────────────────────────────────────
# 錯誤原因
# ─────────────────────────────────────────────────────────────────────────────

def plot_error_reason_pies(dfs_named, font_prop, save_dir=None):
    """
    各區間錯誤原因比例圓餅圖。
    save_dir 指定時才存檔。
    回傳 list[tuple[str, Figure]]，tuple 為 (區間名稱, Figure)。
    """
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    warnings.filterwarnings("ignore")
    threshold = 0.05
    figures = []

    for name, df in dfs_named.items():
        counts = df.dropna(subset=["錯誤原因"])["錯誤原因"].value_counts()
        small = counts[counts / counts.sum() < threshold]
        big   = counts[counts / counts.sum() >= threshold].copy()
        if not small.empty:
            big["其他"] = small.sum()

        fig, ax = plt.subplots(figsize=(5, 5))
        big.plot(
            kind="pie", ax=ax,
            autopct=lambda p: f"{p:.1f}%" if p >= 5 else "",
            startangle=90, colors=plt.cm.Set3.colors,
            pctdistance=0.7, labeldistance=1.1,
            textprops={"fontproperties": font_prop},
        )
        ax.set_title(f"{name} 錯誤原因比例", fontproperties=font_prop)
        ax.set_ylabel("")
        ax.axis("equal")
        plt.tight_layout()

        if save_dir:
            fig.savefig(
                os.path.join(save_dir, f"error_reason_{name}.png"),
                dpi=300, bbox_inches="tight",
            )
        figures.append((name, fig))

    return figures


def plot_error_reason_trend(error_reason_df, font_prop):
    """各區間錯誤原因比例趨勢折線圖（百分比）。回傳 Figure。"""
    ax = error_reason_df.plot(
        kind="line", marker="o", markersize=8, linewidth=2.5,
        figsize=(10, 6), colormap="Set1",
    )
    ax.set_title("各區間錯誤原因比例趨勢 (Trend Analysis)", fontsize=15, fontweight="bold", pad=20)
    ax.set_xlabel("區間", fontsize=12)
    ax.set_ylabel("佔比 (%)", fontsize=12)
    ax.legend(title="錯誤原因", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return ax.get_figure()


# ─────────────────────────────────────────────────────────────────────────────
# 處方量 × 達成率 × 錯誤率
# ─────────────────────────────────────────────────────────────────────────────

def plot_prescription_scatter(merged, font_prop):
    """
    處方量 × <10 分鐘達成率 × 錯誤率散點圖。
    顏色深淺代表錯誤率，並標註前 5% 高風險日期。
    回傳 Figure。
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(
        merged["處方總計"], merged["<10達成率"],
        c=merged["錯誤率"], cmap="Reds", s=80, alpha=0.7,
    )
    sns.regplot(
        x=merged["處方總計"], y=merged["<10達成率"],
        scatter=False, color="blue", line_kws={"linewidth": 2}, ax=ax,
    )

    ax.axvspan(6000, merged["處方總計"].max(), color="orange", alpha=0.1)
    ax.axhspan(0, 50, color="red", alpha=0.1)

    threshold = merged["錯誤率"].quantile(0.95)
    top_outliers = merged[(merged["錯誤率"] >= threshold) & merged["<10達成率"].notna()]
    if len(top_outliers) < 5:
        top_outliers = merged.nlargest(5, "錯誤率")

    target_x, target_y = 7500, 90
    for i, (_, row) in enumerate(top_outliers.iterrows()):
        ax.scatter(row["處方總計"], row["<10達成率"], color="black", s=120, zorder=5)
        ax.annotate(
            f"{row['開藥日'].strftime('%Y-%m-%d')}\n{row['錯誤率']:.2%}",
            xy=(target_x, target_y - i * 10),
            fontsize=9,
            bbox=dict(facecolor="yellow", alpha=0.75, edgecolor="black"),
            zorder=6,
        )

    ax.set_xlabel("處方量", fontsize=12)
    ax.set_ylabel("<10分鐘達成率 (%)", fontsize=12)
    ax.set_title("處方量 × 達成率 × 錯誤率 分布", fontsize=14)
    fig.colorbar(scatter, label="錯誤率")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 年度統計
# ─────────────────────────────────────────────────────────────────────────────

def _wrap(name, width=34):
    """長藥名換行顯示（不截斷）。CJK 字元以 2 個寬度計算。"""
    import textwrap
    name = str(name)
    if sum(2 if ord(c) > 0x2E80 else 1 for c in name) <= width:
        return name
    # 以空白斷行；無空白的超長字串再硬切
    lines, cur, cur_w = [], "", 0
    for tok in name.split():
        w = sum(2 if ord(c) > 0x2E80 else 1 for c in tok) + (1 if cur else 0)
        if cur and cur_w + w > width:
            lines.append(cur)
            cur, cur_w = tok, w - 1
        else:
            cur = f"{cur} {tok}" if cur else tok
            cur_w += w
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        out.extend(textwrap.wrap(ln, width) or [ln])
    return "\n".join(out)


def _hbar(labels, values, annotations, title, xlabel, font_prop, color):
    n = len(labels)
    n_lines = [str(l).count("\n") + 1 for l in labels]
    slot = [0.30 * k + 0.32 for k in n_lines]          # 每列高度依行數調整
    centers, y = [], 0.0
    for h in slot:
        centers.append(y + h / 2)
        y += h
    fig_h = max(2.4, y + 1.3)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    bar_h = [min(0.55, h * 0.7) for h in slot]
    ax.barh(centers, values, color=color, height=bar_h)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels, fontproperties=font_prop, fontsize=9.5, linespacing=1.15)
    ax.set_ylim(y, 0)
    vmax = max(values) if len(values) else 1
    for c, v, txt in zip(centers, values, annotations):
        ax.text(v + vmax * 0.01, c, txt, va="center", fontsize=9, fontproperties=font_prop)
    ax.set_xlim(0, vmax * 1.35)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title(title, fontproperties=font_prop)
    ax.set_xlabel(xlabel, fontproperties=font_prop)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_top_error_drugs(top_df, font_prop, title="錯誤率最高的藥品", save_path=None):
    """錯誤率最高藥品橫條圖（輸入為 analysis.get_top_error_drugs 結果）。回傳 Figure。"""
    labels = [_wrap(n) for n in top_df["藥品名稱"]]
    ann = [f"{c} 筆 ({r:.1%})" for c, r in zip(top_df["涉及錯誤筆數"], top_df["錯誤率"])]
    fig = _hbar(labels, top_df["涉及錯誤筆數"].tolist(), ann, title,
                "涉及錯誤筆數", font_prop, "#2563eb")
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_controlled4_pairs(pairs_df, font_prop, title="4 級管制藥品配錯組合（A⇄B 合併計算）", save_path=None):
    """管4 組合錯誤橫條圖（輸入為 analysis.get_controlled4_pair_errors 結果）。回傳 Figure。"""
    # 一列 = 一組藥品組合（A→B 與 B→A 已合併），依合計次數排序
    labels = [f"{_wrap(a, 40)}\n⇄ {_wrap(b, 38)}" for a, b in zip(pairs_df["藥品A"], pairs_df["藥品B"])]
    ann = [
        f"{c} 次 ({r:.1%})｜A→B {ab}、B→A {ba}"
        for c, r, ab, ba in zip(pairs_df["錯誤次數"], pairs_df["佔管4組合錯誤"],
                                pairs_df["A配成B"], pairs_df["B配成A"])
    ]
    fig = _hbar(labels, pairs_df["錯誤次數"].tolist(), ann, title,
                "錯誤次數", font_prop, "#b91c1c")
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 互動式（Plotly）排名圖：給 Streamlit 用，滿版寬、字大、可滑鼠查看明細
# ─────────────────────────────────────────────────────────────────────────────

_PLOTLY_FONT = "Noto Sans TC, Microsoft JhengHei, PingFang TC, sans-serif"


def _clean(name):
    import re
    return re.sub(r"\s+", " ", str(name)).strip()


def _html(name):
    return _clean(name).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plotly_pair_ranking(pairs_df, pct_col, pct_label, dark="#1d4ed8", light="#93c5fd",
                        top_n=15):
    """
    藥品組合排行榜（A⇄B）。每一列：上方是「名次. 藥品A ⇄ 藥品B」，下方是堆疊橫條
    （深色 = A 配成 B，淺色 = B 配成 A），右端標示合計次數與比例。
    pairs_df 為 analysis.get_drug_pair_errors / get_controlled4_pair_errors 的結果。
    """
    import plotly.graph_objects as go

    d = pairs_df.head(top_n).reset_index(drop=True)
    n = len(d)
    ys = list(range(n))
    a = [_html(x) for x in d["藥品A"]]
    b = [_html(x) for x in d["藥品B"]]
    total = d["錯誤次數"].tolist()
    vmax = max(total) if total else 1

    hover_ab = [f"<b>應給</b> {x}<br><b>給成</b> {y}<br>%{{x}} 次<extra></extra>" for x, y in zip(a, b)]
    hover_ba = [f"<b>應給</b> {y}<br><b>給成</b> {x}<br>%{{x}} 次<extra></extra>" for x, y in zip(a, b)]

    fig = go.Figure()
    fig.add_bar(y=ys, x=d["A配成B"], orientation="h", name="A 配成 B（應給 A，給成 B）",
                marker_color=dark, width=0.42, hovertemplate=hover_ab)
    fig.add_bar(y=ys, x=d["B配成A"], orientation="h", name="B 配成 A（應給 B，給成 A）",
                marker_color=light, width=0.42, hovertemplate=hover_ba)

    for i in ys:
        # 名次 + 組合名稱（放在橫條正上方，整列寬度都能用）
        fig.add_annotation(
            x=0, y=i - 0.27, xref="x", yref="y", xanchor="left", yanchor="bottom",
            showarrow=False, align="left",
            text=(f"<b style='color:#64748b'>{i + 1}.</b>  <b>{a[i]}</b>"
                  f"  <span style='color:{dark}'>⇄</span>  <b>{b[i]}</b>"),
            font=dict(size=15, color="#0f172a"),
        )
        # 右端：合計次數 · 比例
        fig.add_annotation(
            x=total[i], y=i, xref="x", yref="y", xanchor="left", xshift=8,
            showarrow=False,
            text=(f"<b>{total[i]} 次</b>  <span style='color:#64748b'>"
                  f"{d[pct_col].iloc[i]:.1%}　（A→B {d['A配成B'].iloc[i]}、B→A {d['B配成A'].iloc[i]}）</span>"),
            font=dict(size=14, color="#0f172a"),
        )

    fig.update_layout(
        barmode="stack",
        height=max(260, 74 * n + 90),
        margin=dict(l=10, r=20, t=70, b=30),
        font=dict(family=_PLOTLY_FONT, size=14, color="#0f172a"),
        plot_bgcolor="white", paper_bgcolor="white",
        bargap=0,
        legend=dict(orientation="h", x=0, y=0.995, yanchor="top", yref="container",
                    traceorder="normal", font=dict(size=13)),
        hoverlabel=dict(font=dict(family=_PLOTLY_FONT, size=13)),
    )
    fig.update_yaxes(autorange="reversed", range=None, showticklabels=False,
                     showgrid=False, zeroline=False, fixedrange=True)
    fig.update_xaxes(range=[0, vmax * 1.22], dtick=max(1, round(vmax / 8)),
                     showgrid=True, gridcolor="#eef2f7", zeroline=True,
                     zerolinecolor="#cbd5e1", title=dict(text=f"錯誤次數（右端 % = {pct_label}）",
                                                         font=dict(size=13, color="#64748b")),
                     fixedrange=True)
    return fig


def plotly_top_drugs(top_df, color="#2563eb", top_n=15):
    """單一藥品錯誤筆數排行（Plotly）。藥名放在橫條上方，字大、滿版。"""
    import plotly.graph_objects as go

    d = top_df.head(top_n).reset_index(drop=True)
    n = len(d)
    ys = list(range(n))
    vals = d["涉及錯誤筆數"].tolist()
    vmax = max(vals) if vals else 1
    fig = go.Figure(go.Bar(
        y=ys, x=vals, orientation="h", marker_color=color, width=0.42,
        customdata=d[["應給此藥卻配錯", "誤給成此藥", "數量劑量錯"]].values,
        hovertemplate=("應給此藥卻配錯 %{customdata[0]}<br>誤給成此藥 %{customdata[1]}"
                       "<br>數量/劑量錯 %{customdata[2]}<extra></extra>"),
    ))
    for i in ys:
        fig.add_annotation(x=0, y=i - 0.27, xref="x", yref="y", xanchor="left",
                           yanchor="bottom", showarrow=False,
                           text=f"<b style='color:#64748b'>{i + 1}.</b>  <b>{_html(d['藥品名稱'].iloc[i])}</b>",
                           font=dict(size=15))
        fig.add_annotation(x=vals[i], y=i, xref="x", yref="y", xanchor="left", xshift=8,
                           showarrow=False,
                           text=f"<b>{vals[i]} 筆</b>  <span style='color:#64748b'>{d['錯誤率'].iloc[i]:.1%}</span>",
                           font=dict(size=14))
    fig.update_layout(height=max(240, 66 * n + 60), margin=dict(l=10, r=20, t=20, b=30),
                      font=dict(family=_PLOTLY_FONT, size=14, color="#0f172a"),
                      plot_bgcolor="white", paper_bgcolor="white", bargap=0, showlegend=False)
    fig.update_yaxes(autorange="reversed", showticklabels=False, showgrid=False,
                     zeroline=False, fixedrange=True)
    fig.update_xaxes(range=[0, vmax * 1.12], showgrid=True, gridcolor="#eef2f7",
                     title=dict(text="涉及錯誤筆數", font=dict(size=13, color="#64748b")),
                     fixedrange=True)
    return fig
