# -*- coding: utf-8 -*-
"""
調劑錯誤分析系統 — Streamlit 介面（現代化 UI/UX 版）

執行方式：
    streamlit run app.py
"""
import base64
import hmac
import io
import logging
import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import MaxNLocator
from PIL import Image

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.ERROR, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from data_processing import (
    DEFAULT_DATA_DIR,
    _parse_medication_files,
    build_opd_error_rate,
    build_quarterly_windows,
    load_error_files_safely,
)
from storage import MEDICATION_SUBDIR, make_storage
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
    detect_brand_changes,
    get_drug_errors_after,
    get_controlled4_pair_errors,
    get_rising_drug_alerts,
    get_rising_pair_alerts,
    get_drug_pair_errors,
    get_top_error_drugs,
    slice_period,
    slice_year,
)
from visualization import (
    plot_error_reason_pies,
    plot_error_reason_trend,
    plot_monthly_error_trend,
    plot_prescription_scatter,
    plot_weekday_heatmap,
    plot_weekday_source_heatmaps,
    plot_weekday_source_trend_lines,
    plot_weekday_trend_lines,
    plotly_pair_ranking,
    plotly_top_drugs,
    setup_font,
)


# ─────────────────────────────────────────────────────────────────────────────
# 頁面設定（必須是第一個 Streamlit 呼叫）
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="調劑錯誤分析系統",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "調劑錯誤分析系統 — 醫院藥劑部門調劑品質監測平台",
    },
)


# ─────────────────────────────────────────────────────────────────────────────
# 全域 CSS 注入（Medical Navy 主題）
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── 全域背景與文字 ───────────────────────────────────────────────────────── */
.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

/* ── 隱藏 Streamlit 預設頂部 header 留白 ─────────────────────────────────── */
[data-testid="stHeader"] {
    background-color: transparent;
}

/* ── 側邊欄 ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
    box-shadow: 2px 0 12px rgba(0, 0, 0, 0.06);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #1E3A8A;
    font-weight: 700;
}
[data-testid="stSidebar"] .stMarkdown p {
    color: #475569;
    font-size: 0.82rem;
}
[data-testid="stSidebarContent"] {
    padding-top: 1.5rem;
}

/* ── 導覽頁籤 ────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #EFF6FF;
    border-radius: 12px;
    padding: 5px 6px;
    gap: 4px;
    border: 1px solid #DBEAFE;
    box-shadow: inset 0 1px 3px rgba(0,0,0,0.04);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: 500;
    font-size: 0.88rem;
    color: #475569;
    transition: all 0.2s ease;
    border: none !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(30, 58, 138, 0.08) !important;
    color: #1E3A8A !important;
}
.stTabs [aria-selected="true"] {
    background-color: #1E3A8A !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 8px rgba(30, 58, 138, 0.35) !important;
    font-weight: 600 !important;
}
/* 移除頁籤底部藍色指示線 */
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* ── 帶邊框容器（卡片效果） ──────────────────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05) !important;
    padding: 6px 8px !important;
    transition: box-shadow 0.2s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.09) !important;
}

/* ── 指標卡片 ─────────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}
[data-testid="stMetricLabel"] {
    font-size: 0.80rem !important;
    color: #64748B !important;
    font-weight: 500 !important;
}
[data-testid="stMetricValue"] {
    color: #1E3A8A !important;
    font-weight: 700 !important;
    font-size: 1.6rem !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
}

/* ── 主要按鈕（搜尋 / 操作） ─────────────────────────────────────────────── */
.stButton > button {
    background-color: #1E3A8A;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 8px 22px;
    transition: background-color 0.2s ease, box-shadow 0.2s ease, transform 0.1s ease;
}
.stButton > button:hover {
    background-color: #1e40af;
    box-shadow: 0 4px 14px rgba(30, 58, 138, 0.40);
    color: #FFFFFF;
    transform: translateY(-1px);
}
.stButton > button:active {
    transform: translateY(0px);
}

/* ── 下載按鈕 ────────────────────────────────────────────────────────────── */
[data-testid="stDownloadButton"] > button {
    background-color: #FFFFFF;
    color: #1E3A8A;
    border: 2px solid #1E3A8A !important;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.88rem;
    transition: all 0.2s ease;
}
[data-testid="stDownloadButton"] > button:hover {
    background-color: #1E3A8A;
    color: #FFFFFF;
    box-shadow: 0 4px 14px rgba(30, 58, 138, 0.35);
}

/* ── 表單提交按鈕 ─────────────────────────────────────────────────────────── */
[data-testid="stFormSubmitButton"] > button {
    background-color: #1E3A8A;
    color: white;
    border-radius: 8px;
    font-weight: 600;
    width: 100%;
    border: none;
}
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #1e40af;
    color: white;
    box-shadow: 0 4px 14px rgba(30, 58, 138, 0.40);
}

/* ── 資料表格 ────────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    border: 1px solid #E2E8F0;
    overflow: hidden;
}
[data-testid="stDataFrame"] thead th {
    background-color: #EFF6FF !important;
    color: #1E3A8A !important;
    font-weight: 700 !important;
    font-size: 0.83rem !important;
    border-bottom: 2px solid #BFDBFE !important;
    white-space: nowrap;
}
[data-testid="stDataFrame"] tbody tr:hover td {
    background-color: #F0F9FF !important;
}

/* ── Expander ────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    background-color: #FFFFFF !important;
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    color: #1E3A8A;
    font-size: 0.88rem;
}

/* ── 警示橫幅 ─────────────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    font-size: 0.88rem;
}

/* ── 輸入框 / 文字輸入 ────────────────────────────────────────────────────── */
[data-testid="stTextInput"] input {
    border-radius: 8px;
    border: 1.5px solid #CBD5E1;
    font-size: 0.88rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stTextInput"] input:focus {
    border-color: #1E3A8A;
    box-shadow: 0 0 0 3px rgba(30, 58, 138, 0.12);
}

/* ── 選單 (SelectBox) ───────────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    border-radius: 8px;
    border: 1.5px solid #CBD5E1;
    font-size: 0.88rem;
}

/* ── 分隔線 ──────────────────────────────────────────────────────────────── */
[data-testid="stDivider"] hr {
    border-color: #E2E8F0;
    margin: 18px 0;
}

/* ── 副標題 / 標題層級 ────────────────────────────────────────────────────── */
h2 {
    color: #1E293B;
    font-weight: 700;
    font-size: 1.15rem;
    letter-spacing: -0.2px;
}
h3 {
    color: #334155;
    font-weight: 600;
    font-size: 1rem;
}

/* ── Caption 文字 ─────────────────────────────────────────────────────────── */
[data-testid="stCaptionContainer"] {
    color: #64748B;
    font-size: 0.82rem;
}

/* ── 主內容區左右 padding ────────────────────────────────────────────────── */
[data-testid="stMainBlockContainer"] {
    padding-left: 2rem;
    padding-right: 2rem;
    padding-top: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 頁首：Premium 標題橫幅
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_logo_base64(path: str, size: int = 112) -> str | None:
    """讀取 Logo 圖檔，置中裁切為正方形後縮放，回傳 base64 編碼字串。"""
    if not os.path.exists(path):
        return None
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


_logo_b64 = _load_logo_base64(os.path.join(BASE_DIR, "00_input", "logo_2.png"))
_logo_html = (
    f'<img src="data:image/png;base64,{_logo_b64}" style="'
    "width: 56px; height: 56px; border-radius: 50%; object-fit: cover; "
    'border: none; box-shadow: 0 2px 6px rgba(0,0,0,0.25); flex-shrink: 0;"/>'
    if _logo_b64
    else '<div style="font-size: 2.8rem; line-height: 1; filter: drop-shadow(0 2px 4px rgba(0,0,0,0.2));">💊</div>'
)

st.markdown(f"""
<div style="
    background: linear-gradient(135deg, #1E3A8A 0%, #1e40af 55%, #2563eb 100%);
    border-radius: 16px;
    padding: 24px 36px;
    margin-bottom: 20px;
    box-shadow: 0 8px 28px rgba(30, 58, 138, 0.28);
    display: flex;
    align-items: center;
    gap: 18px;
">
    {_logo_html}
    <div>
        <h1 style="
            color: #FFFFFF;
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.5px;
            line-height: 1.2;
        ">調劑錯誤分析系統</h1>
        <p style="
            color: rgba(255,255,255,0.72);
            margin: 5px 0 0 0;
            font-size: 0.88rem;
            letter-spacing: 0.3px;
        ">Dispensing Error Analysis Dashboard</p>
    </div>
</div>
""", unsafe_allow_html=True)

font_prop = setup_font(BASE_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# 側邊欄：檔案上傳 & 設定
# ─────────────────────────────────────────────────────────────────────────────

_AUTO_CHECK_SECONDS = 30


@st.cache_resource
def _get_storage():
    """Streamlit Cloud 的 Secrets 有 [github_storage] → 私人 GitHub repo；否則 → 本機資料夾。"""
    return make_storage(st.secrets, DEFAULT_DATA_DIR)


_store = _get_storage()


def _secret(key, default=None):
    try:
        return st.secrets.get(key, default)
    except Exception:  # noqa: BLE001 — 本機沒有 secrets.toml
        return default


@st.cache_data(ttl=15, show_spinner=False)
def _list_all_files():
    """所有使用者共用 15 秒快取，避免每個分頁都去問 GitHub。"""
    return (_store.list_files(), _store.list_files(MEDICATION_SUBDIR))


def _refresh_file_list():
    _list_all_files.clear()


with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 4px 0 16px 0;">
        <div style="font-size: 2rem; margin-bottom: 4px;">📁</div>
        <h2 style="margin: 0; font-size: 1rem; color: #1E3A8A;">資料管理中心</h2>
        <p style="margin: 4px 0 0 0; color: #94A3B8; font-size: 0.78rem;">上傳新檔後所有人的畫面都會自動更新</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**☁️ 資料儲存位置**" if _store.kind == "github" else "**🔄 自動同步資料夾**")
    st.markdown(
        f"<div style='font-size:0.76rem; color:#475569; background:#F1F5F9; border-radius:6px; "
        f"padding:6px 8px; word-break:break-all;'>{_store.label}</div>",
        unsafe_allow_html=True,
        help=(
            "所有使用者共用同一份資料。"
            + ("檔案保存在管理者設定的私人 GitHub repo。" if _store.kind == "github"
               else "本機模式：路徑由專案資料夾的 settings.json（data_dir）設定。")
        ),
    )
    auto_sync = st.toggle(
        f"每 {_AUTO_CHECK_SECONDS} 秒自動檢查新檔", value=True,
        help="有人上傳、覆蓋或刪除檔案時，畫面會自動重新計算，不需重新整理頁面。",
    )
    if st.button("🔄 立即重新同步", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ── 讀取檔案清單 ─────────────────────────────────────────────────────────────
try:
    _sig = _list_all_files()
except Exception as e:  # noqa: BLE001
    logger.error("讀取檔案清單失敗：%s", e, exc_info=True)
    st.error(f"無法讀取資料儲存位置：{e}")
    st.stop()
_error_sig, _med_sig = _sig
st.session_state["_data_sig"] = _sig


# ── 上傳 / 刪除（需上傳密碼；未設定密碼則不需要）────────────────────────────
_upload_pw = _secret("upload_password")
_unlocked = (not _upload_pw) or st.session_state.get("_upload_unlocked", False)

with st.sidebar:
    st.markdown("---")
    st.markdown("**📤 上傳新檔**")
    if not _unlocked:
        with st.form("unlock_form", clear_on_submit=True):
            _pw = st.text_input("上傳密碼", type="password",
                                help="上傳或刪除檔案需要密碼，查看統計不需要。")
            if st.form_submit_button("解鎖上傳", use_container_width=True):
                if hmac.compare_digest(str(_pw), str(_upload_pw)):
                    st.session_state["_upload_unlocked"] = True
                    st.rerun()
                else:
                    st.error("密碼錯誤")
    else:
        _uk = st.session_state.get("_uploader_key", 0)
        error_files = st.file_uploader(
            "調劑錯誤檔案",
            type=["xlsx", "csv"],
            accept_multiple_files=True,
            help="上傳後永久保存，所有人都看得到。同名檔會以新版覆蓋。",
            key=f"upload_error_{_uk}",
        )
        med_files = st.file_uploader(
            "處方量資料（選填）",
            type=["xlsx", "csv"],
            accept_multiple_files=True,
            help="用於「處方量分析」頁籤",
            key=f"upload_med_{_uk}",
        )
        _todo = [(f, None) for f in (error_files or [])] + \
                [(f, MEDICATION_SUBDIR) for f in (med_files or [])]
        if _todo:
            _saved, _errs = [], []
            with st.spinner("上傳中…"):
                for f, sub in _todo:
                    try:
                        if _store.write(f.name, f.getvalue(), sub):
                            _saved.append(f.name)
                    except Exception as e:  # noqa: BLE001
                        logger.error("上傳 %s 失敗：%s", f.name, e, exc_info=True)
                        _errs.append(f"{f.name}：{e}")
            if _errs:
                st.error("上傳失敗：\n\n" + "\n".join(f"- {x}" for x in _errs))
            else:
                st.session_state["_uploader_key"] = _uk + 1   # 清空上傳框
                st.session_state["_upload_msg"] = (
                    f"已上傳：{', '.join(_saved)}" if _saved else "檔案內容與現有檔案相同，未變更。"
                )
                _refresh_file_list()
                st.rerun()

    if st.session_state.get("_upload_msg"):
        st.success(st.session_state.pop("_upload_msg"))

    with st.expander(f"📄 已存檔案（{len(_error_sig)} 個錯誤檔、{len(_med_sig)} 個處方量檔）"):
        for _name, _ver in [(n, v) for n, v in _error_sig] + \
                           [(f"{MEDICATION_SUBDIR}/{n}", v) for n, v in _med_sig]:
            _c1, _c2 = st.columns([5, 1])
            _c1.markdown(f"<span style='font-size:0.78rem'>• {_name}</span>", unsafe_allow_html=True)
            if _unlocked and _c2.button("🗑", key=f"del_{_name}", help=f"刪除 {_name}"):
                st.session_state["_confirm_delete"] = _name
        _pending = st.session_state.get("_confirm_delete")
        if _unlocked and _pending:
            st.warning(f"確定刪除「{_pending}」？所有人的統計都會少掉這個檔案。")
            _d1, _d2 = st.columns(2)
            if _d1.button("確定刪除", type="primary", use_container_width=True):
                _sub, _, _nm = _pending.rpartition("/")
                try:
                    _store.delete(_nm, _sub or None)
                    st.session_state["_upload_msg"] = f"已刪除：{_pending}"
                except Exception as e:  # noqa: BLE001
                    st.session_state["_upload_msg"] = None
                    st.error(f"刪除失敗：{e}")
                st.session_state.pop("_confirm_delete", None)
                _refresh_file_list()
                st.rerun()
            if _d2.button("取消", use_container_width=True):
                st.session_state.pop("_confirm_delete", None)
                st.rerun()


# ── 背景檢查：檔案變動時自動重新整理整頁 ────────────────────────────────────────
if auto_sync:
    @st.fragment(run_every=_AUTO_CHECK_SECONDS)
    def _watch_files():
        try:
            if _list_all_files() != st.session_state.get("_data_sig"):
                st.rerun(scope="app")
        except Exception as e:  # noqa: BLE001 — 網路暫時失敗就等下一次
            logger.warning("自動檢查失敗：%s", e)

    with st.sidebar:
        _watch_files()


# ─────────────────────────────────────────────────────────────────────────────
# 未上傳資料 — Landing 畫面
# ─────────────────────────────────────────────────────────────────────────────

if not _error_sig:
    st.markdown("""
    <div style="
        background: #FFFFFF;
        border: 1.5px dashed #CBD5E1;
        border-radius: 16px;
        padding: 48px 40px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    ">
        <div style="font-size: 3.5rem; margin-bottom: 16px; opacity: 0.6;">📤</div>
        <h2 style="color: #1E293B; font-size: 1.3rem; margin: 0 0 8px 0;">還沒有任何資料</h2>
        <p style="color: #64748B; font-size: 0.92rem; max-width: 460px; margin: 0 auto 20px auto;">
            請從左側「上傳新檔」上傳調劑錯誤 Excel（每月一檔或合併檔皆可）。
            檔案會永久保存，之後每月只要上傳新的月份，所有人的統計都會自動更新。
        </p>
        <div style="
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 10px;
            max-width: 600px;
            margin: 0 auto;
        ">
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                📈 月趨勢
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                💊 藥品組合
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                📆 年度高風險藥品
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                👤 新人錯誤
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                📅 星期分析
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                ❗ 錯誤原因
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                📊 處方量分析
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                🔍 藥品搜尋
            </span>
            <span style="background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE;
                         border-radius:8px; padding:7px 16px; font-size:0.85rem; font-weight:500;">
                🧑‍⚕️ 人員配錯查詢
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# 資料讀取（快取）
# ─────────────────────────────────────────────────────────────────────────────

def _read_buffers(sig, sub=None):
    """依清單下載檔案 → list[BytesIO]，下載失敗的回傳在 failed。"""
    bufs, failed = [], []
    for name, _ver in sig:
        try:
            buf = io.BytesIO(_store.read(name, sub))
            buf.name = name
            bufs.append(buf)
        except Exception as e:  # noqa: BLE001
            failed.append((name, str(e)))
    return bufs, failed


@st.cache_data(show_spinner="載入並前處理調劑錯誤資料中…")
def _load_errors(error_sig):
    """error_sig 為 (檔名, 版本)；任何檔案變動快取就會失效、自動重讀。"""
    bufs, read_failed = _read_buffers(error_sig)
    if not bufs:
        raise FileNotFoundError("沒有任何可讀取的調劑錯誤檔案")
    df_all, df_ud_all, df_opd_all, failed = load_error_files_safely(bufs)
    return df_all, df_ud_all, df_opd_all, read_failed + failed


@st.cache_data(show_spinner="建立分析時間區間中…")
def _build_windows(df_all, end_period):
    return build_quarterly_windows(df_all, end_period=end_period)


@st.cache_data(show_spinner="載入處方量資料中…")
def _load_medication(med_sig, df_opd_all):
    bufs, _ = _read_buffers(med_sig, MEDICATION_SUBDIR)
    return build_opd_error_rate(df_opd_all, _parse_medication_files(bufs))


# ── Step 1：讀取原始資料 ──────────────────────────────────────────────────────
try:
    df_all, df_ud_all, df_opd_all, _failed_files = _load_errors(_error_sig)
except Exception as e:
    st.error(f"資料載入失敗：{e}")
    st.stop()

_n_files = len(_error_sig)
if _failed_files:
    st.warning("以下檔案無法讀取，已略過（可刪除後重新上傳）：\n\n" +
               "\n".join(f"- {n}：{msg}" for n, msg in _failed_files))
    _n_files -= len(_failed_files)

date_min = df_all["開藥日"].min().date()
date_max = df_all["開藥日"].max().date()

# ── Step 2：依資料自動推算截止年月 ─────────────────────────────────────────────
_auto_end = df_all["開藥日"].max().to_period("M").strftime("%Y-%m")

with st.sidebar:
    st.markdown("---")
    st.markdown("**⚙️ 分析設定**")
    end_period = st.text_input(
        "分析截止年月 (YYYY-MM)",
        value=_auto_end,
        help=f"已依上傳資料自動偵測為 {_auto_end}，如需分析至不同區間可手動修改",
    )
    st.markdown(f"""
    <p style="color: #94A3B8; font-size: 0.76rem; margin: 2px 0 0 0;">
        資料範圍：{date_min} ～ {date_max}
    </p>
    """, unsafe_allow_html=True)

# ── Step 3：切割季度視窗 ──────────────────────────────────────────────────────
dfs_named = _build_windows(df_all, end_period)


# ─────────────────────────────────────────────────────────────────────────────
# 頁首資料摘要橫幅（成功載入後顯示）
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div style="
    background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
    border: 1px solid #86efac;
    border-left: 5px solid #16a34a;
    border-radius: 12px;
    padding: 14px 22px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    gap: 14px;
    box-shadow: 0 2px 8px rgba(22, 163, 74, 0.10);
">
    <span style="font-size: 1.6rem;">✅</span>
    <div>
        <strong style="color: #14532d; font-size: 0.95rem;">資料載入成功</strong>
        <div style="color: #166534; font-size: 0.84rem; margin-top: 3px;">
            已同步 <strong>{_n_files}</strong> 個檔案，共
            <strong>{len(df_all):,}</strong> 筆記錄 &nbsp;｜&nbsp;
            日期範圍：<strong>{date_min}</strong> ～ <strong>{date_max}</strong>
            &nbsp;｜&nbsp; 分析截止：<strong>{end_period}</strong>，
            共切出 <strong>{len(dfs_named)}</strong> 個分析區間
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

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


def _section_title(icon: str, title: str, subtitle: str = ""):
    """帶左邊 Navy 色條的段落標題。"""
    subtitle_html = f'<p style="color:#64748B; font-size:0.82rem; margin:3px 0 0 0;">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div style="
        display: flex;
        align-items: flex-start;
        gap: 10px;
        margin: 4px 0 16px 0;
        padding-left: 2px;
    ">
        <div style="
            width: 4px;
            min-height: 34px;
            background: linear-gradient(180deg, #1E3A8A, #2563eb);
            border-radius: 4px;
            flex-shrink: 0;
            margin-top: 2px;
        "></div>
        <div>
            <h3 style="margin: 0; color: #1E293B; font-size: 1.05rem; font-weight: 700;">
                {icon} {title}
            </h3>
            {subtitle_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── 藥品資料表：帶拖拉調整欄寬 + 正確/錯誤視覺標示 ──────────────────────────

# 通用欄位設定（column_config）— 藥品名稱欄設為 large，讓長名稱不被截斷
_DRUG_COL_CONFIG_TOP = {
    "對的藥品": st.column_config.TextColumn("🟢 正確藥品", width="large"),
    "錯的藥品": st.column_config.TextColumn("🔴 錯誤藥品", width="large"),
    "錯誤次數": st.column_config.NumberColumn("錯誤次數", format="%d 次"),
    "配錯次數": st.column_config.TextColumn("配錯次數", width="small"),
    "錯誤來源": st.column_config.TextColumn("錯誤來源", width="medium"),
}

_DRUG_COL_CONFIG_CROSS = {
    "對的藥品": st.column_config.TextColumn("🟢 正確藥品", width="large"),
    "錯的藥品": st.column_config.TextColumn("🔴 錯誤藥品", width="large"),
    "總錯次數": st.column_config.NumberColumn("總錯次數", format="%d 次"),
    "配錯次數": st.column_config.TextColumn("配錯次數", width="small"),
    "錯誤來源": st.column_config.TextColumn("錯誤來源", width="medium"),
}

_NEW_STAFF_COL_CONFIG = {
    "對的藥品": st.column_config.TextColumn("🟢 正確藥品", width="large"),
    "錯的藥品": st.column_config.TextColumn("🔴 錯誤藥品", width="large"),
    "總錯次數": st.column_config.NumberColumn("總錯次數", format="%d 次"),
}

_SEARCH_DETAIL_COL_CONFIG = {
    "代碼": st.column_config.TextColumn("藥品代碼", width="small"),
    "藥品名稱": st.column_config.TextColumn("藥品名稱", width="large"),
    "次數": st.column_config.NumberColumn("配錯次數", format="%d 次"),
    "百分比": st.column_config.TextColumn("佔比", width="small"),
}


# ─────────────────────────────────────────────────────────────────────────────
# 導覽頁籤
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab_year, tab_alert, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📈 月趨勢",
    "💊 藥品組合",
    "📆 年度高風險藥品",
    "⚠️ 近期警示",
    "👤 新人錯誤",
    "📅 星期分析",
    "❗ 錯誤原因",
    "📊 處方量分析",
    "🔍 藥品搜尋",
    "🧑‍⚕️ 人員配錯查詢",
])


# ── Tab 1：月趨勢 ─────────────────────────────────────────────────────────────
with tab1:
    # 主圖卡片
    with st.container(border=True):
        _section_title(
            "📈", "Dispensing Error 月趨勢",
            "各月份 Dispensing Error 佔所有調劑事件的比例"
        )
        monthly_rate = calc_monthly_error_rate(df_all)
        # ── [CHART PLACEHOLDER] plot_monthly_error_trend ─────────────────────
        _show(plot_monthly_error_trend(monthly_rate, font_prop))

    # 數據明細卡片
    with st.container(border=True):
        with st.expander("📋 數據明細 — 每月錯誤率"):
            st.dataframe(
                monthly_rate.rename("錯誤率").reset_index()
                .assign(錯誤率=lambda d: d["錯誤率"].map("{:.2%}".format)),
                column_config={
                    "開藥日": st.column_config.TextColumn("月份", width="medium"),
                    "錯誤率": st.column_config.TextColumn("Dispensing Error 率", width="medium"),
                },
                use_container_width=True,
                hide_index=True,
            )


# ── Tab 2：藥品組合 ───────────────────────────────────────────────────────────
with tab2:
    try:
        # 各區間最常錯藥品組合
        with st.container(border=True):
            _section_title(
                "💊", "各區間最常錯的藥品組合",
                "每個 3 個月分析區間內，配錯次數最多的藥品組合（可拖拉欄寬、橫向捲動）"
            )

            _TOP_COLS  = ["對的藥品", "錯的藥品", "錯誤次數", "配錯次數", "錯誤來源"]
            top_pairs = get_top_drug_pairs_per_window(dfs_named)

            cols = st.columns(2)
            for i, (name, res) in enumerate(top_pairs.items()):
                with cols[i % 2]:
                    st.markdown(f"<div style='font-size:0.82rem; font-weight:600; color:#1E3A8A; "
                                f"background:#EFF6FF; border-radius:6px; padding:4px 10px; "
                                f"margin-bottom:6px; display:inline-block;'>{name}</div>",
                                unsafe_allow_html=True)
                    if not res.empty and all(c in res.columns for c in _TOP_COLS):
                        st.dataframe(
                            res[_TOP_COLS]
                            .style.background_gradient(subset=["錯誤次數"], cmap="Reds"),
                            column_config=_DRUG_COL_CONFIG_TOP,
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.warning(f"工作表【{name}】格式不符或無資料，已自動跳過。")

        # 跨區間高風險組合
        st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            _section_title(
                "🚨", "跨區間高風險藥品組合",
                "在多個分析區間均出現的持續性高風險藥品組合"
            )
            _CROSS_COLS = ["對的藥品", "錯的藥品", "總錯次數", "配錯次數", "錯誤來源"]
            cross = get_cross_window_drug_pairs(dfs_named)
            if not cross.empty and all(c in cross.columns for c in _CROSS_COLS):
                st.dataframe(
                    cross[_CROSS_COLS]
                    .style.background_gradient(subset=["總錯次數"], cmap="Reds"),
                    column_config=_DRUG_COL_CONFIG_CROSS,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("暫無跨區間高風險藥品組合資料（可能所有區間均缺少必要欄位）。")

    except Exception as e:
        logger.error("Tab 2 (藥品組合) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【藥品組合】格式不符或無資料，已自動跳過處理。")


# ── Tab：年度高風險藥品（錯誤率最高的藥 / 管4 組合） ───────────────────────────
_YEAR_DRUG_COL_CONFIG = {
    "藥品代碼": st.column_config.TextColumn("藥品代碼", width="small"),
    "藥品名稱": st.column_config.TextColumn("藥品名稱", width="medium"),
    "涉及錯誤筆數": st.column_config.NumberColumn("涉及錯誤筆數", format="%d 筆"),
    "錯誤率": st.column_config.ProgressColumn(
        "錯誤率", format="percent", min_value=0, max_value=1,
        help="該藥涉及的錯誤筆數 ÷ 期間全部錯誤筆數"),
    "應給此藥卻配錯": st.column_config.NumberColumn("應給此藥卻配錯", help="此藥是「對的藥品」"),
    "誤給成此藥": st.column_config.NumberColumn("誤給成此藥", help="此藥是「錯的藥品」"),
    "數量劑量錯": st.column_config.NumberColumn("品項正確（數量錯等）", help="沒有拿錯藥，絕大多數是數量錯"),
}
_PAIR_COL_CONFIG = {
    "藥品A": st.column_config.TextColumn("藥品 A", width="medium"),
    "藥品B": st.column_config.TextColumn("藥品 B", width="medium"),
    "錯誤次數": st.column_config.NumberColumn("配錯次數", format="%d 次"),
    "A配成B": st.column_config.NumberColumn("A 配成 B", help="應給 A，給成 B"),
    "B配成A": st.column_config.NumberColumn("B 配成 A", help="應給 B，給成 A"),
    "佔全部錯誤": st.column_config.ProgressColumn(
        "佔全部錯誤", format="percent", min_value=0, max_value=0.1,
        help="該組合次數 ÷ 期間全部錯誤筆數"),
    "佔配錯組合": st.column_config.NumberColumn(
        "佔拿錯藥錯誤", format="percent", help="該組合次數 ÷ 期間內所有「拿錯藥」錯誤（排除品項正確、只是數量錯等）"),
}
_C4_COL_CONFIG = {
    "藥品A": st.column_config.TextColumn("藥品 A", width="medium"),
    "藥品B": st.column_config.TextColumn("藥品 B", width="medium"),
    "錯誤次數": st.column_config.NumberColumn("錯誤次數", format="%d 次"),
    "A配成B": st.column_config.NumberColumn("A 配成 B", help="應給 A，給成 B"),
    "B配成A": st.column_config.NumberColumn("B 配成 A", help="應給 B，給成 A"),
    "佔管4組合錯誤": st.column_config.ProgressColumn(
        "錯誤率（佔管4組合）", format="percent", min_value=0, max_value=1,
        help="該組合次數 ÷ 期間內所有「管4 ⇄ 管4」配錯次數"),
    "佔全部錯誤": st.column_config.NumberColumn(
        "佔全部錯誤", format="percent", help="該組合次數 ÷ 期間全部錯誤筆數"),
}


@st.cache_data
def _year_excel(pair_df, top_df, c4_df, label):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pair_df.to_excel(w, sheet_name="配錯藥品組合", index=False)
        top_df.to_excel(w, sheet_name="錯誤率最高藥品", index=False)
        c4_df.to_excel(w, sheet_name="管4配錯組合", index=False)
    return buf.getvalue()


with tab_year:
    try:
        _last_m = df_all["開藥日"].max().to_period("M")
        _years = sorted(df_all["開藥日"].dt.year.unique().tolist(), reverse=True)
        _opt_roll = f"最近 12 個月（{(_last_m - 11).strftime('%Y-%m')} ～ {_last_m.strftime('%Y-%m')}）"
        _period_opts = [_opt_roll] + [f"{y} 年全年" for y in _years]

        with st.container(border=True):
            _c1, _c2 = st.columns([3, 1])
            with _c1:
                _period_sel = st.selectbox("統計期間", _period_opts, index=0, key="year_period")
            with _c2:
                _top_n = st.number_input("顯示前幾名", min_value=5, max_value=50, value=15, step=5,
                                         key="year_topn")

        if _period_sel == _opt_roll:
            _df_year, _p_start, _p_end = slice_period(df_all, months=12)
        else:
            _df_year, _p_start, _p_end = slice_year(df_all, int(_period_sel[:4]))
        _period_label = f"{_p_start.strftime('%Y-%m')}～{_p_end.strftime('%Y-%m')}"

        _top_drugs, _total_year = get_top_error_drugs(_df_year, top_n=int(_top_n))
        _c4_pairs, _c4_sum = get_controlled4_pair_errors(_df_year)
        _pairs, _pair_sum = get_drug_pair_errors(_df_year)

        # ── 最常配錯的藥品組合（A⇄B） ────────────────────────────────────
        with st.container(border=True):
            _section_title(
                "🔁", f"最常互相配錯的藥品組合（{_period_label}）",
                "「應給 A 卻給成 B」與「應給 B 卻給成 A」合併為同一組（A⇄B）；只計拿錯藥，"
                "品項正確、只是數量錯等的不列入。滑鼠移到橫條上可看方向明細。",
            )
            _REPEAT_MIN = 5
            _repeat = _pairs[_pairs["錯誤次數"] >= _REPEAT_MIN] if not _pairs.empty else _pairs
            _p1, _p2, _p3 = st.columns(3)
            _p1.metric("期間調劑錯誤總筆數", f"{_pair_sum['全部錯誤']:,} 筆",
                       help="期間內所有調劑錯誤紀錄（所有錯誤類型都算）")
            _p2.metric("藥物品項錯誤筆數", f"{_pair_sum['配錯組合錯誤']:,} 筆",
                       help="把 A 藥給成另一種 B 藥的錯誤（含不同劑量的同成分藥）；品項正確、只是數量錯等的不算")
            _p3.metric(f"重複發生的組合（≥{_REPEAT_MIN} 次）", f"{len(_repeat)} 組",
                       help=f"同一組 A⇄B 在期間內配錯 {_REPEAT_MIN} 次以上；點下方展開看清單")
            if len(_repeat):
                with st.expander(f"📋 查看配錯 ≥{_REPEAT_MIN} 次的 {len(_repeat)} 組藥品組合"):
                    st.dataframe(
                        _repeat[["藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A", "佔全部錯誤"]],
                        column_config=_PAIR_COL_CONFIG,
                        use_container_width=True,
                        hide_index=True,
                    )

            if _pairs.empty:
                st.info("此期間沒有拿錯藥的紀錄。")
            else:
                st.plotly_chart(
                    plotly_pair_ranking(_pairs, "佔全部錯誤", "佔全部錯誤筆數", top_n=int(_top_n)),
                    config={"displaylogo": False},
                    key="year_pair_chart",
                )
                st.dataframe(
                    _pairs[["藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A", "佔全部錯誤",
                            "佔配錯組合", "Dispensing Error", "Near Miss", "門診", "住院", "急診"]],
                    column_config=_PAIR_COL_CONFIG,
                    use_container_width=True,
                    hide_index=True,
                    height=min(36 * min(len(_pairs), 15) + 40, 600),
                )

            with st.expander(f"單一藥品排行：涉及錯誤筆數最多的藥品（期間共 {_total_year:,} 筆錯誤）"):
                st.caption("錯誤率 = 該藥涉及的錯誤筆數 ÷ 期間全部錯誤筆數；一筆錯誤同時涉及對、錯兩種藥，"
                           "因此各藥加總會超過 100%。")
                if _top_drugs.empty:
                    st.info("此期間沒有錯誤紀錄。")
                else:
                    st.plotly_chart(plotly_top_drugs(_top_drugs, top_n=int(_top_n)),
                                    config={"displaylogo": False},
                                    key="year_top_drug_chart")
                    st.dataframe(
                        _top_drugs,
                        column_config=_YEAR_DRUG_COL_CONFIG,
                        use_container_width=True,
                        hide_index=True,
                        height=min(36 * len(_top_drugs) + 40, 640),
                    )

        # ── 4 級管制藥品配錯組合 ──────────────────────────────────────────
        with st.container(border=True):
            _section_title(
                "🔒", f"4 級管制藥品配錯組合（{_period_label}）",
                "「對的藥品」與「錯的藥品」名稱都含「管4」才列入；A→B 與 B→A 視為同一組合，排除數量錯。",
            )
            _k1, _k2, _k3, _k4 = st.columns(4)
            _k1.metric("管4 ⇄ 管4 配錯", f"{_c4_sum['管4組合錯誤']} 次")
            _k2.metric("佔全部錯誤比例",
                       f"{_c4_sum['管4組合錯誤'] / _c4_sum['全部錯誤']:.2%}" if _c4_sum["全部錯誤"] else "—")
            _k3.metric("配錯組合數", f"{len(_c4_pairs)} 組")
            _c4_other = (f"＋ 其他 {_c4_sum['管4其他']} 筆" if _c4_sum["管4其他"] else "")
            _k4.metric("涉及管4的錯誤（任一邊）", f"{_c4_sum['涉及管4錯誤']} 筆",
                       help="對的藥或錯的藥，只要有一邊是管4 就算（細項見下方）")
            st.markdown(
                f"<div style='color:#475569;font-size:0.9rem;margin:-6px 0 10px 2px'>"
                f"涉及管4 的 <b>{_c4_sum['涉及管4錯誤']}</b> 筆 ＝ "
                f"管4 ⇄ 管4 互相配錯 <b>{_c4_sum['管4組合錯誤']}</b> 筆 ＋ "
                f"管4 與非管制藥搞混 <b>{_c4_sum['管4與非管4搞混']}</b> 筆 ＋ "
                f"管4 品項正確、但數量/劑型錯 <b>{_c4_sum['管4數量錯']}</b> 筆{_c4_other}</div>",
                unsafe_allow_html=True,
            )

            if _c4_pairs.empty:
                st.info("此期間沒有兩邊都是 4 級管制藥品的配錯紀錄。")
            else:
                st.plotly_chart(
                    plotly_pair_ranking(_c4_pairs, "佔管4組合錯誤", "佔管4⇄管4 配錯",
                                        dark="#b91c1c", light="#fca5a5", top_n=int(_top_n)),
                    config={"displaylogo": False},
                    key="year_c4_chart",
                )
                st.dataframe(
                    _c4_pairs[["藥品A", "藥品B", "錯誤次數", "A配成B", "B配成A",
                               "佔管4組合錯誤", "佔全部錯誤", "Dispensing Error", "Near Miss",
                               "門診", "住院", "急診"]],
                    column_config=_C4_COL_CONFIG,
                    use_container_width=True,
                    hide_index=True,
                )

        st.download_button(
            f"⬇ 下載年度統計（{_period_label}）.xlsx",
            data=_year_excel(_pairs, _top_drugs, _c4_pairs, _period_label),
            file_name=f"年度高風險藥品_{_period_label.replace('～', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    except Exception as e:
        logger.error("Tab 年度高風險藥品 處理失敗：%s", e, exc_info=True)
        st.warning(f"年度統計處理失敗：{e}")


# ── Tab：近期警示（錯誤上升的組合 / 藥品、疑似換廠） ─────────────────────────
def _fmt_ratio(x):
    if pd.isna(x):
        return ""
    return "前期 0 次" if x == float("inf") else f"{x:.1f} 倍"


def _alert_view(df):
    v = df.copy()
    v["倍數"] = v["倍數"].map(_fmt_ratio)
    v["最近發生"] = pd.to_datetime(v["最近發生"]).dt.strftime("%Y-%m-%d")
    return v


_TABLE_CSS = """
    <style>
    .bt-wrap{max-height:720px;overflow:auto;border:1px solid #e2e8f0;border-radius:10px;}
    .bt{width:100%;border-collapse:collapse;font-size:14px;color:#0f172a;}
    .bt th{position:sticky;top:0;background:#f1f5f9;text-align:left;font-weight:600;
           padding:8px 10px;border-bottom:1px solid #e2e8f0;white-space:nowrap;}
    .bt td{padding:8px 10px;border-bottom:1px solid #eef2f7;vertical-align:top;line-height:1.45;}
    .bt tr.warn td{background:#fffbeb;}
    .bt td.num{text-align:right;white-space:nowrap;}
    .bt td.nm{min-width:150px;max-width:230px;}
    .bt td.pt{min-width:380px;}
    .bt .p{display:block;margin:1px 0;}
    .bt .tag, .bt-legend .tag{display:inline-block;font-size:12px;padding:0 6px;border-radius:4px;margin-right:6px;
             font-weight:600;white-space:nowrap;}
    .t1{background:#fee2e2;color:#b91c1c;} .t2{background:#dbeafe;color:#1d4ed8;}
    .t3{background:#e2e8f0;color:#475569;}
    .bt .cnt{color:#64748b;margin-left:4px;white-space:nowrap;}
    .bt-legend{font-size:13px;color:#475569;margin:2px 0 8px 0;}
    .bt-legend .tag{margin-left:2px;}
    .bt td.st{white-space:nowrap;font-weight:600;}
    .bt th.rc{background:#fee2e2;color:#991b1b;}
    </style>"""


def _spark_svg(vals, color="#1e3a8a", w=110, h=26, recent_n=0, recent_color="#dc2626"):
    """迷你長條圖。recent_n > 0 時，最後 recent_n 個月（近期）用 recent_color 並加底色區隔。"""
    vals = list(vals) or [0]
    vmax = max(vals) or 1
    n = len(vals)
    bw = w / n
    bg = ""
    if recent_n:
        x0 = (n - recent_n) * bw
        bg = (f'<rect x="{x0:.1f}" y="0" width="{w - x0:.1f}" height="{h}" fill="#fee2e2" opacity="0.6"/>'
              f'<line x1="{x0:.1f}" y1="0" x2="{x0:.1f}" y2="{h}" stroke="#f87171" stroke-dasharray="2,2"/>')
    bars = "".join(
        f'<rect x="{i * bw + 1:.1f}" y="{h - (v / vmax) * (h - 2):.1f}" width="{bw - 2:.1f}" '
        f'height="{(v / vmax) * (h - 2):.1f}" fill="{recent_color if (recent_n and i >= n - recent_n) else color}" rx="1"/>'
        for i, v in enumerate(vals) if v
    )
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{bg}'
            f'<line x1="0" y1="{h - 0.5}" x2="{w}" y2="{h - 0.5}" stroke="#cbd5e1"/>{bars}</svg>')


def _partner_cell(text):
    """「→ X n次；← Y n次；數量錯等 n次」→ 每個對象一行、加顏色標籤的 HTML。"""
    import html as _h
    parts = []
    for item in [x for x in str(text).split("；") if x and x != "nan"]:
        body, _, cnt = item.rpartition(" ")
        if body.startswith("→ "):
            tag, name = '<span class="tag t1">給成</span>', body[2:]
        elif body.startswith("← "):
            tag, name = '<span class="tag t2">應給</span>', body[2:]
        else:
            tag, name = '<span class="tag t3">數量錯等</span>', ""
        parts.append(f'<span class="p">{tag}{_h.escape(name)}<span class="cnt">{_h.escape(cnt)}</span></span>')
    return "".join(parts) or "—"


_PARTNER_LEGEND = (
    '<div class="bt-legend"><span class="tag t1">給成</span>應給此藥，卻給成右邊的藥　'
    '<span class="tag t2">應給</span>應給右邊的藥，卻給成此藥　'
    '<span class="tag t3">數量錯等</span>品項正確</div>')


def _brand_html_table(df):
    """疑似換廠表格（HTML，可換行）：每個配錯對象一行。"""
    import html as _h
    css = _TABLE_CSS
    legend = _PARTNER_LEGEND
    head = ("<tr><th>變化</th><th>新名稱</th><th>舊名稱</th><th>換名後跟誰配錯</th>"
            "<th>新名稱<br>首次出現</th><th>換名前<br>次數</th><th>換名後<br>次數</th>"
            "<th>換名前<br>月均</th><th>換名後<br>月均</th><th>每月趨勢<br>（最近 12 個月）</th></tr>")
    rows = []
    for _, r in df.iterrows():
        warn = r["變化"] != "—"
        rows.append(
            f'<tr class="{"warn" if warn else ""}">'
            f'<td style="white-space:nowrap">{"⚠️ 換名後<br>錯誤變多" if warn else "—"}</td>'
            f'<td class="nm"><b>{_h.escape(r["新名稱"])}</b></td>'
            f'<td class="nm" style="color:#64748b">{_h.escape(r["舊名稱"])}</td>'
            f'<td class="pt">{_partner_cell(r["換名後跟誰配錯"])}</td>'
            f'<td class="num">{r["新名稱首次出現"]}</td>'
            f'<td class="num">{r["換名前次數"]} 次</td>'
            f'<td class="num"><b>{r["換名後次數"]} 次</b></td>'
            f'<td class="num">{r["換名前月均"]:.2f}</td>'
            f'<td class="num"><b>{r["換名後月均"]:.2f}</b></td>'
            f'<td>{_spark_svg(r["每月趨勢"], "#b45309" if warn else "#1e3a8a")}</td></tr>'
        )
    return (css + legend + '<div class="bt-wrap"><table class="bt">' + head + "".join(rows)
            + "</table></div>")


_STATUS_COLOR = {"🆕 新出現": "#b91c1c", "📈 上升": "#c2410c", "🔁 持續高發": "#1e3a8a"}


def _alert_html_table(df, kind, r_lbl, b_lbl, recent_n, base_n, brand_since=None):
    """
    近期警示表（HTML，可換行）。kind="pair"：藥品組合；kind="drug"：單一藥品＋近期跟誰配錯。
    每月趨勢：灰藍 = 前期，紅色底 = 近期。
    """
    import html as _h
    brand_since = brand_since or {}
    first_cols = ("<th>狀態</th><th>藥品 A</th><th>藥品 B</th>" if kind == "pair"
                  else "<th>狀態</th><th>藥品名稱</th><th>近期跟誰配錯</th>")
    head = (f"<tr>{first_cols}"
            f'<th class="rc">近期次數<br><span style="font-weight:400">{r_lbl}（{recent_n} 個月）</span></th>'
            f'<th>前期次數<br><span style="font-weight:400">{b_lbl}（{base_n} 個月）</span></th>'
            "<th>每月平均<br><span style=\"font-weight:400\">（次/月）</span></th><th>近期 ÷ 前期</th>"
            f"<th>每月趨勢<br><span style=\"font-weight:400\">紅底 = 近期</span></th><th>最近一次</th></tr>")
    rows = []
    for _, r in df.iterrows():
        x = r["倍數"]
        ratio = "前期 0 次" if x == float("inf") else f"{x:.1f} 倍"
        stc = _STATUS_COLOR.get(r["狀態"], "#0f172a")
        if kind == "pair":
            mid = (f'<td class="nm"><b>{_h.escape(r["藥品A"])}</b></td>'
                   f'<td class="nm"><b>{_h.escape(r["藥品B"])}</b></td>')
        else:
            tag = ""
            if r["藥品代碼"] in brand_since:
                tag = (f'<br><span class="tag" style="background:#fef3c7;color:#92400e">'
                       f'🏭 {brand_since[r["藥品代碼"]]} 起換商品名</span>')
            mid = (f'<td class="nm"><b>{_h.escape(r["藥品名稱"])}</b>{tag}</td>'
                   f'<td class="pt">{_partner_cell(r["近期跟誰配錯"])}</td>')
        last = pd.to_datetime(r["最近發生"]).strftime("%Y-%m-%d")
        rows.append(
            f'<tr><td class="st" style="color:{stc}">{r["狀態"]}</td>{mid}'
            f'<td class="num" style="background:#fef2f2"><b>{r["近期次數"]} 次</b></td>'
            f'<td class="num">{r["前期次數"]} 次</td>'
            f'<td class="num" style="white-space:nowrap">'
            f'<span style="color:#991b1b">近期 <b>{r["近期月均"]:.2f}</b></span>'
            f'<span style="color:#94a3b8">｜</span>前期 {r["前期月均"]:.2f}</td>'
            f'<td class="num"><b>{ratio}</b></td>'
            f'<td>{_spark_svg(r["每月趨勢"], "#64748b", recent_n=recent_n)}</td>'
            f'<td class="num">{last}</td></tr>')
    legend = _PARTNER_LEGEND if kind == "drug" else ""
    return (_TABLE_CSS + legend + '<div class="bt-wrap"><table class="bt">' + head + "".join(rows)
            + "</table></div>")


@st.cache_data
def _alert_excel(pair_df, drug_df, brand_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in [("上升的藥品組合", pair_df), ("上升的單一藥品", drug_df), ("疑似換廠", brand_df)]:
            d = d.drop(columns=["每月趨勢", "藥品代碼"], errors="ignore")
            (d if len(d) else pd.DataFrame({"說明": ["無符合條件的資料"]})).to_excel(
                w, sheet_name=name, index=False)
    return buf.getvalue()


with tab_alert:
    try:
        _a_last = df_all["開藥日"].max().to_period("M")
        with st.container(border=True):
            _a1, _a2, _a3 = st.columns(3)
            with _a1:
                _a_recent = st.selectbox("「近期」的長度", [3, 6], index=0, key="alert_recent",
                                         format_func=lambda m: f"最近 {m} 個月")
            with _a2:
                _a_min = st.number_input("近期至少發生幾次才列入", min_value=2, max_value=10,
                                         value=3, step=1, key="alert_min")
            with _a3:
                _a_ratio = st.selectbox("「上升」的門檻", [1.5, 2.0, 3.0], index=1, key="alert_ratio",
                                        format_func=lambda x: f"近期月均 ≥ 前期的 {x:g} 倍")
        _a_base = 12 - _a_recent
        _r_start = _a_last - (_a_recent - 1)
        _b_start = _r_start - _a_base
        _r_lbl = f"{_r_start.strftime('%Y-%m')}～{_a_last.strftime('%Y-%m')}"
        _b_lbl = f"{_b_start.strftime('%Y-%m')}～{(_r_start - 1).strftime('%Y-%m')}"
        _trend_lbl = f"每月趨勢（{_b_start.strftime('%Y-%m')} 起 12 個月）"

        _al_pairs = get_rising_pair_alerts(df_all, _a_recent, _a_base, int(_a_min), float(_a_ratio))
        _al_drugs = get_rising_drug_alerts(df_all, _a_recent, _a_base, int(_a_min), float(_a_ratio))
        _al_brand = detect_brand_changes(df_all, lookback_months=12)

        def _n(d, status):
            return int((d["狀態"] == status).sum()) if len(d) else 0

        _brand_warn = _al_brand[_al_brand["變化"] != "—"] if len(_al_brand) else _al_brand
        with st.container(border=True):
            _section_title("⚠️", "近期警示清單", "「近期」與「前期」怎麼算：")
            _ex = ""
            if len(_al_pairs) and (_al_pairs["狀態"] == "📈 上升").any():
                _e = _al_pairs[_al_pairs["狀態"] == "📈 上升"].iloc[0]
                _ex = (f"<div style='margin-top:6px'>例：<b>{_e['藥品A']} ⇄ {_e['藥品B']}</b>　"
                       f"近期 {_e['近期次數']} 次 ÷ {_a_recent} 個月 = 每月 {_e['近期月均']:.2f} 次；"
                       f"前期 {_e['前期次數']} 次 ÷ {_a_base} 個月 = 每月 {_e['前期月均']:.2f} 次；"
                       f"{_e['近期月均']:.2f} ÷ {_e['前期月均']:.2f} = <b>{_e['倍數']:.1f} 倍</b> → 📈 上升</div>")
            st.markdown(
                f"""<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                padding:12px 16px;font-size:0.92rem;color:#334155;line-height:1.7;margin-bottom:12px">
                以資料最後一個月（{_a_last.strftime('%Y-%m')}）往回算 12 個月，切成兩段：<br>
                <span style="background:#fee2e2;color:#991b1b;padding:1px 8px;border-radius:4px;font-weight:600">
                近期 {_r_lbl}（{_a_recent} 個月）</span>　vs　
                <span style="background:#e2e8f0;color:#334155;padding:1px 8px;border-radius:4px;font-weight:600">
                前期 {_b_lbl}（{_a_base} 個月）</span><br>
                兩段月數不同，所以各自除以月數、用<b>每月平均</b>比較。
                🆕 新出現 = 前期 0 次、近期 ≥ {int(_a_min)} 次；
                📈 上升 = 近期每月平均 ≥ 前期的 {_a_ratio:g} 倍；
                🔁 持續高發 = 近期 ≥ {int(_a_min)} 次但沒有明顯上升。
                {_ex}</div>""",
                unsafe_allow_html=True,
            )
            _m1, _m2, _m3, _m4 = st.columns(4)
            _m1.metric("🆕 新出現的組合", f"{_n(_al_pairs, '🆕 新出現')} 組")
            _m2.metric("📈 上升的組合", f"{_n(_al_pairs, '📈 上升')} 組")
            _m3.metric("📈 上升的單一藥品", f"{_n(_al_drugs, '🆕 新出現') + _n(_al_drugs, '📈 上升')} 項")
            _m4.metric("⚠️ 疑似換廠後錯誤變多", f"{len(_brand_warn)} 項")

        _trend_col = st.column_config.BarChartColumn(_trend_lbl, y_min=0, width="medium",
                                                     help="每根柱子是一個月的錯誤次數，最右邊是最近一個月")
        _alert_cfg = {
            "近期次數": st.column_config.NumberColumn(f"近期次數（{_a_recent} 個月）", format="%d 次"),
            "前期次數": st.column_config.NumberColumn(f"前期次數（{_a_base} 個月）", format="%d 次"),
            "近期月均": st.column_config.NumberColumn("近期月均", format="%.2f"),
            "前期月均": st.column_config.NumberColumn("前期月均", format="%.2f"),
            "倍數": st.column_config.TextColumn("近期 ÷ 前期"),
            "每月趨勢": _trend_col,
            "最近發生": st.column_config.TextColumn("最近一次發生"),
            "藥品A": st.column_config.TextColumn("藥品 A", width="medium"),
            "藥品B": st.column_config.TextColumn("藥品 B", width="medium"),
            "藥品名稱": st.column_config.TextColumn("藥品名稱", width="large"),
        }

        # ── 1. 藥品組合 ────────────────────────────────────────────────────
        with st.container(border=True):
            _section_title("🔁", "錯誤上升的藥品組合（A⇄B）",
                           "只計拿錯藥；A→B 與 B→A 合併。建議優先檢查 🆕 與 📈 的組合：儲位是否相鄰、外觀是否相似。")
            if _al_pairs.empty:
                st.info("目前沒有符合條件的藥品組合。可以把「近期至少發生幾次」調低再看看。")
            else:
                st.markdown(_alert_html_table(_al_pairs, "pair", _r_lbl, _b_lbl, _a_recent, _a_base),
                            unsafe_allow_html=True)

        # ── 2. 單一藥品 ────────────────────────────────────────────────────
        with st.container(border=True):
            _section_title("💊", "錯誤上升的單一藥品，及近期跟誰配錯",
                           "以單一藥品計次（該藥是對的藥或錯的藥都算），並列出近期跟哪些藥配錯。"
                           "🏭 = 最近換過商品名（疑似換廠）。")
            if _al_drugs.empty:
                st.info("目前沒有符合條件的藥品。")
            else:
                _sw = dict(zip(_al_brand["藥品代碼"], _al_brand["新名稱首次出現"])) if len(_al_brand) else {}
                st.markdown(_alert_html_table(_al_drugs, "drug", _r_lbl, _b_lbl, _a_recent, _a_base,
                                              brand_since=_sw), unsafe_allow_html=True)

        # ── 3. 疑似換廠 ────────────────────────────────────────────────────
        with st.container(border=True):
            _section_title(
                "🏭", "疑似換廠 / 換商品名（最近 12 個月）",
                "同一個藥品代碼，括號內的商品名前後不同（例如 Celebrex → Celecolen）。"
                "資料只有錯誤紀錄，「新名稱首次出現」是新名稱第一次出現在錯誤紀錄的月份，"
                "不一定是實際換廠日，請以藥庫換廠紀錄確認。"
                "⚠️ = 換名後每月平均錯誤達換名前的 1.5 倍以上，且換名後至少 2 次。",
            )
            if _al_brand.empty:
                st.info("最近 12 個月沒有偵測到同代碼換商品名的藥品。")
            else:
                st.markdown(_brand_html_table(_al_brand), unsafe_allow_html=True)

                # ── 換名後的錯誤明細：選一個藥看每一筆跟誰配錯 ─────────────────
                st.markdown("**🔎 換名後的錯誤明細**")
                _bopts = {f"{r['變化'].replace('—', '　').strip()} {r['新名稱']}（{r['新名稱首次出現']} 起，{r['換名後次數']} 次）".strip():
                          (r["藥品代碼"], r["新名稱首次出現"]) for _, r in _al_brand.iterrows()}
                _bsel = st.selectbox("選擇藥品", list(_bopts.keys()), key="alert_brand_sel")
                _bcode, _bsince = _bopts[_bsel]
                _bdet = get_drug_errors_after(df_all, _bcode, _bsince)
                if _bdet.empty:
                    st.info("換名後沒有錯誤紀錄。")
                else:
                    _bsum = _bdet[_bdet["方向"] != "數量錯等"].groupby(["方向", "配錯對象"]).size()
                    if len(_bsum):
                        _bsum = _bsum.rename("次數").reset_index().sort_values("次數", ascending=False)
                        st.dataframe(
                            _bsum,
                            column_config={
                                "方向": st.column_config.TextColumn("方向", width="medium"),
                                "配錯對象": st.column_config.TextColumn("跟誰配錯", width="large"),
                                "次數": st.column_config.NumberColumn("次數", format="%d 次"),
                            },
                            use_container_width=True, hide_index=True,
                        )
                    _n_qty = int((_bdet["方向"] == "數量錯等").sum())
                    if _n_qty:
                        st.caption(f"另有 {_n_qty} 筆品項正確、只是數量錯等的錯誤（見下方明細）。")
                    with st.expander(f"每一筆明細（{len(_bdet)} 筆）"):
                        st.dataframe(_bdet, use_container_width=True, hide_index=True,
                                     column_config={"配錯對象": st.column_config.TextColumn("跟誰配錯", width="large")})

        st.download_button(
            f"⬇ 下載近期警示清單（近期 {_r_lbl}）.xlsx",
            data=_alert_excel(_alert_view(_al_pairs) if len(_al_pairs) else _al_pairs,
                              _alert_view(_al_drugs) if len(_al_drugs) else _al_drugs, _al_brand),
            file_name=f"近期警示清單_{_r_lbl.replace('～', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except Exception as e:
        logger.error("Tab 近期警示 處理失敗：%s", e, exc_info=True)
        st.warning(f"近期警示處理失敗：{e}")


# ── Tab 3：新人錯誤 ───────────────────────────────────────────────────────────
with tab3:
    try:
        # 各區間新人錯誤
        with st.container(border=True):
            _section_title(
                "👤", "新人（員編最新）常見錯誤",
                "調劑人員代碼以 F 開頭，取數字最大的前 3 位新人進行分析"
            )

            new_staff = get_new_staff_errors_per_window(dfs_named)

            cols = st.columns(2)
            for i, (name, res) in enumerate(new_staff.items()):
                with cols[i % 2]:
                    st.markdown(f"<div style='font-size:0.82rem; font-weight:600; color:#1E3A8A; "
                                f"background:#EFF6FF; border-radius:6px; padding:4px 10px; "
                                f"margin-bottom:6px; display:inline-block;'>{name}</div>",
                                unsafe_allow_html=True)
                    if not res.empty and "總錯次數" in res.columns:
                        st.dataframe(
                            res.style.background_gradient(subset=["總錯次數"], cmap="Reds"),
                            column_config=_NEW_STAFF_COL_CONFIG,
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.warning(f"工作表【{name}】格式不符或無資料，已自動跳過。")

        # 新人跨區間彙整
        st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            _section_title(
                "📊", "新人跨區間常見錯誤彙整",
                "整合所有分析區間，統計新人重複出現的錯誤藥品組合"
            )
            _SUMMARY_COLS = ["對的藥品", "錯的藥品", "總錯次數"]
            new_staff_summary = get_cross_window_new_staff_summary(new_staff)
            if not new_staff_summary.empty and all(c in new_staff_summary.columns for c in _SUMMARY_COLS):
                st.dataframe(
                    new_staff_summary[_SUMMARY_COLS]
                    .style.background_gradient(subset=["總錯次數"], cmap="Reds"),
                    column_config=_NEW_STAFF_COL_CONFIG,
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

            # 星期錯誤趨勢（折線 + 熱圖）
            with st.container(border=True):
                _section_title(
                    "📅", "各區間星期錯誤趨勢",
                    "折線圖（各區間疊加）與熱圖（區間 × 星期）並排對比"
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.caption("折線圖 — 各區間疊加")
                    # ── [CHART] plot_weekday_trend_lines ──────────────────────
                    _show(plot_weekday_trend_lines(dfs_named, font_prop))
                with c2:
                    st.caption("熱圖 — 區間 × 星期")
                    # ── [CHART] plot_weekday_heatmap ──────────────────────────
                    _show(plot_weekday_heatmap(dfs_named, font_prop))

            if not trend_df.empty:
                st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    _section_title(
                        "📉", "各調劑來源 × 星期的錯誤比例趨勢",
                        "折線圖 — 每個調劑來源一張圖"
                    )
                    # ── [CHART] plot_weekday_source_trend_lines ───────────────
                    _show_grid(plot_weekday_source_trend_lines(trend_df, font_prop), ncols=2)

                st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    _section_title(
                        "🌡", "各調劑來源 × 星期的錯誤比例熱圖",
                        "熱圖 — 星期（列）× 區間（欄）"
                    )
                    # ── [CHART] plot_weekday_source_heatmaps ─────────────────
                    _show_grid(plot_weekday_source_heatmaps(trend_df, font_prop), ncols=2)

    except Exception as e:
        logger.error("Tab 4 (星期分析) 處理失敗：%s", e, exc_info=True)
        st.warning("工作表【星期分析】格式不符或無資料，已自動跳過處理。")


# ── Tab 5：錯誤原因 ───────────────────────────────────────────────────────────
with tab5:
    try:
        if not dfs_named:
            st.info("目前無可分析的時間區間，請確認分析截止年月是否與資料日期相符。")
        else:
            # 圓餅圖
            with st.container(border=True):
                _section_title(
                    "🥧", "各區間錯誤原因比例",
                    "圓餅圖 — 佔比 < 5% 的原因合併為「其他」"
                )
                pie_figs = plot_error_reason_pies(dfs_named, font_prop)
                if pie_figs:
                    # ── [CHART] plot_error_reason_pies ────────────────────────
                    _show_grid(pie_figs, ncols=2)
                else:
                    st.info("暫無錯誤原因圓餅圖資料。")

            # 趨勢折線圖
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title(
                    "📈", "錯誤原因比例趨勢",
                    "各錯誤原因在不同分析區間的占比變化折線圖"
                )
                error_reason_df = calc_error_reason_trend(dfs_named)
                if not error_reason_df.empty:
                    # ── [CHART] plot_error_reason_trend ───────────────────────
                    _show(plot_error_reason_trend(error_reason_df, font_prop))

                    with st.expander("📋 數據明細（各原因占比 %）"):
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
    if not _med_sig:
        st.markdown("""
        <div style="
            background: #FFFFFF;
            border: 1.5px dashed #CBD5E1;
            border-radius: 12px;
            padding: 40px 30px;
            text-align: center;
            margin-top: 8px;
        ">
            <div style="font-size: 2.5rem; margin-bottom: 12px; opacity: 0.5;">📊</div>
            <h3 style="color: #475569; margin: 0 0 8px 0; font-size: 1rem;">尚未上傳處方量資料</h3>
            <p style="color: #94A3B8; font-size: 0.84rem; max-width: 360px; margin: 0 auto;">
                請從左側「上傳新檔 → 處方量資料」上傳處方量 Excel，
                即可啟用此頁面的分析功能。
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            merged = _load_medication(_med_sig, df_opd_all)
        except Exception as e:
            st.error(f"處方量資料載入失敗：{e}")
            merged = None

        if merged is not None:
            # 散點圖
            with st.container(border=True):
                _section_title(
                    "🔵", "門診處方量 × <10 分鐘達成率 × 錯誤率",
                    "散點顏色深淺代表錯誤率，標記為前 5% 高風險日期"
                )
                # ── [CHART] plot_prescription_scatter ─────────────────────────
                _show(plot_prescription_scatter(merged, font_prop))

            # 風險日期表格
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)

            with col_a:
                with st.container(border=True):
                    _section_title("🚨", "高風險異常日期 (Top 5)")
                    st.dataframe(
                        get_high_risk_days(merged),
                        use_container_width=True,
                        hide_index=True,
                    )

            with col_b:
                with st.container(border=True):
                    _section_title(
                        "⚠️", "低處方量高錯誤率日期 (Top 10)",
                        "處方量 ≤ 3,000 的日期"
                    )
                    st.dataframe(
                        get_low_volume_high_error_days(merged),
                        use_container_width=True,
                        hide_index=True,
                    )

            # 匯出
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title("⬇️", "匯出處方量合併資料")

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
    # ── 欄位名稱設定（依實際資料欄位名稱修改以下四個變數）────────────────────
    right_drug_name = "對的藥品"
    right_drug_code = "對的藥品代碼"
    wrong_drug_name = "錯的藥品"
    wrong_drug_code = "錯的藥品代碼"
    # ─────────────────────────────────────────────────────────────────────────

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
    _code_to_display = {**_wrong_dedup.to_dict(), **_right_dedup.to_dict()}
    _all_drug_names = sorted(set(_code_to_display.values()))

    # 搜尋卡片
    with st.container(border=True):
        _section_title(
            "🔍", "動態搜尋藥品配錯橫條圖",
            "選擇藥品後，分別顯示「哪些藥被配成此藥」與「此藥被配成哪些藥」的雙向統計"
        )

        # 包在 st.form 內：選取下拉選單時不會觸發整頁 rerun
        with st.form(key="drug_search_form"):
            _selected_drug = st.selectbox(
                "選擇藥品名稱（可直接輸入文字模糊篩選）",
                options=_all_drug_names,
                index=None,
                placeholder="例如：Aspirin... （輸入文字可逐步篩選）",
                help="點選後直接打字可逐步篩選藥品名稱",
            )
            _search_clicked = st.form_submit_button("🔍 開始搜尋", use_container_width=True)

    if _search_clicked:
        if not _selected_drug:
            st.warning("請先從下拉選單選擇一個藥品名稱。")
        else:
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

                # 搜尋結果橫幅
                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, #EFF6FF, #DBEAFE);
                    border: 1px solid #93C5FD;
                    border-left: 4px solid #1E3A8A;
                    border-radius: 10px;
                    padding: 12px 18px;
                    margin: 12px 0;
                    font-size: 0.88rem;
                    color: #1e3a8a;
                ">
                    🔍 &nbsp; 搜尋藥品：<strong>{_selected_display}</strong>
                </div>
                """, unsafe_allow_html=True)

                # ── 別的藥品 → 選取的藥 ────────────────────────────────────
                _df_to = df_all[df_all[wrong_drug_code].astype(str) == target_code]
                _to_counts = (
                    _df_to.groupby(right_drug_code)
                    .size()
                    .reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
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
                total_to_target = int(_to_counts["次數"].sum())

                # ── 選取的藥 → 別的藥品 ────────────────────────────────────
                _df_from = df_all[df_all[right_drug_code].astype(str) == target_code]
                _from_counts = (
                    _df_from.groupby(wrong_drug_code)
                    .size()
                    .reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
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
                total_from_target = int(_from_counts["次數"].sum())

                # 摘要指標卡片
                with st.container(border=True):
                    _m1, _m2 = st.columns(2)
                    with _m1:
                        st.metric(
                            f"🔴 別的藥 → {_selected_drug}",
                            f"{total_to_target} 次",
                            help="其他藥品被錯誤配發成此藥的總次數",
                        )
                    with _m2:
                        st.metric(
                            f"🟢 {_selected_drug} → 別的藥",
                            f"{total_from_target} 次",
                            help="此藥被錯誤配發成其他藥品的總次數",
                        )

                # ── 橫條圖繪製函式 ────────────────────────────────────────────
                _BAR_H       = 0.50
                _SLOT_H      = 0.80
                _IN_PER_SLOT = 0.72

                def _plot_drug_hbar(counts_df, title, bar_color,
                                    top_n=15, xlim_max=None, fig_n_bars=None):
                    if counts_df.empty:
                        return None
                    _top = counts_df.head(top_n)
                    n = len(_top)
                    _n_slots = fig_n_bars if (fig_n_bars and fig_n_bars >= n) else n
                    _fig_h = max(4.0, _n_slots * _IN_PER_SLOT + 1.5)

                    _fig, _ax = plt.subplots(figsize=(8, _fig_h))
                    _y_pos = [_n_slots - 1 - i for i in range(n)]
                    _bars = _ax.barh(_y_pos, _top["次數"].values, height=_BAR_H, color=bar_color)
                    _ax.bar_label(_bars, padding=3, fontproperties=font_prop)

                    for _y, _name in zip(_y_pos, _top["顯示名稱"].values):
                        _ax.text(
                            0.0, _y + _BAR_H / 2 + 0.04,
                            str(_name),
                            ha="left", va="bottom",
                            fontproperties=font_prop,
                            fontsize=9,
                            clip_on=False,
                        )

                    _ax.set_yticks([])
                    for _spine in ("left", "top", "right"):
                        _ax.spines[_spine].set_visible(False)
                    _ax.set_xlabel("次數", fontproperties=font_prop)
                    _ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    if xlim_max:
                        _ax.set_xlim(0, xlim_max * 1.15)
                    _ax.set_ylim(-0.5, _n_slots - 1 + _BAR_H / 2 + 0.5)
                    _ax.set_title(title, fontproperties=font_prop, fontsize=12, pad=10)
                    for _lbl in _ax.get_xticklabels():
                        _lbl.set_fontproperties(font_prop)
                    _fig.tight_layout()
                    return _fig

                _shared_xlim_max = max(
                    _to_counts["次數"].head(15).max() if not _to_counts.empty else 0,
                    _from_counts["次數"].head(15).max() if not _from_counts.empty else 0,
                )
                _shared_n_bars = max(
                    len(_to_counts.head(15)) if not _to_counts.empty else 0,
                    len(_from_counts.head(15)) if not _from_counts.empty else 0,
                )

                # 橫條圖 + 明細表格（雙欄並排）
                st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
                _c1, _c2 = st.columns(2)

                with _c1:
                    with st.container(border=True):
                        st.markdown("""
                        <div style="background:#FEF2F2; border-radius:6px; padding:6px 12px;
                                    margin-bottom:10px; font-weight:600; color:#991B1B;
                                    font-size:0.82rem;">
                            🔴 哪些藥被錯配成此藥
                        </div>
                        """, unsafe_allow_html=True)
                        if not _to_counts.empty:
                            # ── [CHART] _plot_drug_hbar (被配成此藥的藥品) ───────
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
                                    column_config=_SEARCH_DETAIL_COL_CONFIG,
                                    use_container_width=True,
                                    hide_index=True,
                                )
                        else:
                            st.info(f"無資料：沒有其他藥品被配成 {_selected_display}。")

                with _c2:
                    with st.container(border=True):
                        st.markdown("""
                        <div style="background:#EFF6FF; border-radius:6px; padding:6px 12px;
                                    margin-bottom:10px; font-weight:600; color:#1E3A8A;
                                    font-size:0.82rem;">
                            🟢 此藥被錯配成哪些藥
                        </div>
                        """, unsafe_allow_html=True)
                        if not _from_counts.empty:
                            # ── [CHART] _plot_drug_hbar (此藥被配成的藥品) ───────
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
                                    column_config=_SEARCH_DETAIL_COL_CONFIG,
                                    use_container_width=True,
                                    hide_index=True,
                                )
                        else:
                            st.info(f"無資料：{_selected_display} 未曾被配成其他藥品。")


# ── Tab 8：人員配錯查詢 ───────────────────────────────────────────────────────
with tab8:

    # ── A. 資料預處理（快取，避免每次互動都重算）────────────────────────────
    @st.cache_data(show_spinner=False)
    def _prep_staff_lookup(df_all):
        df = df_all.copy()
        # 安全代碼：轉字串 → 去除 .0 尾巴 → 去除前後空白 → 轉大寫
        df["安全代碼"] = (
            df["調劑人員代碼"].astype(str).str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.upper()
        )
        df["對的藥品"] = df["對的藥品"].fillna("").astype(str).str.strip()
        df["錯的藥品"] = df["錯的藥品"].fillna("").astype(str).str.strip()

        name_dict = (
            df[["安全代碼", "調劑人員"]]
            .dropna(subset=["安全代碼"])
            .drop_duplicates(subset=["安全代碼"], keep="last")
            .set_index("安全代碼")["調劑人員"]
            .to_dict()
        )
        return df, name_dict

    df_staff, staff_name_dict = _prep_staff_lookup(df_all)
    staff_date_min = df_staff["開藥日"].min().date()
    staff_date_max = df_staff["開藥日"].max().date()
    _has_qty_cols = "對的數量" in df_staff.columns and "錯的數量" in df_staff.columns

    def _fmt_qty(v):
        if pd.isna(v):
            return "-"
        try:
            return str(int(v))
        except (ValueError, TypeError):
            return str(v)

    # ── B. 篩選條件區 ────────────────────────────────────────────────────────
    with st.container(border=True):
        _section_title(
            "🧑‍⚕️", "人員配錯查詢",
            "輸入調劑員代碼並選擇日期區間，查詢該人員的「藥品拿錯」與「數量數錯」統計"
        )

        _sc1, _sc2, _sc3, _sc4 = st.columns([1.3, 1, 1, 0.9])
        with _sc1:
            _staff_code_raw = st.text_input(
                "調劑員代碼",
                key="staff_query_code",
                placeholder="例如：F123",
                help="輸入後自動去除空白並轉大寫；僅作姓名防呆提示，不會立即查詢",
            )
            # 即時姓名防呆（僅提示，絕不觸發查詢）
            _safe_code = _staff_code_raw.strip().upper()
            if _safe_code.endswith(".0"):
                _safe_code = _safe_code[:-2]
            if _safe_code:
                if _safe_code in staff_name_dict:
                    st.caption(f"✅ 人員：**{staff_name_dict[_safe_code]}**")
                else:
                    st.caption("⚠️ 查無此人")
        with _sc2:
            _staff_start = st.date_input(
                "開始日期", value=staff_date_min,
                min_value=staff_date_min, max_value=staff_date_max,
                key="staff_query_start",
            )
        with _sc3:
            _staff_end = st.date_input(
                "截止日期", value=staff_date_max,
                min_value=staff_date_min, max_value=staff_date_max,
                key="staff_query_end",
            )
        with _sc4:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            _staff_search_clicked = st.button(
                "🔍 查詢", key="staff_query_btn", use_container_width=True
            )

    # ── C. 核心查詢與分類邏輯（限按鈕觸發）───────────────────────────────────
    if _staff_search_clicked:
        if not _safe_code:
            st.session_state["staff_query_result"] = {"error": "請輸入調劑員代碼。"}
        elif _safe_code not in staff_name_dict:
            st.session_state["staff_query_result"] = {
                "error": f"查無代碼「{_safe_code}」對應的人員，請確認輸入是否正確。"
            }
        elif _staff_start > _staff_end:
            st.session_state["staff_query_result"] = {"error": "開始日期不可晚於截止日期。"}
        else:
            _df_sub = df_staff[
                (df_staff["安全代碼"] == _safe_code)
                & (df_staff["開藥日"].dt.date >= _staff_start)
                & (df_staff["開藥日"].dt.date <= _staff_end)
            ]
            st.session_state["staff_query_result"] = {
                "error": None,
                "code": _safe_code,
                "name": staff_name_dict[_safe_code],
                "start": _staff_start,
                "end": _staff_end,
                "df_drug_err": _df_sub[_df_sub["錯的藥品"] != ""],
                "df_qty_err": _df_sub[_df_sub["錯的藥品"] == ""],
            }

    # ── D. 結果呈現 ──────────────────────────────────────────────────────────
    _staff_result = st.session_state.get("staff_query_result")

    if _staff_result is None:
        st.info("請輸入調劑員代碼並選擇日期區間，按下「🔍 查詢」開始分析。")
    elif _staff_result["error"]:
        st.warning(_staff_result["error"])
    else:
        _df_drug_err = _staff_result["df_drug_err"]
        _df_qty_err  = _staff_result["df_qty_err"]

        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #EFF6FF, #DBEAFE);
            border: 1px solid #93C5FD;
            border-left: 4px solid #1E3A8A;
            border-radius: 10px;
            padding: 12px 18px;
            margin: 4px 0 14px 0;
            font-size: 0.88rem;
            color: #1e3a8a;
        ">
            🧑‍⚕️ &nbsp; 查詢對象：<strong>{_staff_result['name']}</strong>（{_staff_result['code']}）
            &nbsp;｜&nbsp; 區間：<strong>{_staff_result['start']} ～ {_staff_result['end']}</strong>
        </div>
        """, unsafe_allow_html=True)

        _m1, _m2 = st.columns(2)
        with _m1:
            st.metric("🔴 藥品拿錯次數", f"{len(_df_drug_err)} 次")
        with _m2:
            st.metric("🔵 數量數錯次數", f"{len(_df_qty_err)} 次")

        if _df_drug_err.empty and _df_qty_err.empty:
            st.info("此區間內查無該人員的配錯紀錄。")

        # 🔴 藥品錯誤統計
        if not _df_drug_err.empty:
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title("🔴", "藥品錯誤統計", "依「對的藥品／錯的藥品」分組計數，由大到小排序")
                _drug_stat = (
                    _df_drug_err.groupby(["對的藥品", "錯的藥品"])
                    .size().reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
                st.dataframe(_drug_stat, use_container_width=True, hide_index=True)

        # 🔵 數量錯誤統計
        if not _df_qty_err.empty:
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title("🔵", "數量錯誤統計", "依「對的藥品」分組計數，由大到小排序")
                _qty_stat = (
                    _df_qty_err.groupby(["對的藥品"])
                    .size().reset_index(name="次數")
                    .sort_values("次數", ascending=False)
                )
                st.dataframe(_qty_stat, use_container_width=True, hide_index=True)

        # 📝 藥品錯誤歷程
        if not _df_drug_err.empty:
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title("📝", "藥品錯誤歷程", "依日期由新到舊排序")
                _drug_hist = (
                    _df_drug_err[["開藥日", "對的藥品", "錯的藥品"]]
                    .rename(columns={"開藥日": "日期"})
                    .sort_values("日期", ascending=False)
                )
                _drug_hist["日期"] = _drug_hist["日期"].dt.date
                st.dataframe(_drug_hist, use_container_width=True, hide_index=True)

        # 📝 數量錯誤歷程
        if not _df_qty_err.empty:
            st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                _section_title("📝", "數量錯誤歷程", "依日期由新到舊排序")
                if _has_qty_cols:
                    _qty_hist = _df_qty_err[["開藥日", "對的藥品", "對的數量", "錯的數量"]].copy()
                    _qty_hist["內容"] = _qty_hist.apply(
                        lambda r: f"{_fmt_qty(r['對的數量'])} → {_fmt_qty(r['錯的數量'])}", axis=1
                    )
                    _qty_hist = _qty_hist[["開藥日", "對的藥品", "內容"]]
                else:
                    _qty_hist = _df_qty_err[["開藥日", "對的藥品"]].copy()
                _qty_hist = _qty_hist.rename(columns={"開藥日": "日期"}).sort_values("日期", ascending=False)
                _qty_hist["日期"] = _qty_hist["日期"].dt.date
                st.dataframe(_qty_hist, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 頁尾：匯出調劑錯誤資料
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    col_dl, col_info = st.columns([1, 3])

    with col_dl:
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

    with col_info:
        st.markdown(f"""
        <div style="color: #64748B; font-size: 0.80rem; padding-top: 8px;">
            匯出全部 <strong style="color:#1E3A8A;">{len(df_all):,}</strong> 筆調劑錯誤記錄
            （{date_min} ～ {date_max}）為 Excel 格式，供進一步分析使用。
        </div>
        """, unsafe_allow_html=True)
