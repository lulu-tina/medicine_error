# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a pharmacy dispensing error (調劑錯誤) analysis project for a hospital. It processes monthly error records from 2025/01–2026/02, performs trend analysis, and generates charts for reporting.

The code is organized into four modules (`data_processing.py`, `analysis.py`, `visualization.py`, `main.py`). `調劑錯誤明細_0326.py` is the original Colab-exported monolithic script kept for reference.

## Running the Analysis

```bash
cd D:/Claude_coding/medicine_error
python main.py
```

Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`

## Module Structure

| File | Responsibility |
|---|---|
| `main.py` | Entry point — calls all stages in order |
| `data_processing.py` | Loading, preprocessing, and merging data |
| `analysis.py` | Pure statistical analysis functions (no side-effects) |
| `visualization.py` | All matplotlib/seaborn plotting functions |

`調劑錯誤明細_0326.py` is the original Colab-exported script kept for reference.

## Directory Structure

- `00_input/*.xlsx` — monthly dispensing error Excel files (one per month or range, e.g. `202501_202506.xlsx`)
- `00_input/MedicationSummary/*.xlsx` — OPD prescription volume + `<10min` achievement rate sheets (named `2025_10minRateOfMedication.xlsx`, etc.)
- `fonts/NotoSansCJK-Regular.otf` — bundled CJK font for matplotlib Chinese text rendering
- `content/` — output directory for saved charts (`trend.png`, `bar.png`)
- `merged.xlsx`, `test.xlsx`, `try.xlsx` — intermediate/debug exports

## Storage & cloud deployment

- `storage.py`: `LocalStorage` (folder) or `GitHubStorage` (private repo via Contents API), chosen by `make_storage(st.secrets, ...)`: a `[github_storage]` secrets section → GitHub, else local. See `DEPLOY.md`.
- `upload_password` secret gates upload/delete in the sidebar; viewing is open.
- File list is cached 15 s across sessions (`_list_all_files`); data loading is cached on the (name, version) list.

## Auto-sync (Streamlit app)

- The app reads every `.xlsx` / `.csv` in the sync folder, shared by all users: env `MED_ERROR_DATA_DIR` > `settings.json` "data_dir" (git-ignored; copy `settings.example.json`) > `00_input/`. `start_server.bat` serves it on the LAN (port 8501). Prescription-volume files go in its `MedicationSummary/` subfolder.
- Loading is cached on the folder signature (path, mtime, size); a `st.fragment(run_every=30)` watcher reruns the app when files are added, changed or removed. Excel lock files (`~$*.xlsx`) are ignored.
- Files uploaded in the sidebar are saved into the sync folder (same name + different content = overwrite).
- Records duplicated across files (e.g. a merged half-year file plus a single-month file) are de-duplicated in `_dedupe_across_files`.

## Annual statistics (tab 「📆 年度高風險藥品」)

- `analysis.get_top_error_drugs` — 錯誤率 = errors involving the drug ÷ all errors in the period (no per-drug dispensing volume exists in the data).
- `analysis.get_drug_pair_errors` — ranking of drug pairs (對的藥品 ⇄ 錯的藥品, direction-agnostic, wrong-drug errors only); main chart of the tab.
- Charts in this tab use Plotly (`visualization.plotly_pair_ranking`, `plotly_top_drugs`): full width, names above bars.
- `analysis.get_controlled4_pair_errors` — pairs where both 對的藥品 and 錯的藥品 names contain 「管4」(also 管４/管四), different drugs, direction-agnostic.
- Period: last 12 months (default) or a calendar year.

## Recent alerts (tab 「⚠️ 近期警示」)

- `analysis.get_rising_pair_alerts` / `get_rising_drug_alerts` — last N months (3 or 6) vs the rest of a 12-month window, by monthly average: 🆕 新出現 (0 before), 📈 上升 (≥ ratio × before), 🔁 持續高發.
- `analysis.detect_brand_changes` — same drug code whose brand name in parentheses changed (proxy for 換廠); date = first appearance in error records, not the real switch date.
- `analysis.wrong_drug_mask` — "wrong drug" test used by all pair functions; falls back to drug name (normalized by `_drug_key`) when 錯的藥品代碼 is blank.

## Key Data Concepts

**Input columns** (from error Excel files):
- `開藥日` — prescription date in ROC calendar format (7-digit string, e.g. `1140101` = 2025-01-01)
- `領藥號` — dispensing number; first digit determines source type (`6`=藥車, `4/7/8`=住院線上)
- `扣庫別` — stock category: `門診` (OPD), `住院` (inpatient), `急診` (ER)
- `錯誤狀態` — `Dispensing Error` vs. `Near Miss`
- `藥品組合` — derived tuple of sorted `(對的藥品代碼, 錯的藥品代碼)`; used to find recurring drug pair errors

**Derived datasets:**
- `df_all` — all departments combined
- `df_ud_all` — inpatient + ER only
- `df_opd_all` — OPD only
- `dfs_named` — dict of rolling 3-month windows keyed by `"YYYY-MM_YYYY-MM"`, from 2026-02 backwards

**調劑來源 logic** (derived from 扣庫別 + 領藥號 first digit):
- `藥車`: 住院 + 領藥號 starts with `6`
- `住院線上`: 住院 + 領藥號 starts with `4`, `7`, or `8`
- `住院其他`: 住院 + other first digits
- `急診` / `門診`: from 扣庫別 directly

## Font Handling

The script uses `fonts/NotoSansCJK-Regular.otf` for matplotlib Chinese labels. It falls back to `Microsoft JhengHei` (Windows system font) if the file is missing. `BASE_DIR` is set from `__file__` (when run as a script) or `os.getcwd()` (when run interactively).

## Analysis Pipeline

1. **Data preprocessing** (`data_processing.preprocess_excel`) — ROC date parsing, 調劑來源 derivation, 藥品組合 tuple creation
2. **Monthly merge** (`load_all_error_data`) — concatenate all input files into `df_all`, `df_ud_all`, `df_opd_all`
3. **3-month rolling windows** (`build_quarterly_windows`) — `dfs_named` dict built by walking backwards from 2026-02
4. **Monthly Dispensing Error rate trend** — line chart saved to `content/trend.png`
5. **Top drug pair errors per window** — table by 藥品組合
6. **Cross-window high-risk drug pairs** — aggregated by 出現區間數 + 總錯次數
7. **New staff (F-prefixed codes) error analysis** — identifies top-3 newest staff per window by numeric suffix of 調劑人員代碼
8. **Weekday error patterns** — heatmap and faceted line plots by 調劑來源
9. **Error reasons (錯誤原因)** — pie charts per window + line trend
10. **OPD prescription volume vs. error rate** — merges `MedicationSummary_df` with `df_opd_all`; scatter plot with regression and outlier annotation
