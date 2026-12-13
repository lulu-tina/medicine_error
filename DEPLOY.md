# 部署到雲端（Streamlit Community Cloud）

上線後，小組成員打開網址就能看統計。每月有人用「上傳密碼」上傳新的 Excel，所有人的畫面會在 30 秒內自動更新。

## 架構

| 放什麼 | 放在哪裡 | 公開？ |
|---|---|---|
| 程式碼 | GitHub `HAO-HSIANG1/medicine_error`（現有的 repo） | 可公開，裡面沒有資料 |
| 每月 Excel | GitHub **私人** repo，例如 `HAO-HSIANG1/medicine_error_data` | **一定要設成 Private** |
| 網站 | Streamlit Community Cloud | 知道網址的人都能看；上傳和刪除要密碼 |

Streamlit Cloud 主機的硬碟重新啟動就會清空，所以 Excel 不能存在網站本身，要存在私人 repo。

## 步驟（一次性，約 15 分鐘）

### 1. 把程式碼推上 GitHub
把 `feature/auto-sync-annual-stats` 分支合併到 `main` 後 push。

### 2. 建立存放資料的私人 repo
1. GitHub 右上角 **+ → New repository**
2. 名稱：`medicine_error_data`
3. 選 **Private**
4. 勾 **Add a README file**（讓它有 main 分支）
5. Create repository

### 3. 建立只能存取這個 repo 的金鑰（token）
1. GitHub 頭像 → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**
2. Token name：`medicine_error_app`
3. Expiration：選最長的期限（到期前要重新產生並更新步驟 4 的 Secrets）
4. Repository access：**Only select repositories** → 只選 `medicine_error_data`
5. Permissions → Repository permissions → **Contents：Read and write**
6. Generate token，複製 `github_pat_...` 開頭的字串（只會顯示一次）

### 4. 在 Streamlit Cloud 建立網站
1. 到 <https://share.streamlit.io>，用 GitHub 帳號登入
2. **Create app → Deploy a public app from GitHub**
3. Repository：`HAO-HSIANG1/medicine_error`，Branch：`main`，Main file path：`app.py`
4. App URL 可自訂，例如 `femh-dispensing-error`
5. 打開 **Advanced settings → Secrets**，貼上以下內容（換成你自己的值）：

```toml
upload_password = "自己設定一組上傳密碼"

[github_storage]
repo   = "HAO-HSIANG1/medicine_error_data"
token  = "github_pat_xxxxxxxxxxxxxxxx"
branch = "main"
path   = "data"
```

6. Deploy

### 5. 上傳資料
打開網站 → 左側輸入上傳密碼 → 上傳歷月 Excel（可一次選多個檔）。處方量檔用下面的「處方量資料」上傳。

### 6. 分享
把網址給小組成員。要上傳檔案的人另外告訴他上傳密碼。

## 日常使用
- **每月新資料**：網站左側輸入密碼 → 上傳新月份 Excel，其他人的畫面 30 秒內自動更新。
- **檔案傳錯**：「已存檔案」裡按 🗑 刪除，或用同檔名重新上傳覆蓋。
- **修改密碼或更換 token**：Streamlit Cloud → App 的 ⋮ → Settings → Secrets。
- 網站一段時間沒人使用會休眠，打開時按畫面上的按鈕喚醒，等待約一分鐘即可。

## 在自己電腦測試（不連雲端）
沒有 `.streamlit/secrets.toml` 時，程式會讀本機資料夾，路徑設定在 `settings.json`：

```
py -m streamlit run app.py
```

若想在本機測試雲端模式，把上面的 Secrets 內容存成 `.streamlit/secrets.toml`（已在 .gitignore，不會被上傳到 GitHub）。
