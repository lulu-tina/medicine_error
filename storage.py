# -*- coding: utf-8 -*-
"""
調劑錯誤分析 — 資料檔儲存位置

兩種儲存方式，介面相同：
  • LocalStorage  — 本機資料夾（在自己電腦用 VS Code 測試時）
  • GitHubStorage — 私人 GitHub repo（部署到 Streamlit Community Cloud 時，
                    雲端主機的硬碟會被清空，所以 Excel 要存在這裡）

每個檔案以 (檔名, 版本) 表示；版本在本機是修改時間+大小，在 GitHub 是 sha。
檔案有新增、覆蓋或刪除時版本清單就會改變，App 用它判斷要不要重新計算。
"""
import base64
import os
from urllib.parse import quote

DATA_EXTS = (".xlsx", ".csv")
MEDICATION_SUBDIR = "MedicationSummary"


def is_data_file(name):
    # 排除 Excel 開啟中產生的鎖定檔（~$xxx.xlsx）與隱藏檔
    return (
        name.lower().endswith(DATA_EXTS)
        and not name.startswith("~$")
        and not name.startswith(".")
    )


class StorageError(Exception):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# 本機資料夾
# ─────────────────────────────────────────────────────────────────────────────

class LocalStorage:
    kind = "local"

    def __init__(self, folder):
        self.folder = folder

    @property
    def label(self):
        return self.folder

    def _dir(self, sub):
        return os.path.join(self.folder, sub) if sub else self.folder

    def list_files(self, sub=None):
        d = self._dir(sub)
        if not os.path.isdir(d):
            return tuple()
        out = []
        for name in sorted(os.listdir(d)):
            path = os.path.join(d, name)
            if os.path.isfile(path) and is_data_file(name):
                st_ = os.stat(path)
                out.append((name, f"{st_.st_mtime_ns}-{st_.st_size}"))
        return tuple(out)

    def read(self, name, sub=None):
        with open(os.path.join(self._dir(sub), name), "rb") as fh:
            return fh.read()

    def write(self, name, data, sub=None):
        d = self._dir(sub)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, os.path.basename(name))
        if os.path.exists(path):
            with open(path, "rb") as fh:
                if fh.read() == data:
                    return False
        tmp = path + ".part"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
        return True

    def delete(self, name, sub=None):
        os.remove(os.path.join(self._dir(sub), os.path.basename(name)))


# ─────────────────────────────────────────────────────────────────────────────
# 私人 GitHub repo
# ─────────────────────────────────────────────────────────────────────────────

def _git_blob_sha(data):
    import hashlib
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class GitHubStorage:
    """
    以 GitHub Contents API 讀寫一個私人 repo 的資料夾。
    repo: "帳號/repo名稱"；token: 只授權該 repo 的 fine-grained token（Contents: Read and write）。
    """
    kind = "github"
    API = "https://api.github.com"

    def __init__(self, repo, token, branch="main", base_path="data", session=None, api=None):
        import requests
        if api:
            self.API = api.rstrip("/")
        self.repo = repo.strip().strip("/")
        self.branch = branch
        self.base_path = base_path.strip("/")
        self.s = session or requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Accept": "application/vnd.github+json",
        })

    @property
    def label(self):
        return f"GitHub 私人資料庫：{self.repo}/{self.base_path}"

    def _path(self, name=None, sub=None):
        parts = [p for p in (self.base_path, sub, name) if p]
        return "/".join(parts)

    def _url(self, path):
        return f"{self.API}/repos/{self.repo}/contents/{quote(path)}"

    def _check(self, r, what):
        if r.status_code >= 400:
            try:
                msg = r.json().get("message", r.text)
            except ValueError:
                msg = r.text
            raise StorageError(f"GitHub {what} 失敗（{r.status_code}）：{msg}")
        return r

    def list_files(self, sub=None):
        r = self.s.get(self._url(self._path(sub=sub)), params={"ref": self.branch}, timeout=20)
        if r.status_code == 404:       # 資料夾還不存在 = 沒有檔案
            return tuple()
        items = self._check(r, "讀取檔案清單").json()
        if not isinstance(items, list):
            return tuple()
        return tuple(sorted(
            (it["name"], it["sha"]) for it in items
            if it.get("type") == "file" and is_data_file(it["name"])
        ))

    def read(self, name, sub=None):
        r = self.s.get(
            self._url(self._path(name, sub)),
            params={"ref": self.branch},
            headers={"Accept": "application/vnd.github.raw+json"},
            timeout=60,
        )
        return self._check(r, f"下載 {name}").content

    def _current_sha(self, name, sub):
        r = self.s.get(self._url(self._path(name, sub)), params={"ref": self.branch}, timeout=20)
        if r.status_code == 404:
            return None
        return self._check(r, f"查詢 {name}").json().get("sha")

    def write(self, name, data, sub=None):
        name = os.path.basename(name)
        sha = self._current_sha(name, sub)
        if sha == _git_blob_sha(data):
            return False                      # 內容相同，不重複上傳
        body = {
            "message": f"upload {self._path(name, sub)}",
            "content": base64.b64encode(data).decode("ascii"),
            "branch": self.branch,
        }
        if sha:
            body["sha"] = sha                 # 同名檔 → 覆蓋為新版
        self._check(self.s.put(self._url(self._path(name, sub)), json=body, timeout=120), f"上傳 {name}")
        return True

    def delete(self, name, sub=None):
        sha = self._current_sha(name, sub)
        if not sha:
            return
        body = {"message": f"delete {self._path(name, sub)}", "sha": sha, "branch": self.branch}
        self._check(self.s.delete(self._url(self._path(name, sub)), json=body, timeout=60), f"刪除 {name}")


# ─────────────────────────────────────────────────────────────────────────────
# 依設定選擇儲存方式
# ─────────────────────────────────────────────────────────────────────────────

def make_storage(secrets, local_folder):
    """
    secrets 有 [github_storage] 區段（Streamlit Cloud 的 Secrets）→ GitHubStorage，
    否則 → LocalStorage(local_folder)。
    """
    cfg = None
    try:
        if secrets is not None and "github_storage" in secrets:
            cfg = dict(secrets["github_storage"])
    except Exception:  # noqa: BLE001  — 本機沒有 secrets.toml 時 st.secrets 會拋錯
        cfg = None
    if cfg and cfg.get("repo") and cfg.get("token"):
        return GitHubStorage(
            repo=cfg["repo"],
            token=cfg["token"],
            branch=cfg.get("branch", "main"),
            base_path=cfg.get("path", "data"),
            api=cfg.get("api_url"),          # 測試用，正式環境不用填
        )
    return LocalStorage(local_folder)
