@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 啟動調劑錯誤分析系統...
echo 本機開啟：http://localhost:8501
echo 同事開啟：http://本電腦IP:8501   (用 ipconfig 查 IPv4 位址)
py -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0
if errorlevel 1 python -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0
pause
