@echo off
chcp 65001 > nul
title UP-Fall & Le2i UAGF Web Agent Server
echo ======================================================================
echo   UP-Fall / Le2i UAGF 智慧跌倒監控 AI Agent - 本機後端伺服器
echo ======================================================================
echo.
echo   [1] 本地直接開啟網頁（推薦）：
echo       http://127.0.0.1:8000
echo.
echo   [2] 若使用 GitHub Pages 遠端網頁連接本機後端：
echo       網址請填入: http://127.0.0.1:8000
echo.
echo ======================================================================
echo 正在啟動伺服器...
echo.
python -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
pause
