@echo off
chcp 65001 > nul
title UP-Fall & Le2i UAGF Web Agent Server
echo ======================================================================
echo   UP-Fall / Le2i UAGF 智慧跌倒監控 AI Agent - 本機後端伺服器
echo ======================================================================
echo.
echo   【重要使用說明】
echo   本機執行時，請直接在瀏覽器開啟本機網址（不要在 GitHub Pages 點連接）：
echo   👉 http://127.0.0.1:8000
echo.
echo   （說明：GitHub Pages 為 HTTPS，瀏覽器安全規則會封鎖未加密的 http://127.0.0.1。
echo     因此請務必直接開啟本機網址，才能正常使用 AI 姿態推論與 Webcam 監控）
echo.
echo ======================================================================
echo 正在啟動伺服器並自動為您開啟網頁...
echo.
start http://127.0.0.1:8000
python -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
