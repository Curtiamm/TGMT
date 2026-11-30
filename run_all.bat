@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================================
echo   CHẠY NHẬN DIỆN TOÀN BỘ ẢNH TRONG THƯ MỤC INPUT/ (5 BƯỚC ĐỘC LẬP)
echo ===================================================================
echo.
.\.venv\Scripts\python.exe scripts\run_all.py
echo.
pause
