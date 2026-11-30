@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================================
echo   CHẠY NHẬN DIỆN RIÊNG TỪNG ẢNH (QUY TRÌNH 5 BƯỚC ĐỘC LẬP)
echo ===================================================================
echo.

if "%~1"=="" (
    .\.venv\Scripts\python.exe scripts\run_single.py
) else (
    .\.venv\Scripts\python.exe scripts\run_single.py --image "%~1"
)

echo.
pause
