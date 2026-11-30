@echo off
chcp 65001 >nul
cd /d "%~dp0"
title HỆ THỐNG THỊ GIÁC MÁY TÍNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM

:MENU
cls
echo ===================================================================
echo     HỆ THỐNG THỊ GIÁC MÁY TÍNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG
echo     (Cơ chế 5 bước tường minh - Lưu kết quả từng bước độc lập)
echo ===================================================================
echo.
echo   [1] Chạy TOÀN BỘ ảnh trong thư mục input/
echo   [2] Chạy RIÊNG 1 ảnh cụ thể (chọn từ danh sách hoặc kéo thả)
echo   [3] Mở giao diện Windows App (GUI)
echo   [4] Mở thư mục kết quả (output/)
echo   [5] Thoát
echo.
echo ===================================================================
set /p opt="Vui lòng chọn chức năng (1-5, mặc định là 3): "

if "%opt%"=="" set opt=3
if "%opt%"=="1" goto RUN_ALL
if "%opt%"=="2" goto RUN_SINGLE
if "%opt%"=="3" goto RUN_APP
if "%opt%"=="4" goto OPEN_DIR
if "%opt%"=="5" goto EXIT

echo Lựa chọn không hợp lệ. Vui lòng thử lại.
timeout /t 2 >nul
goto MENU

:RUN_ALL
echo.
echo Đang chạy toàn bộ ảnh...
.\.venv\Scripts\python.exe scripts\run_all.py
echo.
pause
goto MENU

:RUN_SINGLE
echo.
.\.venv\Scripts\python.exe scripts\run_single.py
echo.
pause
goto MENU

:RUN_APP
echo.
echo Đang mở giao diện Windows App...
start "" ".\.venv\Scripts\pythonw.exe" "scripts\app_gui.py"
goto MENU

:OPEN_DIR
echo.
echo Đang mở thư mục kết quả...
explorer output
goto MENU

:EXIT
exit /b 0
