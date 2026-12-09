@echo off
chcp 65001 >nul
title 生成交付包  QuantDesk Delivery
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "MLFLOW_ALLOW_FILE_STORE=true"

echo ============================================
echo   生成 QuantDesk 交付包
echo ============================================
echo.

call "%~dp0packaging\python_env.bat"
if errorlevel 1 goto :NO_PY

echo 使用 Python: %PY%
echo.

echo [1/3] 预演打包清单（不写文件）...
"%PY%" -m a_share.package_delivery --list
if errorlevel 1 goto :PACK_FAIL
echo.

set /p CONFIRM=是否继续打包？[Y/N]:
if /i not "%CONFIRM%"=="Y" (
  echo [取消] 未生成交付包。
  pause
  exit /b 0
)
echo.

echo [2/3] 暂存到 delivery\QuantDesk ...
echo [3/3] 压缩并登记 SHA-256 ...
"%PY%" -m a_share.package_delivery
if errorlevel 1 goto :PACK_FAIL

echo.
echo ============================================
echo   完成。产物位于 delivery\ 目录：
echo ============================================
dir /b /o-d "delivery\QuantDesk-v*.zip" 2>nul
echo.
echo 交付清单（含 SHA-256）：delivery\交付清单.json
echo 交付包使用说明：packaging\使用说明.md
echo.
pause
exit /b 0

:NO_PY
echo [错误] 未找到 Python 3.13。交付包内 qlib 原生扩展为 cp313，需要 Python 3.13。
pause
exit /b 1

:PACK_FAIL
echo [错误] 打包失败，请检查上方输出。
pause
exit /b 1
