@echo off
chcp 65001 >nul
title qlib A股量化工作台  Quant Desk
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "MLFLOW_ALLOW_FILE_STORE=true"

echo ============================================
echo   qlib A股量化工作台  Quant Desk
echo ============================================
echo.

rem If a previous instance is already serving, do not bind the port twice.
netstat -ano -p TCP | findstr ":8765" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [提示] 工作台已在 8765 端口运行，正在打开浏览器...
  start "" "http://127.0.0.1:8765"
  exit /b 0
)

call "%~dp0python_env.bat"
if errorlevel 1 goto :NO_PY

echo 使用 Python: %PY%
"%PY%" -c "import flask, ruamel.yaml, pandas, numpy, requests, qlib" >nul 2>&1
if errorlevel 1 (
  echo [提示] 缺少运行依赖，正在自动安装...
  "%PY%" -m pip install -r "%~dp0requirements-workbench.txt"
  if errorlevel 1 goto :DEPS_FAIL
)

echo 正在启动服务，请稍候...
echo 启动后浏览器会自动打开 http://127.0.0.1:8765
echo 关闭此窗口即停止服务。
echo.
"%PY%" -m workbench.app --port 8765
pause
exit /b 0

:NO_PY
echo [错误] 未找到 Python 3.13。
echo 交付包内 qlib 原生扩展为 cp313，需 Python 3.13（WorkBuddy 内置 Python 优先）。
echo 安装 Python 3.13 后加入 PATH，或确认 WorkBuddy 内置 Python 路径未被改动。
pause
exit /b 1

:DEPS_FAIL
echo [错误] 依赖自动安装失败，请手动执行：
echo   "%PY%" -m pip install -r "%~dp0requirements-workbench.txt"
pause
exit /b 1
