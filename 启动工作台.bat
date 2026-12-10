@echo off
chcp 65001 >nul
title qlib A股量化工作台  Quant Desk（源码模式）
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "MLFLOW_ALLOW_FILE_STORE=true"

echo ============================================
echo   qlib A股量化工作台  Quant Desk
echo   （从源码仓库启动）
echo ============================================
echo.

rem 如果已有实例在跑，直接打开浏览器，避免端口冲突
netstat -ano -p TCP | findstr ":8765" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [提示] 工作台已在 8765 端口运行，正在打开浏览器...
  start "" "http://127.0.0.1:8765"
  exit /b 0
)

rem 选一个可用的 Python 3.13（qlib 原生扩展是 cp313）
call "%~dp0packaging\python_env.bat"
if errorlevel 1 goto :NO_PY

echo 使用 Python: %PY%
"%PY%" -c "import flask, ruamel.yaml, pandas, numpy, qlib, dill, redis_lock, pymongo, cvxpy, pyarrow, akshare" >nul 2>&1
if errorlevel 1 goto :INSTALL_DEPS

:READY
echo 正在启动服务，请稍候...
echo 启动后浏览器会自动打开 http://127.0.0.1:8765
echo 关闭此窗口即停止服务。
echo.
"%PY%" -m workbench.app --port 8765
pause
exit /b 0

:NO_PY
echo [错误] 未找到 Python 3.13。
echo 本项目 qlib 原生扩展为 cp313，需要 Python 3.13。
echo 安装 Python 3.13 后加入 PATH，或确认 WorkBuddy 内置 Python 路径未被改动。
pause
exit /b 1

:INSTALL_DEPS
echo [提示] 缺少运行依赖，正在按 packaging\requirements-workbench.txt 自动安装...
"%PY%" -m pip install -r "%~dp0packaging\requirements-workbench.txt"
if errorlevel 1 goto :DEPS_FAIL
"%PY%" -c "import flask, ruamel.yaml, pandas, numpy, qlib, dill, redis_lock, pymongo, cvxpy, pyarrow, akshare" >nul 2>&1
if errorlevel 1 goto :DEPS_FAIL
goto :READY

:DEPS_FAIL
echo [错误] 运行依赖安装失败。请检查网络 / pip 源后重试：
echo   "%PY%" -m pip install -r "%~dp0packaging\requirements-workbench.txt"
echo   并确认已在本目录执行过： pip install -e .
pause
exit /b 1
