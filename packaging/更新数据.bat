@echo off
chcp 65001 >nul
title 更新A股基线数据
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "MLFLOW_ALLOW_FILE_STORE=true"

call "%~dp0python_env.bat"
if errorlevel 1 goto :NO_PY

"%PY%" -c "import requests, ruamel.yaml" >nul 2>&1
if errorlevel 1 (
  echo [提示] 缺少运行依赖，正在自动安装...
  "%PY%" -m pip install -r "%~dp0requirements-workbench.txt"
  if errorlevel 1 goto :DEPS_FAIL
)

echo ============================================
echo   A股基线数据更新工具
echo ============================================
echo.
echo  [1] 在线下载最新基线（8路并发，约546MB）
echo  [2] 检查当前数据版本
echo  [3] 退出
echo.
set /p choice=请选择 [1/2/3]:

if "%choice%"=="1" (
  echo 开始下载，镜像 gh-proxy.com...
  "%PY%" -m a_share.data.bootstrap_cn install --target_dir "%USERPROFILE%\.qlib\qlib_data\cn_data" --mirror https://gh-proxy.com --concurrency 8
) else if "%choice%"=="2" (
  "%PY%" -m a_share.data.bootstrap_cn check --target_dir "%USERPROFILE%\.qlib\qlib_data\cn_data"
)

pause
exit /b 0

:NO_PY
echo [错误] 未找到 Python 3.13。
echo 交付包内 qlib 原生扩展为 cp313，需 Python 3.13（WorkBuddy 内置 Python 优先）。
pause
exit /b 1

:DEPS_FAIL
echo [错误] 依赖自动安装失败，请手动执行：
echo   "%PY%" -m pip install -r "%~dp0requirements-workbench.txt"
pause
exit /b 1
