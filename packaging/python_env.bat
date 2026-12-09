@echo off
rem Select a Python 3.13 interpreter compatible with the packaged cp313 qlib extensions.
set "PY="

rem 1) WorkBuddy default Python env (already has pandas/numpy/flask/akshare)
set "WB_ENV=C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if exist "%WB_ENV%" (
  call :TRY "%WB_ENV%"
  if not errorlevel 1 exit /b 0
)

rem 2) WorkBuddy embedded Python (bare interpreter)
set "WB_PY=C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\python.exe"
if exist "%WB_PY%" (
  call :TRY "%WB_PY%"
  if not errorlevel 1 exit /b 0
)

rem 3) py launcher -3.13
where py >nul 2>&1
if not errorlevel 1 (
  for /f "delims=" %%P in ('py -3.13 -c "import sys;print(sys.executable)" 2^>nul') do (
    call :TRY "%%P"
    if not errorlevel 1 exit /b 0
  )
)

rem 4) python in PATH
for /f "delims=" %%P in ('python -c "import sys;print(sys.executable)" 2^>nul') do (
  call :TRY "%%P"
  if not errorlevel 1 exit /b 0
)

exit /b 1

:TRY
set "CAND=%~1"
if not exist "%CAND%" exit /b 1
"%CAND%" -c "import sys;raise SystemExit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
set "PY=%CAND%"
exit /b 0
