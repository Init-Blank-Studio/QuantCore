@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined QUANTCORE_UV_EXE (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "QUANTCORE_UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
    ) else (
        set "QUANTCORE_UV_EXE=uv.exe"
    )
)
"%QUANTCORE_UV_EXE%" run --frozen python -m quantcore.ops.paper_job --notify
exit /b %errorlevel%
