@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv-yolo312\Scripts\python.exe"
set "FRONTEND_DIR=%~dp0frontend"
set "HEALTH_URL=http://127.0.0.1:8000/api/health"
set "APP_URL=http://127.0.0.1:8000/"

if not exist "%PYTHON%" (
    echo ERROR: NPU Python environment not found:
    echo %PYTHON%
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js and npm are required to build the Studio interface.
    echo Install Node.js, then run this launcher again.
    pause
    exit /b 1
)

echo Building Snapdragon NPU Studio interface...
pushd "%FRONTEND_DIR%"
if not exist "node_modules\vite\bin\vite.js" (
    call npm install
    if errorlevel 1 (
        popd
        echo ERROR: Frontend dependency installation failed.
        pause
        exit /b 1
    )
)
call npm run build
if errorlevel 1 (
    popd
    echo ERROR: Frontend build failed.
    pause
    exit /b 1
)
popd

call :checkHealth
if not errorlevel 1 goto openBrowser

echo Starting Snapdragon NPU Studio...
start "Qualcomm NPU AI Lab server" "%PYTHON%" -u -m uvicorn npu_yolo_app:app --host 127.0.0.1 --port 8000 --log-level info

echo Waiting for strict QNN startup and the React interface. This can take several seconds...
for /L %%i in (1,1,45) do (
    call :checkHealth
    if not errorlevel 1 goto openBrowser
    powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2" >nul 2>&1
)

echo ERROR: The app did not become ready within 90 seconds.
echo Check the Qualcomm NPU AI Lab server window for the startup error.
pause
exit /b 1

:checkHealth
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; try { $health=Invoke-RestMethod -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($health.status -eq 'ready' -and $health.cpu_fallback_disabled_for_npu -eq $true -and $health.frontend -eq 'react') { exit 0 } } catch { }; exit 1" >nul 2>&1
exit /b %errorlevel%

:openBrowser
echo Strict QNN and React frontend health checks passed. Opening %APP_URL%
start "" "%APP_URL%"
exit /b 0
