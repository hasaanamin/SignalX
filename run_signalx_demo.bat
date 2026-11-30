@echo off
setlocal
cd /d "%~dp0"
if not defined SIGNALX_AMC_CHECKPOINT (
    if exist "output\ota_retrain\ota_only_verified\model.joblib" (
        set "SIGNALX_AMC_CHECKPOINT=%~dp0output\ota_retrain\ota_only_verified\model.joblib"
    )
    if exist "output\ota_retrain\ota_only_improved\model.joblib" (
        set "SIGNALX_AMC_CHECKPOINT=%~dp0output\ota_retrain\ota_only_improved\model.joblib"
    )
)
if exist ".venv-amc\Scripts\python.exe" (
    ".venv-amc\Scripts\python.exe" -m signal_processing.ui.demo_app %*
) else (
    py -3.14 -m signal_processing.ui.demo_app %*
)
if errorlevel 1 (
    echo.
    echo The SignalX demo could not start. Check the Python environment and PyQt6/pyqtgraph.
    pause
)
