@echo off
setlocal
cd /d "%~dp0"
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
