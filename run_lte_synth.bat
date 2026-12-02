@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-amc\Scripts\python.exe" (
    ".venv-amc\Scripts\python.exe" -m signal_processing.lte.udp_synth %*
) else (
    py -3.14 -m signal_processing.lte.udp_synth %*
)
