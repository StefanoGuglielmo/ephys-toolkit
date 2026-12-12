@echo off
rem Generates the synthetic test dataset (8 mice, about 1.7 GB) next to this folder, in ..\ephys_synthetic.
rem Options can be added after the script name, e.g.:  make_synthetic_data.bat --mice 4 --minutes 3
cd /d "%~dp0"

set "ACTIVATE="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if not defined ACTIVATE if exist "%%~D\Scripts\activate.bat" set "ACTIVATE=%%~D\Scripts\activate.bat"
)
if not defined ACTIVATE (
    echo Could not find Anaconda or Miniconda. Edit ACTIVATE in this file to point to your Scripts\activate.bat.
    pause
    exit /b 1
)

call "%ACTIVATE%" ephys_toolkit
if errorlevel 1 (
    echo Could not activate the conda environment "ephys_toolkit".
    pause
    exit /b 1
)

python scripts\make_synthetic_data.py %*
pause
