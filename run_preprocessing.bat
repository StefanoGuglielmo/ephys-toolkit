@echo off
rem Starts the ephys_toolkit preprocessing app in the ephys_toolkit conda environment.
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

python run_preprocessing.py
if errorlevel 1 pause
