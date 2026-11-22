@echo off
rem Jalankan web RETENZA. Pertama kali: membuat lingkungan Python (.venv) dan memasang library.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Menyiapkan lingkungan Python, tunggu sebentar...
    py -m venv .venv 2>nul || python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
