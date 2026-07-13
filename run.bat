@echo off
cd /d "%~dp0"
echo Starting SoundMatch Web Application...
call .venv\Scripts\activate.bat
streamlit run app.py
pause
