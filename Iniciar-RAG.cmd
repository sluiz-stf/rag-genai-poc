@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 python -m venv .venv
 if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -c "import chromadb,fastapi,uvicorn,streamlit,pypdf,bs4,dotenv,requests" >nul 2>&1
if errorlevel 1 (
 .venv\Scripts\python.exe -m pip install -r requirements.txt
 if errorlevel 1 goto fail
)
.venv\Scripts\python.exe scripts\demo.py
if not errorlevel 1 exit /b 0
:fail
echo Confira o Python 3.11 e as portas 8000 e 8501.
pause
exit /b 1
