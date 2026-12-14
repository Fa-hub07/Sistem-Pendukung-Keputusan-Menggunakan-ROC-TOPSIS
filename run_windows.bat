@echo off
setlocal
cd /d "%~dp0"
echo =====================================================
echo   SPK ROC-TOPSIS V2.1 - Keamanan dan Kenyamanan
echo =====================================================
if not exist ".venv\Scripts\python.exe" (
  echo Membuat virtual environment...
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Gagal membuat virtual environment. Pastikan Python 3 terpasang.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
echo Memasang library...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Instalasi gagal. Periksa koneksi internet dan file requirements.txt.
  pause
  exit /b 1
)
echo Menjalankan SPK ROC-TOPSIS...
python -m streamlit run app.py
pause
