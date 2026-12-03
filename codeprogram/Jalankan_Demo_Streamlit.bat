@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=C:\Users\ASUS\AppData\Local\Programs\Python\Python39\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

set "STREAMLIT_SERVER_MAX_UPLOAD_SIZE=1024"
set "STREAMLIT_SERVER_MAX_MESSAGE_SIZE=1024"
set "STREAMLIT_SERVER_ENABLE_CORS=false"
set "STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false"

echo ===================================================
echo   Menjalankan Demo Streamlit Deteksi Kantuk (GA-CNN + ViT)
echo   Mode: Khusus Unggah Gambar (Tanpa Live Video)
echo ===================================================
echo.
"%PY_EXE%" -m streamlit run "%~dp0app.py" --server.address localhost --server.headless false --server.maxUploadSize 1024 --server.maxMessageSize 1024 --server.enableCORS false --server.enableXsrfProtection false

if errorlevel 1 (
    echo.
    echo [PERINGATAN] Aplikasi berhenti dengan kode error %errorlevel%.
    pause
)
endlocal
