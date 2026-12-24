@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    pause
    exit /b 1
)

python -c "import streamlit, torch, PIL, numpy" >nul 2>nul
if errorlevel 1 (
    echo Installing app requirements...
    python -m pip install -r requirements-app.txt
    if errorlevel 1 (
        echo [ERROR] Could not install requirements.
        pause
        exit /b 1
    )
)

python -c "import datasets, torchvision, huggingface_hub" >nul 2>nul
if errorlevel 1 (
    echo [WARN] Some training/evaluation packages are missing ^(datasets / torchvision / huggingface_hub^).
    echo        Run: python -m pip install -r requirements-app.txt
    echo        Inference and Autoencoder will still work.
)

echo Starting Manga Colorization Studio at http://localhost:8501 ...
python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 pause
