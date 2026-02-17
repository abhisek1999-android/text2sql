@echo off
echo ========================================
echo Setting up Python environment...
echo ========================================

:: Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not in PATH!
    pause
    exit /b 1
)

:: Create virtual environment if it doesn't exist
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
) else (
    echo Virtual environment already exists.
)

:: Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Install dependencies from pyproject.toml
echo Installing dependencies...
pip install .

:: Run main.py
echo ========================================
echo Running main.py...
echo ========================================
python text2sql\main.py

:: Keep window open if there's an error
if errorlevel 1 (
    echo.
    echo Script finished with errors.
    pause
)
