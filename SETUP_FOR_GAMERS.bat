@echo off
title NidhoggAI - 1-Click Windows Setup
cd /d "%~dp0"
echo ======================================================================
echo   NidhoggAI (GPLv3) - 1-Click Windows Setup for Steam Nidhogg
echo   Offline / Local Practice Only (Online Play Automatically Disabled)
echo ======================================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ was not found on your PATH.
    echo Please install Python 3.11 or 3.12 from https://www.python.org/downloads/
    echo IMPORTANT: Check "Add Python to PATH" during installation, then re-run this file.
    echo.
    pause
    exit /b 1
)

python --version
echo.
echo [1/4] Upgrading pip and creating checkpoint folders...
python -m pip install --upgrade pip --quiet
if not exist "checkpoints" mkdir "checkpoints"
if not exist "checkpoints\unrestricted" mkdir "checkpoints\unrestricted"

echo [2/4] Installing PyTorch, NumPy, and Pillow (lightweight CPU build if PyTorch not yet installed)...
python -c "import torch" >nul 2>&1
if errorlevel 1 (
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install numpy pillow --quiet
) else (
    echo       PyTorch already installed!
    python -m pip install numpy pillow --quiet
)

echo [3/4] Installing NidhoggAI package and extracting all 5 maps from your local Steam Nidhogg...
python -m pip install -e . --no-deps --quiet
python scripts\extract_from_steam.py
if errorlevel 1 (
    echo.
    echo [WARN] Could not auto-locate Steam Nidhogg data.win for Castle geometry.
    echo        If Nidhogg is installed in a custom folder, run:
    echo        python scripts\extract_from_steam.py --data-win "D:\Path\To\Nidhogg\data.win"
)
python scripts\extract_all_maps.py
if errorlevel 1 (
    echo.
    echo [WARN] Could not auto-locate Steam Nidhogg data.win for all-5-maps geometry.
    echo        If Nidhogg is installed in a custom folder, run:
    echo        python scripts\extract_all_maps.py --data-win "D:\Path\To\Nidhogg\data.win"
)

echo [4/4] Verifying live bridge (works on ALL CPUs/GPUs - AMD, Intel, NVIDIA, integrated)...
python -c "import torch; from nidhogg.rl.model import NidhoggActorCritic; from nidhogg.rl.multimap import MAP_SPECS; from nidhogg.live.mem_reader import NidhoggMemoryReader; print('      Verified OK! Torch:', torch.__version__, '| Maps:', list(MAP_SPECS.keys()))"
if errorlevel 1 (
    echo.
    echo [ERROR] Verification failed. Check the output above.
    pause
    exit /b 1
)

echo.
echo ======================================================================
echo   SETUP COMPLETE!
echo   Next steps:
echo     1. Place Human-Limited .pt checkpoints in "checkpoints\"
echo        and Unrestricted God AI .pt checkpoints in "checkpoints\unrestricted\"
echo     2. Open Steam Nidhogg and start a LOCAL match (any of the 5 maps)
echo     3. Double-click PLAY_NIDHOGG_AI.bat and choose [1], [G], or a progression checkpoint!
echo ======================================================================
echo.
pause
