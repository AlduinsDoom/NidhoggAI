@echo off
setlocal enabledelayedexpansion
title NidhoggAI - Dynamic Checkpoint Launcher (GPLv3)
cd /d "%~dp0"

:MENU
cls
echo ======================================================================
echo   NidhoggAI - All-5-Maps Live Launcher (GPLv3)
echo   Auto-Routes Installed Maps (Castle, Mines, Clouds, Wilds, Cemetery)
echo   STRICTLY OFFLINE / LOCAL PLAY ONLY (Auto-disables Online)
echo ======================================================================
echo.

REM --- Reset dynamic menu state ---
set "NEXT_NUM=2"
set "PROG_COUNT=0"
set "ANY_PT=0"
set "HL_COUNT=0"
set "HL_MAPS="
set "HL_ENTRY="
set "GOD_COUNT=0"
set "GOD_MAPS="
set "GOD_ENTRY="

for /f "tokens=1 delims==" %%V in ('set OPT_CKPT_ 2^>nul') do set "%%V="
for /f "tokens=1 delims==" %%V in ('set OPT_LABEL_ 2^>nul') do set "%%V="

REM --- 1. Scan sequential Castle progression checkpoints (only show installed!) ---
call :ADD_PROG "checkpoints\nidhogg_castle_u01000.pt"    "Castle - Update 1,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u02000.pt"    "Castle - Update 2,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u03000.pt"    "Castle - Update 3,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u04000.pt"    "Castle - Update 4,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u05000.pt"    "Castle - Update 5,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u06000.pt"    "Castle - Update 6,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u07000.pt"    "Castle - Update 7,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u08000.pt"    "Castle - Update 8,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u09000.pt"    "Castle - Update 9,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u10000.pt"    "Castle - Update 10,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u11000.pt"    "Castle - Update 11,000"
call :ADD_PROG "checkpoints\nidhogg_castle_u12000.pt"    "Castle - Update 12,000"
call :ADD_PROG "checkpoints\nidhogg_castle_final.pt"     "Castle - Update 12,300"
call :ADD_PROG "checkpoints\nidhogg_castle_v2_final.pt"  "Castle - Update 13,400"

REM --- 2. Detect Human-Limited V3-Nash maps for [1] Bundle ---
call :CHECK_HL "Castle"   "checkpoints\nidhogg_castle_v3_nash.pt" "checkpoints\nidhogg_castle_v3_nash_ema.pt" "checkpoints\nidhogg_castle_v3_r3.pt" "checkpoints\nidhogg_castle_v3_r2.pt" "checkpoints\nidhogg_castle_v3_final.pt"
call :CHECK_HL "Mines"    "checkpoints\nidhogg_mines_v3_nash.pt" "checkpoints\nidhogg_mines_v3_nash_ema.pt" "checkpoints\nidhogg_mines_v3.pt" "checkpoints\nidhogg_mines.pt"
call :CHECK_HL "Clouds"   "checkpoints\nidhogg_clouds_v3_nash.pt" "checkpoints\nidhogg_clouds_v3_nash_ema.pt" "checkpoints\nidhogg_clouds_v3.pt" "checkpoints\nidhogg_clouds.pt"
call :CHECK_HL "Wilds"    "checkpoints\nidhogg_wilds_v3_nash.pt" "checkpoints\nidhogg_wilds_v3_nash_ema.pt" "checkpoints\nidhogg_wilds_v3.pt" "checkpoints\nidhogg_wilds.pt"
call :CHECK_HL "Cemetery" "checkpoints\nidhogg_cemetery_v3_nash_ema.pt" "checkpoints\nidhogg_cemetery_v3_nash.pt" "checkpoints\nidhogg_cemetery_v3.pt" "checkpoints\nidhogg_cemetery.pt"

REM --- 3. Detect Unrestricted 60Hz/0ms God AI maps for [G] Bundle ---
call :CHECK_GOD "Castle"   "checkpoints\unrestricted\nidhogg_castle_god_nash.pt" "checkpoints\unrestricted\nidhogg_castle_god_nash_ema.pt" "checkpoints\unrestricted\nidhogg_castle_god_r3.pt" "checkpoints\unrestricted\nidhogg_castle_god_r2.pt" "checkpoints\unrestricted\nidhogg_castle_god_r1.pt" "checkpoints\unrestricted\nidhogg_castle_god_u06000.pt" "checkpoints\unrestricted\nidhogg_castle_god_latest.pt" "checkpoints\nidhogg_castle_god_nash.pt" "checkpoints\nidhogg_castle_god_u06000.pt"
call :CHECK_GOD "Mines"    "checkpoints\unrestricted\nidhogg_mines_god_nash.pt" "checkpoints\unrestricted\nidhogg_mines_god_nash_ema.pt" "checkpoints\unrestricted\nidhogg_mines_god_r1.pt" "checkpoints\nidhogg_mines_god_nash.pt"
call :CHECK_GOD "Clouds"   "checkpoints\unrestricted\nidhogg_clouds_god_nash.pt" "checkpoints\unrestricted\nidhogg_clouds_god_nash_ema.pt" "checkpoints\unrestricted\nidhogg_clouds_god_r1.pt" "checkpoints\nidhogg_clouds_god_nash.pt"
call :CHECK_GOD "Wilds"    "checkpoints\unrestricted\nidhogg_wilds_god_nash.pt" "checkpoints\unrestricted\nidhogg_wilds_god_nash_ema.pt" "checkpoints\unrestricted\nidhogg_wilds_god_r1.pt" "checkpoints\nidhogg_wilds_god_nash.pt"
call :CHECK_GOD "Cemetery" "checkpoints\unrestricted\nidhogg_cemetery_god_nash.pt" "checkpoints\unrestricted\nidhogg_cemetery_god_nash_ema.pt" "checkpoints\unrestricted\nidhogg_cemetery_god_r1.pt" "checkpoints\nidhogg_cemetery_god_nash.pt"

REM --- Check if any .pt file exists at all ---
if exist "checkpoints\*.pt" set "ANY_PT=1"
if exist "checkpoints\unrestricted\*.pt" set "ANY_PT=1"

if "%ANY_PT%"=="0" (
    echo   No .pt checkpoints were found in checkpoints\ yet.
    echo.
    echo   Download checkpoints from GitHub Releases:
    echo     https://github.com/AlduinsDoom/NidhoggAI/releases/latest
    echo.
    echo   Place Human-Limited .pt files in:    checkpoints\
    echo   Place Unrestricted God AI files in:  checkpoints\unrestricted\
    echo.
    echo     [R] Rescan checkpoints\
    echo     [Q] Quit
    echo.
    set "CHOICE="
    set /p CHOICE="Enter choice [R, Q]: "
    if not defined CHOICE goto MENU
    set "CHOICE=!CHOICE: =!"
    if /i "!CHOICE!"=="Q" exit /b 0
    goto MENU
)

echo   Detected Checkpoints (only showing files installed in checkpoints\):
echo.

if %PROG_COUNT% GTR 0 (
    set /a LAST_NUM=NEXT_NUM-1
    for /L %%I in (2,1,!LAST_NUM!) do (
        set "NUM_PAD=%%I"
        if %%I LSS 10 set "NUM_PAD= %%I"
        echo     [!NUM_PAD!] !OPT_LABEL_%%I!
    )
)

if %HL_COUNT% GTR 0 (
    if %HL_COUNT% EQU 5 (
        echo     [ 1] Human-Limited AI Bundle  [All 5/5 Maps: !HL_MAPS!]
    ) else (
        echo     [ 1] Human-Limited AI Bundle  [!HL_COUNT!/5 Maps: !HL_MAPS!]
    )
)

if %GOD_COUNT% GTR 0 (
    if %GOD_COUNT% EQU 5 (
        echo     [ G] Unrestricted God AI      [All 5/5 Maps: !GOD_MAPS!]
    ) else (
        echo     [ G] Unrestricted God AI      [!GOD_COUNT!/5 Maps: !GOD_MAPS!]
    )
)

echo.
echo     [ L] List / load any .pt file manually
echo     [ R] Rescan checkpoints\
echo     [ Q] Quit
echo.

set "CHOICE="
set /p CHOICE="Enter choice: "
if not defined CHOICE goto MENU
set "CHOICE=%CHOICE: =%"

set "CKPT="
set "EXTRA_FLAGS="

if /i "%CHOICE%"=="Q" exit /b 0
if /i "%CHOICE%"=="R" goto MENU

if "%CHOICE%"=="1" (
    if %HL_COUNT% GTR 0 (
        set "CKPT=!HL_ENTRY!"
    ) else (
        goto INVALID_CHOICE
    )
)

if /i "%CHOICE%"=="G" (
    if %GOD_COUNT% GTR 0 (
        set "CKPT=!GOD_ENTRY!"
        set "EXTRA_FLAGS=--no-human-limits"
    ) else (
        goto INVALID_CHOICE
    )
)

if /i "%CHOICE%"=="L" (
    echo.
    if exist "checkpoints\*.pt" (
        echo Files in checkpoints\:
        dir /b checkpoints\*.pt 2>nul
    )
    if exist "checkpoints\unrestricted\*.pt" (
        echo.
        echo Files in checkpoints\unrestricted\:
        dir /b checkpoints\unrestricted\*.pt 2>nul
    )
    echo.
    set "MANUAL_F="
    set /p MANUAL_F="Type filename (prefix unrestricted\ if in unrestricted folder): "
    if not defined MANUAL_F goto MENU
    set "CKPT=checkpoints\!MANUAL_F!"
    set "EXTRA_FLAGS=--no-auto-map"
)

if not defined CKPT (
    if defined OPT_CKPT_%CHOICE% (
        set "CKPT=!OPT_CKPT_%CHOICE%!"
        set "EXTRA_FLAGS=--no-auto-map"
    )
)

if not defined CKPT goto INVALID_CHOICE
if not exist "%CKPT%" (
    echo.
    echo [ERROR] Checkpoint not found: %CKPT%
    echo.
    pause
    goto MENU
)

echo.
echo   Which player slot should the AI control?
echo     [1] Player 1  (Auto-reads your Nidhogg P1 keys; default WASD + F/G)
echo     [2] Player 2  (Auto-reads your Nidhogg P2 keys; default Arrows + M/N)
echo     [3] Force Standard P1  (WASD + F Attack + G Jump)
echo     [4] Force Standard P2  (Arrow Keys + M Attack + N Jump)
echo.
set "KCHOICE="
set /p KCHOICE="Enter choice [1-4, default 1]: "
set "KEYS=p1"
set "PLAYER_SLOT=0"
set "SLOT_LABEL=Player 1 (Yellow)"
if "%KCHOICE%"=="2" (
    set "KEYS=p2"
    set "PLAYER_SLOT=1"
    set "SLOT_LABEL=Player 2 (Orange)"
)
if "%KCHOICE%"=="3" (
    set "KEYS=wasd"
    set "PLAYER_SLOT=0"
    set "SLOT_LABEL=Player 1 (Yellow)"
)
if "%KCHOICE%"=="4" (
    set "KEYS=arrows"
    set "PLAYER_SLOT=1"
    set "SLOT_LABEL=Player 2 (Orange)"
)

echo.
echo ======================================================================
echo   Launching NidhoggAI: %CKPT%
echo   Slot   : %SLOT_LABEL%  ^|  Keys: %KEYS%
echo   Hotkeys: F8 = Swap Yellow/Orange  ^|  F9 = Pause  ^|  F10 = Exit
echo   NOTE   : Click the Steam Nidhogg window to start!
echo ======================================================================
echo.
python -u -m nidhogg.live.play_live --checkpoint "%CKPT%" --player %PLAYER_SLOT% --keys %KEYS% --temperature 0.85 --os-lag-frames -1 %EXTRA_FLAGS%
echo.
pause
goto MENU

:INVALID_CHOICE
echo.
echo [WARN] "%CHOICE%" is not an available option. Only installed checkpoints are listed.
timeout /t 2 >nul
goto MENU

:ADD_PROG
if exist "%~1" (
    set "OPT_CKPT_!NEXT_NUM!=%~1"
    set "OPT_LABEL_!NEXT_NUM!=%~2  (%~nx1)"
    set /a NEXT_NUM+=1
    set /a PROG_COUNT+=1
)
goto :eof

:CHECK_HL
set "MNAME=%~1"
shift
:CHECK_HL_LOOP
if "%~1"=="" goto :eof
if exist "%~1" (
    set /a HL_COUNT+=1
    if defined HL_MAPS (set "HL_MAPS=!HL_MAPS!, !MNAME!") else (set "HL_MAPS=!MNAME!")
    if not defined HL_ENTRY set "HL_ENTRY=%~1"
    goto :eof
)
shift
goto CHECK_HL_LOOP

:CHECK_GOD
set "MNAME=%~1"
shift
:CHECK_GOD_LOOP
if "%~1"=="" goto :eof
if exist "%~1" (
    set /a GOD_COUNT+=1
    if defined GOD_MAPS (set "GOD_MAPS=!GOD_MAPS!, !MNAME!") else (set "GOD_MAPS=!MNAME!")
    if not defined GOD_ENTRY set "GOD_ENTRY=%~1"
    goto :eof
)
shift
goto CHECK_GOD_LOOP
