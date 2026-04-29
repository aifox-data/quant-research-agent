@echo off
setlocal EnableDelayedExpansion
REM ============================================================================
REM scheduled-resume.bat
REM
REM Runs Claude Code unattended after the user's rate-limit window resets.
REM Reads the pending task from .claude-queue\next-task.md, hands it to
REM `claude -p`, logs everything, and archives the queue file when done.
REM
REM Triggered by Windows Task Scheduler -- see scripts\scheduled-resume.xml.
REM
REM Workflow:
REM   1. Before going to bed, write your task into .claude-queue\next-task.md
REM   2. Task fires at the scheduled time (e.g. 03:05 AM)
REM   3. claude -p reads that file and executes
REM   4. Output logged to logs\scheduled-resume_YYYY-MM-DD_HH-MM.log
REM   5. Queue file moved to .claude-queue\processed\ on success
REM
REM If next-task.md is absent: nothing happens (no-op, exits 0).
REM If claude returns non-zero: queue file is left in place for retry next run.
REM ============================================================================

REM --- CONFIGURE THESE TWO LINES IF YOUR LAYOUT DIFFERS ----------------------
set "PROJECT_DIR=C:\dev\quant-research-agent"
set "CLAUDE_BIN=claude"
REM ----------------------------------------------------------------------------

set "QUEUE_FILE=%PROJECT_DIR%\.claude-queue\next-task.md"
set "PROCESSED_DIR=%PROJECT_DIR%\.claude-queue\processed"
set "SUMMARY_FILE=%PROJECT_DIR%\.claude-queue\last-summary.md"
set "LOG_DIR=%PROJECT_DIR%\logs"

REM ---- Timestamp: YYYY-MM-DD_HH-MM (locale-stable via wmic) -----------------
for /f "tokens=2 delims==" %%a in ('wmic OS Get localdatetime /value 2^>nul') do set "DT=%%a"
if not defined DT (
    REM Fallback if wmic is gone (Win11 24H2 sometimes drops it)
    for /f "tokens=1-3 delims=/ " %%a in ("%date%") do set "D=%%c-%%a-%%b"
    for /f "tokens=1-2 delims=:." %%a in ("%time: =0%") do set "T=%%a-%%b"
    set "TS=%D%_%T%"
) else (
    set "TS=!DT:~0,4!-!DT:~4,2!-!DT:~6,2!_!DT:~8,2!-!DT:~10,2!"
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if not exist "%PROCESSED_DIR%" mkdir "%PROCESSED_DIR%"

set "LOG_FILE=%LOG_DIR%\scheduled-resume_%TS%.log"

REM ---- Header ---------------------------------------------------------------
> "%LOG_FILE%" echo === scheduled-resume started %date% %time% ===
>>"%LOG_FILE%" echo PROJECT_DIR=%PROJECT_DIR%
>>"%LOG_FILE%" echo CLAUDE_BIN=%CLAUDE_BIN%
>>"%LOG_FILE%" echo.

REM ---- Sanity checks --------------------------------------------------------
if not exist "%PROJECT_DIR%" (
    >>"%LOG_FILE%" echo ERROR: PROJECT_DIR does not exist.
    exit /b 2
)

if not exist "%QUEUE_FILE%" (
    >>"%LOG_FILE%" echo No queued task; %QUEUE_FILE% missing. Exiting cleanly.
    exit /b 0
)

cd /d "%PROJECT_DIR%" || (
    >>"%LOG_FILE%" echo ERROR: failed to cd into %PROJECT_DIR%
    exit /b 3
)

REM ---- Verify claude is on PATH --------------------------------------------
where %CLAUDE_BIN% >nul 2>&1
if errorlevel 1 (
    >>"%LOG_FILE%" echo ERROR: '%CLAUDE_BIN%' not found on PATH.
    >>"%LOG_FILE%" echo Hint: set CLAUDE_BIN to a full path, e.g. "C:\Users\%USERNAME%\AppData\Roaming\npm\claude.cmd".
    exit /b 4
)

REM ---- Log the queue file content for traceability --------------------------
>>"%LOG_FILE%" echo --- queued task ---
type "%QUEUE_FILE%" >> "%LOG_FILE%"
>>"%LOG_FILE%" echo.
>>"%LOG_FILE%" echo --- claude run ----

REM ---- Run Claude Code in headless mode -------------------------------------
REM   --dangerously-skip-permissions: required for unattended runs (no prompts)
REM   --max-turns: hard cap to stop runaway loops
REM   -p:           non-interactive print mode (one-shot, exits when done)
REM
REM Prompt asks Claude to read the queue file itself (no stdin/quoting issues).
%CLAUDE_BIN% -p "Read .claude-queue/next-task.md and complete the task described there. When done, write a concise summary (5-10 lines) of what was changed to .claude-queue/last-summary.md. If the task is too large to finish within the turn budget, do as much as you safely can and write what you completed plus what remains to .claude-queue/last-summary.md." --dangerously-skip-permissions --max-turns 50 >> "%LOG_FILE%" 2>&1

set "RC=%ERRORLEVEL%"
>>"%LOG_FILE%" echo.
>>"%LOG_FILE%" echo --- claude exit code: %RC% ---

if not "%RC%"=="0" (
    >>"%LOG_FILE%" echo Non-zero exit. Queue file LEFT IN PLACE for the next run to retry.
    exit /b %RC%
)

REM ---- Archive on success ---------------------------------------------------
move "%QUEUE_FILE%" "%PROCESSED_DIR%\next-task_%TS%.md" >nul 2>&1
if exist "%SUMMARY_FILE%" (
    move "%SUMMARY_FILE%" "%PROCESSED_DIR%\summary_%TS%.md" >nul 2>&1
)
>>"%LOG_FILE%" echo Archived queue + summary to %PROCESSED_DIR%
>>"%LOG_FILE%" echo === done %date% %time% ===

endlocal
exit /b 0
