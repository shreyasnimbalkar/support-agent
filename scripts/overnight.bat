@echo off
rem Final benchmark: 4 agent versions x tau2 test split x 4 tries, retail then airline.
rem Safe to run again: it continues where it stopped and re-runs API-error conversations.
cd /d "%~dp0.."
set PY=python
if exist "%USERPROFILE%\.venvs\sa\Scripts\python.exe" set PY=%USERPROFILE%\.venvs\sa\Scripts\python.exe
set DATA=%USERPROFILE%\support-agent-data
if not exist "%DATA%" mkdir "%DATA%"
set LOG=%DATA%\final.log
set ARGS=--split test --trials 4 --variants graph_single graph_router graph_review graph_router_review --agent-model openrouter/z-ai/glm-5.3-flash --user-model openrouter/deepseek/deepseek-v4.1-flash-1017 --judge-model openrouter/minimax/minimax-m3 --concurrency 8 --run-name final

echo Started %date% %time%. Leave this window open; progress goes to %LOG%
echo ===== started %date% %time% >> "%LOG%"
"%PY%" scripts\run_bench.py --domain retail %ARGS% >> "%LOG%" 2>&1
echo Retail finished (exit code %errorlevel%) at %time%
"%PY%" scripts\run_bench.py --domain airline %ARGS% >> "%LOG%" 2>&1
echo Airline finished (exit code %errorlevel%) at %time%
echo ===== finished %date% %time% >> "%LOG%"
echo.
if exist results\final_retail_test.md type results\final_retail_test.md
echo.
if exist results\final_airline_test.md type results\final_airline_test.md
echo.
echo Done. Full log: %LOG%
pause
