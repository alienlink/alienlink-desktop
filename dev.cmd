@echo off
rem Starts AlienLink in development mode (Vite + Tauri). Double-click it or run it from a terminal.
cd /d "%~dp0"
if not exist node_modules (
  echo Installing npm packages...
  call npm install || goto :fail
)
call npm run tauri dev
goto :eof

:fail
echo.
echo npm install failed. See the output above.
pause
