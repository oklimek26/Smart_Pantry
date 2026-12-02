@echo off
setlocal
cd /d "%~dp0"
echo This makes the local Smart Pantry website reachable by anyone with the temporary link.
echo Share only with trusted testers. Closing this window stops the public link.
choice /C YN /M "Start sharing"
if errorlevel 2 exit /b
powershell -NoProfile -Command "try { $r=Invoke-RestMethod -Uri 'http://127.0.0.1:7860/api/health' -TimeoutSec 5; if($r.status -ne 'ok'){exit 1} } catch {exit 1}"
if errorlevel 1 (
  echo Open OPEN_LOCAL_APP.bat first, and make sure Smart Pantry loads in your browser.
  pause
  exit /b 1
)
if exist "%~dp0cloudflared.exe" (
  "%~dp0cloudflared.exe" tunnel --url http://127.0.0.1:7860
) else (
  where cloudflared >nul 2>nul
  if errorlevel 1 (
    echo Download the Windows 64-bit executable from the official Cloudflare page.
    echo Rename it cloudflared.exe and put it beside this launcher, then double-click again.
    start "" "https://developers.cloudflare.com/tunnel/downloads/"
    pause
    exit /b 1
  )
  cloudflared tunnel --url http://127.0.0.1:7860
)
pause
