@echo off
rem Karaoke fuer Windows: richtet alles im Projektordner ein und startet die App.
rem
rem   start.bat               einrichten (falls noetig), starten und im Browser oeffnen
rem   start.bat background    im Hintergrund starten (ohne Fenster)
rem   start.bat open          im Hintergrund starten (falls noetig) und im Browser oeffnen
rem   start.bat stop          Hintergrund-Instanz beenden
rem   start.bat status        laeuft die App?
rem   start.bat desktop       Verknuepfung "Karaoke" auf dem Desktop anlegen
rem   start.bat setup         nur einrichten (uv, Python, Pakete, Modelle), nicht starten
rem   start.bat check         Pruefliste ausfuehren (Grafikkarte, Modelle, Zeiten)
rem   start.bat update-ytdlp  yt-dlp aktualisieren (wenn YouTube-Links nicht mehr laden)
rem   start.bat test          Tests ausfuehren
rem
rem Nichts ausserhalb dieses Ordners wird veraendert:
rem   .tools\   uv, Python, llama.cpp und Download-Caches
rem   .venv\    Python-Pakete
rem   models\   Modelle
rem   data\     Songs, Datenbank, Protokolle
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "TOOLS=%ROOT%\.tools"
set "VENV=%ROOT%\.venv"
set "UV=%TOOLS%\uv.exe"
set "PY=%VENV%\Scripts\python.exe"
set "PYW=%VENV%\Scripts\pythonw.exe"
set "PID_FILE=%ROOT%\data\server.pid"
set "LOG_FILE=%ROOT%\data\logs\server.log"

rem curl und tar gehoeren seit Windows 10 zum System. Sie werden mit vollem Pfad aufgerufen,
rem damit nicht versehentlich gleichnamige Programme aus anderer Software benutzt werden.
rem Feste Version mit Pruefsumme, damit jeder dieselbe, gepruefte Datei bekommt
set "UV_VERSION=0.13.12"
set "UV_SHA256=12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d"

rem --- alles im Projektordner halten -------------------------------------------
set "UV_CACHE_DIR=%TOOLS%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%TOOLS%\python"
set "UV_PYTHON_BIN_DIR=%TOOLS%\bin"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_PROJECT_ENVIRONMENT=%VENV%"
set "UV_MANAGED_PYTHON=1"
set /p UV_PYTHON=<"%ROOT%\.python-version"
set "HF_HOME=%ROOT%\models\hf-cache"
set "TORCH_HOME=%ROOT%\models\torch"
set "XDG_CACHE_HOME=%TOOLS%\cache"
set "DENO_DIR=%TOOLS%\cache\deno"
set "DENO_NO_UPDATE_CHECK=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"
if not exist "%ROOT%\data\tmp" mkdir "%ROOT%\data\tmp"
if not exist "%ROOT%\data\logs" mkdir "%ROOT%\data\logs"
set "TEMP=%ROOT%\data\tmp"
set "TMP=%ROOT%\data\tmp"

rem Port und PyTorch-Fassung aus .env lesen (die App liest .env selbst)
set "PORT=8080"
set "TORCH_BACKEND="
if exist "%ROOT%\.env" (
  for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ROOT%\.env") do (
    if /i "%%A"=="PORT" set "PORT=%%B"
    if /i "%%A"=="TORCH_BACKEND" set "TORCH_BACKEND=%%B"
  )
)
for /f "tokens=1" %%P in ("%PORT%") do set "PORT=%%P"
for /f "tokens=1" %%P in ("%TORCH_BACKEND%") do set "TORCH_BACKEND=%%P"

set "COMMAND=%~1"
if "%COMMAND%"=="" set "COMMAND=start"

if /i "%COMMAND%"=="start"        goto cmd_start
if /i "%COMMAND%"=="background"   goto cmd_background
if /i "%COMMAND%"=="open"         goto cmd_open
if /i "%COMMAND%"=="stop"         goto cmd_stop
if /i "%COMMAND%"=="status"       goto cmd_status
if /i "%COMMAND%"=="desktop"      goto cmd_desktop
if /i "%COMMAND%"=="setup"        goto cmd_setup
if /i "%COMMAND%"=="check"        goto cmd_check
if /i "%COMMAND%"=="update-ytdlp" goto cmd_update
if /i "%COMMAND%"=="test"         goto cmd_test
if /i "%COMMAND%"=="help"         goto cmd_help
if /i "%COMMAND%"=="--help"       goto cmd_help
if /i "%COMMAND%"=="-h"           goto cmd_help
echo Unbekannter Befehl: %COMMAND%  ^(Hilfe: start.bat help^)
exit /b 1

rem ============================================================== Befehle

:cmd_start
call :is_running
if not errorlevel 1 (
  echo Die App laeuft bereits im Hintergrund. Oeffne den Browser.
  start "" "http://localhost:%PORT%"
  exit /b 0
)
call :setup || goto failed
echo.
echo Adresse: http://localhost:%PORT%   ^(Beenden: dieses Fenster schliessen oder Strg+C^)
"%PY%" -m karaoke --open
exit /b %errorlevel%

:cmd_background
call :is_running
if not errorlevel 1 (
  echo Die App laeuft bereits.
  exit /b 0
)
call :setup || goto failed
call :start_background || goto failed
exit /b 0

:cmd_open
call :is_running
if errorlevel 1 (
  call :setup || goto failed
  call :start_background || goto failed
)
start "" "http://localhost:%PORT%"
exit /b 0

:cmd_stop
call :is_running
if errorlevel 1 (
  echo Die App laeuft nicht im Hintergrund.
  if exist "%PID_FILE%" del "%PID_FILE%"
  exit /b 0
)
set /p SERVER_PID=<"%PID_FILE%"
rem /T beendet auch ein gerade laufendes Sprachmodell (llama-server)
taskkill /PID %SERVER_PID% /T /F >nul 2>nul
if exist "%PID_FILE%" del "%PID_FILE%"
echo Beendet ^(PID %SERVER_PID%^).
exit /b 0

:cmd_status
call :is_running
if errorlevel 1 (
  echo Die App laeuft nicht im Hintergrund.
) else (
  set /p SERVER_PID=<"%PID_FILE%"
  echo Die App laeuft im Hintergrund ^(PID !SERVER_PID!^): http://localhost:%PORT%
)
exit /b 0

:cmd_desktop
rem Verknuepfung auf dem Desktop: startet die App im Hintergrund und oeffnet den Browser.
powershell -NoProfile -Command ^
  "$desktop = [Environment]::GetFolderPath('Desktop');" ^
  "$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'Karaoke.lnk'));" ^
  "$link.TargetPath = $env:ComSpec;" ^
  "$link.Arguments = '/c \"\"' + $env:ROOT + '\start.bat\" open\"';" ^
  "$link.WorkingDirectory = $env:ROOT;" ^
  "$link.WindowStyle = 7;" ^
  "$link.Description = 'Karaoke starten und im Browser oeffnen';" ^
  "$link.Save();" ^
  "Write-Host ('Angelegt: ' + (Join-Path $desktop 'Karaoke.lnk'))"
if errorlevel 1 goto failed
echo Ein Doppelklick startet Karaoke im Hintergrund und oeffnet http://localhost:%PORT%
echo Beenden: start.bat stop
exit /b 0

:cmd_setup
call :setup || goto failed
echo.
echo Einrichtung abgeschlossen. Start mit start.bat
exit /b 0

:cmd_check
call :setup || goto failed
shift
"%PY%" scripts\check.py %1 %2 %3
exit /b %errorlevel%

:cmd_update
call :ensure_uv || goto failed
call :pick_torch
echo.
echo ==^> Aktualisiere yt-dlp
"%UV%" lock --upgrade-package yt-dlp --upgrade-package yt-dlp-ejs || goto failed
"%UV%" sync --extra %TORCH_EXTRA% || goto failed
"%PY%" -c "import yt_dlp.version as v; print('yt-dlp', v.__version__)"
echo Fertig. Bei laufender App: start.bat stop und neu starten.
exit /b 0

:cmd_test
call :ensure_uv || goto failed
call :sync_env || goto failed
shift
"%PY%" -m pytest %1 %2 %3 %4 %5
exit /b %errorlevel%

:cmd_help
for /f "usebackq tokens=1,* delims= " %%A in (`findstr /b /c:"rem   start.bat" "%~f0"`) do echo   %%B
exit /b 0

:failed
echo.
echo Fehler. Details stehen oben.
exit /b 1

rem ========================================================= Hilfsroutinen

:setup
call :ensure_uv || exit /b 1
call :sync_env || exit /b 1
echo.
echo ==^> Pruefe Modelle und Programme
"%PY%" -m karaoke.setup_models || exit /b 1
exit /b 0

:ensure_uv
if exist "%UV%" exit /b 0
if not exist "%TOOLS%" mkdir "%TOOLS%"
echo.
echo ==^> Lade uv %UV_VERSION% nach .tools\
"%SystemRoot%\System32\curl.exe" -fL --progress-bar -o "%TOOLS%\uv.zip" "https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 (
  echo uv konnte nicht geladen werden.
  exit /b 1
)
set "ACTUAL="
for /f "skip=1 tokens=* delims=" %%H in ('certutil -hashfile "%TOOLS%\uv.zip" SHA256') do if not defined ACTUAL set "ACTUAL=%%H"
set "ACTUAL=%ACTUAL: =%"
if /i not "%ACTUAL%"=="%UV_SHA256%" (
  del "%TOOLS%\uv.zip"
  echo Pruefsumme von uv stimmt nicht ^(erwartet %UV_SHA256%, erhalten %ACTUAL%^).
  exit /b 1
)
"%SystemRoot%\System32\tar.exe" -xf "%TOOLS%\uv.zip" -C "%TOOLS%"
if errorlevel 1 exit /b 1
del "%TOOLS%\uv.zip"
if not exist "%UV%" (
  echo uv wurde nicht korrekt entpackt.
  exit /b 1
)
exit /b 0

:pick_torch
rem Mit NVIDIA-Karte PyTorch mit CUDA (Demucs auf der Grafikkarte), sonst die CPU-Fassung.
rem TORCH_BACKEND=cpu oder cuda in .env legt es fest.
set "TORCH_EXTRA=cpu"
where nvidia-smi >nul 2>nul && set "TORCH_EXTRA=cuda"
if /i "%TORCH_BACKEND%"=="cpu" set "TORCH_EXTRA=cpu"
if /i "%TORCH_BACKEND%"=="cuda" set "TORCH_EXTRA=cuda"
exit /b 0

:sync_env
call :pick_torch
rem Nur synchronisieren, wenn sich etwas geaendert hat. So startet die App auch ohne Internet.
set "STAMP=%VENV%\.karaoke-sync"
set "WANT="
for /f "skip=1 tokens=* delims=" %%H in ('certutil -hashfile "%ROOT%\uv.lock" SHA256 2^>nul') do if not defined WANT set "WANT=%%H"
set "WANT=%WANT: =%-%TORCH_EXTRA%"
set "HAVE="
if exist "%STAMP%" set /p HAVE=<"%STAMP%"
if exist "%PY%" if "%HAVE%"=="%WANT%" exit /b 0
echo.
if "%TORCH_EXTRA%"=="cuda" (
  echo ==^> Installiere Python und Pakete nach .venv\  ^(NVIDIA-Karte erkannt: PyTorch mit CUDA, ca. 2 GB^)
) else (
  echo ==^> Installiere Python und Pakete nach .venv\  ^(beim ersten Mal einige Minuten^)
)
if exist "%ROOT%\uv.lock" (
  "%UV%" sync --frozen --extra %TORCH_EXTRA%
) else (
  "%UV%" sync --extra %TORCH_EXTRA%
)
if errorlevel 1 exit /b 1
>"%STAMP%" echo %WANT%
exit /b 0

:is_running
rem Rueckgabewert 0, wenn die Hintergrund-Instanz laeuft
if not exist "%PID_FILE%" exit /b 1
set /p CHECK_PID=<"%PID_FILE%"
tasklist /FI "PID eq %CHECK_PID%" /NH 2>nul | findstr /r /c:" %CHECK_PID% " >nul
exit /b %errorlevel%

:start_background
echo.
echo ==^> Starte im Hintergrund
if exist "%PID_FILE%" del "%PID_FILE%"
rem pythonw.exe hat kein Fenster; Ausgaben gehen ins Protokoll. Gestartet wird ueber
rem Start-Process: Anders als "start" gibt es dem neuen Prozess keine offenen Leitungen der
rem Konsole mit. Sonst wuerde ein Aufrufer, der die Ausgabe mitliest, ewig warten.
powershell -NoProfile -Command "Start-Process -FilePath $env:PYW -WorkingDirectory $env:ROOT -WindowStyle Hidden -ArgumentList ('-m karaoke --log-file \"{0}\" --pid-file \"{1}\"' -f $env:LOG_FILE, $env:PID_FILE)"
if errorlevel 1 exit /b 1
set /a TRIES=0
:wait_loop
"%SystemRoot%\System32\curl.exe" -fs -o nul "http://127.0.0.1:%PORT%/api/status" 2>nul
if not errorlevel 1 (
  echo Die App laeuft: http://localhost:%PORT%   Protokoll: data\logs\server.log
  exit /b 0
)
set /a TRIES+=1
if %TRIES% geq 90 (
  echo Die App ist nicht gestartet. Siehe data\logs\server.log
  exit /b 1
)
rem eine Sekunde warten (ping statt timeout: funktioniert auch ohne Konsole)
ping -n 2 127.0.0.1 >nul
goto wait_loop
