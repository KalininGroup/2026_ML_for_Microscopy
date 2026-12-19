@echo off
setlocal
cd /d "%~dp0"
where node >nul 2>&1
if errorlevel 1 goto nodeerror
node -e "process.exit([24,26].includes(Number(process.versions.node.split('.')[0])) ? 0 : 1)"
if errorlevel 1 goto nodeerror
if not exist ".env" copy /y ".env.example" ".env" >nul
node --input-type=module -e "import 'sharp';import 'fflate';import '@neondatabase/serverless';" >nul 2>&1
if not errorlevel 1 goto demo
echo Instalando dependencias. Se necesita Internet.
call npm.cmd ci
if errorlevel 1 goto error
:demo
call npm.cmd run demo
if errorlevel 1 goto error
start "" "%CD%\outputs\demo"
echo Listo. Para configurar Neon y Gemini lee DEPLOY.md
pause
exit /b 0
:nodeerror
echo Instala Node.js 24 o 26 de 64 bits desde https://nodejs.org/ y vuelve a abrir este archivo.
pause
exit /b 1
:error
echo No se pudo terminar la demo. Revisa los mensajes y el README.md de la raíz.
pause
exit /b 1
