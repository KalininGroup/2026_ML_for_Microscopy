# Cierra solo los procesos de este proyecto: agente, simuladores y navegador sin ventana
Get-CimInstance Win32_Process | ? { $_.ProcessId -ne $PID -and $_.Name -match '^(python|node|chrome-headless-shell)\.exe$' -and $_.CommandLine -like '*hackathon-3.12*' } | % { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
