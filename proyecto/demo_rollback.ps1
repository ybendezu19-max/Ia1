# Demostracion: produccion = v2 (GRU). Rollback = v1 (LSTM), solo como respaldo.
function Desplegar($v) {
    docker rm -f agua 2>$null | Out-Null
    docker run -d --name agua -p 8000:8000 -e MODELO_VERSION=$v agua:v2 | Out-Null
    Start-Sleep -Seconds 15
    curl.exe -s http://127.0.0.1:8000/salud
    ""
}
"--- 1. Produccion actual: v2";         Desplegar v2
"--- 2. Rollback de emergencia a v1";   Desplegar v1
"--- 3. Restaurar produccion a v2";     Desplegar v2
