# Probar en Windows (PowerShell, dentro de la carpeta del proyecto)

    docker build -t agua:v1 .
    docker run -d --name agua -p 8000:8000 agua:v1

Abrir http://127.0.0.1:8000/salud

## Verificador (requiere Python en la laptop)

    pip install numpy pandas httpx
    python autoverificar_contrato.py --url http://127.0.0.1:8000 --datos demanda_sectorB_2021_2025.csv

## Ver registro y detener

    docker logs agua
    docker rm -f agua
