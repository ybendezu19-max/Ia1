FROM python:3.12-slim

WORKDIR /app

# Primero las dependencias, para aprovechar la caché
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY servicio/ ./servicio/

ENV MODELO_DIR=/app/servicio/artefactos
ENV MODELO_VERSION=v2

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "servicio.servicio:app", "--host", "0.0.0.0", "--port", "8000"]
