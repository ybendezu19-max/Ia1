"""API de pronóstico de demanda de agua (Sector B, Chilca)."""
import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from torch import nn

# Parámetros leídos de variables de entorno
VERSION = os.getenv("MODELO_VERSION", "v1")
RUTA = Path(os.getenv("MODELO_DIR", str(Path(__file__).parent / "artefactos"))) / VERSION


def verificar_huellas(ruta: Path) -> None:
    """Se ejecuta ANTES de cargar nada: un .pkl alterado puede ejecutar código."""
    huellas = json.loads((ruta / "sha256.json").read_text())
    for nombre in ("modelo.pt", "escaladores.pkl", "config.json"):
        real = hashlib.sha256((ruta / nombre).read_bytes()).hexdigest()
        if real != huellas[nombre]:
            raise RuntimeError(f"Huella SHA-256 incorrecta: {nombre}")


class Red(nn.Module):
    """Misma estructura que LSTMModel / GRUModel del cuaderno."""
    def __init__(self, tipo: str, hidden: int, extra: int):
        super().__init__()
        self.tipo = tipo.lower()
        clase = {"lstm": nn.LSTM, "gru": nn.GRU}[self.tipo]
        setattr(self, self.tipo, clase(1, hidden, num_layers=1, batch_first=True))
        self.fc = nn.Sequential(nn.Linear(hidden + extra, 32), nn.ReLU(),
                                nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, historial, extras):
        salida, _ = getattr(self, self.tipo)(historial)
        return self.fc(torch.cat([salida[:, -1, :], extras], dim=1))


# Carga única, al arrancar
verificar_huellas(RUTA)
CONFIG = json.loads((RUTA / "config.json").read_text())
ESCALA = joblib.load(RUTA / "escaladores.pkl")
MODELO = Red(CONFIG["arquitectura"], CONFIG["hidden_size"], CONFIG["extra_dim"])
MODELO.load_state_dict(torch.load(RUTA / "modelo.pt", map_location="cpu", weights_only=True))
MODELO.eval()
INICIO = date.fromisoformat(CONFIG["fecha_inicio"])

Demanda = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Caso(BaseModel):
    fecha: date
    historial: list[Demanda] = Field(min_length=28, max_length=28)
    temp_c: float = Field(allow_inf_nan=False)
    lluvia_mm: float = Field(ge=0, allow_inf_nan=False)
    feriado: Literal[0, 1]


class Lote(BaseModel):
    casos: list[Caso] = Field(min_length=1, max_length=256)


def extras(c: Caso) -> list[float]:
    """Las 9 variables del cuaderno, en el mismo orden."""
    semana = 2 * np.pi * c.fecha.weekday() / 7
    bisiesto = date(c.fecha.year, 12, 31).timetuple().tm_yday
    anio = 2 * np.pi * (c.fecha.timetuple().tm_yday - 1) / bisiesto
    return [c.temp_c, c.lluvia_mm, c.feriado, np.sin(semana), np.cos(semana),
            np.sin(anio), np.cos(anio), (c.fecha - INICIO).days, int(c.lluvia_mm > 0)]


def pronosticar(casos: list[Caso]) -> list[float]:
    h = np.array([c.historial for c in casos], dtype=float)
    h = ESCALA["historial"].transform(h.reshape(-1, 1)).reshape(h.shape)
    x = ESCALA["extra"].transform(np.array([extras(c) for c in casos], dtype=float))
    with torch.no_grad():
        y = MODELO(torch.tensor(h, dtype=torch.float32).unsqueeze(-1),
                   torch.tensor(x, dtype=torch.float32)).numpy()
    return [float(v) for v in ESCALA["objetivo"].inverse_transform(y).ravel()]


app = FastAPI(title="Pronóstico de demanda de agua - Sector B")
ORIGENES = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173,http://127.0.0.1:5173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENES,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": VERSION}


@app.post("/predecir")
def predecir(caso: Caso):
    return {"demanda_m3": pronosticar([caso])[0], "modelo": VERSION}


@app.post("/predecir_lote")
def predecir_lote(lote: Lote):
    valores = pronosticar(lote.casos)
    return {"n": len(valores),
            "resultados": [{"demanda_m3": v, "modelo": VERSION} for v in valores]}
