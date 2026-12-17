"""Autoverificador del contrato (versión estudiante) del proyecto final de IA II. Úsalo con el CSV PÚBLICO: la métrica que imprime NO es la nota (la nota se mide con datos que tú no tienes).
Uso:  python autoverificar_contrato.py --url http://127.0.0.1:8000 --datos demanda_sectorA_2021_2025.csv
Contrato esperado:
  GET  /salud                -> 200
  POST /predecir             {fecha, historial[28], temp_c, lluvia_mm>=0, feriado 0|1} -> {demanda_m3, modelo}
  POST /predecir_lote        {casos:[...1..256]} -> {n, resultados:[{demanda_m3, modelo}]}"""
import argparse, json, time, math, sys
import numpy as np, pandas as pd, httpx
def caso(df, i):
    return {"fecha": df.index[i].strftime("%Y-%m-%d"), "historial": [float(v) for v in df.demanda_m3.values[i-28:i]],
            "temp_c": float(df.temp_c.values[i]), "lluvia_mm": float(df.lluvia_mm.values[i]), "feriado": int(df.feriado.values[i])}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--datos", required=True); ap.add_argument("--json")
    a = ap.parse_args(); url = a.url.rstrip("/")
    df = pd.read_csv(a.datos, parse_dates=["fecha"]).set_index("fecha")
    df["demanda_m3"] = df.demanda_m3.interpolate(limit_direction="both")      # (solo afecta al CSV público, que trae huecos)
    df = df.tail(118)                                                          # 28 días de contexto + 90 casos
    idx = [i for i in range(28, len(df))]                      # 90 casos (2026-02-01 .. 2026-05-01)
    casos = [caso(df, i) for i in idx]; y = df.demanda_m3.values[idx]
    cli = httpx.Client(timeout=20); chk = []
    def anota(n, ok, d=""): chk.append({"comprobación": n, "ok": bool(ok), "detalle": d})
    def intenta(n, f):
        try: ok, d = f(); anota(n, ok, d)
        except Exception as e: anota(n, False, f"{type(e).__name__}: {str(e)[:70]}")
    ej = casos[0]
    intenta("GET /salud → 200", lambda: (cli.get(url + "/salud").status_code == 200, ""))
    def v():
        r = cli.post(url + "/predecir", json=ej); j = r.json(); x = j.get("demanda_m3")
        return r.status_code == 200 and isinstance(x, (int, float)) and math.isfinite(x) and x > 0 and "modelo" in j, f"código {r.status_code}"
    intenta("POST /predecir válido → 200 con demanda_m3 y modelo", v)
    intenta("POST cuerpo vacío → 422", lambda: (cli.post(url + "/predecir", json={}).status_code == 422, ""))
    intenta("historial de 27 valores → 422", lambda: (cli.post(url + "/predecir", json={**ej, "historial": ej["historial"][:27]}).status_code == 422, ""))
    intenta("fecha imposible → 422", lambda: (cli.post(url + "/predecir", json={**ej, "fecha": "2026-13-45"}).status_code == 422, ""))
    intenta("lluvia negativa → 422", lambda: (cli.post(url + "/predecir", json={**ej, "lluvia_mm": -5}).status_code == 422, ""))
    intenta("feriado = 7 → 422", lambda: (cli.post(url + "/predecir", json={**ej, "feriado": 7}).status_code == 422, ""))
    intenta("ruta inexistente → 404", lambda: (cli.get(url + "/no-existe").status_code == 404, ""))
    intenta("GET /predecir → 405", lambda: (cli.get(url + "/predecir").status_code == 405, ""))
    intenta("GET /openapi.json → 200", lambda: (cli.get(url + "/openapi.json").status_code == 200, ""))
    intenta("lote vacío → 422", lambda: (cli.post(url + "/predecir_lote", json={"casos": []}).status_code == 422, ""))
    intenta("lote de 257 casos → 422", lambda: (cli.post(url + "/predecir_lote", json={"casos": [ej] * 257}).status_code == 422, ""))
    def p95():
        for _ in range(5): cli.post(url + "/predecir", json=ej)
        L = []
        for _ in range(30):
            t = time.perf_counter(); cli.post(url + "/predecir", json=ej); L.append((time.perf_counter() - t) * 1000)
        q = float(np.percentile(L, 95)); return q < 500, f"p95 = {q:.0f} ms"
    intenta("p95 < 500 ms (30 peticiones)", p95)
    pred = None
    def lote():
        nonlocal pred
        r = cli.post(url + "/predecir_lote", json={"casos": casos}); j = r.json()
        pred = np.array([x["demanda_m3"] for x in j["resultados"]], dtype=float)
        return r.status_code == 200 and j["n"] == len(casos) == len(pred) and np.isfinite(pred).all(), f"código {r.status_code}"
    intenta("POST /predecir_lote con 90 casos → 200 y n coincide", lote)
    def cons():
        d = []
        for k in (0, 40, 89):
            d.append(abs(cli.post(url + "/predecir", json=casos[k]).json()["demanda_m3"] - pred[k]))
        return max(d) <= 1.0, f"dif. máx. {max(d):.3f} m³"
    if pred is not None: intenta("lote consistente con /predecir (≤ 1 m³)", cons)
    res = {"comprobaciones_ok": int(sum(c["ok"] for c in chk)), "comprobaciones_total": len(chk), "detalle": chk}
    base_pers = df.demanda_m3.values[[i - 1 for i in idx]]; base_s7 = df.demanda_m3.values[[i - 7 for i in idx]]
    rm = lambda p: float(np.sqrt(np.mean((y - p) ** 2))); ma = lambda p: float(np.mean(np.abs(y - p)))
    res["linea_base"] = {"persistencia": {"RMSE": rm(base_pers), "MAE": ma(base_pers)}, "estacional_7d": {"RMSE": rm(base_s7), "MAE": ma(base_s7)}}
    if pred is not None:
        res["grupo"] = {"RMSE": rm(pred), "MAE": ma(pred), "MAPE_%": float(np.mean(np.abs(y - pred) / y) * 100)}
        mejor = min(res["linea_base"]["persistencia"]["RMSE"], res["linea_base"]["estacional_7d"]["RMSE"])
        res["razon_RMSE_vs_mejor_linea_base"] = res["grupo"]["RMSE"] / mejor
    print(pd.DataFrame(chk).assign(ok=lambda d: d.ok.map({True: "✔", False: "✘"})).to_string(index=False))
    print(f"\nComprobaciones superadas: {res['comprobaciones_ok']}/{res['comprobaciones_total']}")
    print("Línea base (persistencia):", {k: round(v, 1) for k, v in res["linea_base"]["persistencia"].items()}, "| estacional 7 d:", {k: round(v, 1) for k, v in res["linea_base"]["estacional_7d"].items()})
    if pred is not None: print("GRUPO:", {k: round(v, 3) for k, v in res["grupo"].items()}, "| RMSE / mejor línea base =", round(res["razon_RMSE_vs_mejor_linea_base"], 3))
    if a.json: json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False)
if __name__ == "__main__": main()
