"""Evalúa la selección congelada en el conjunto de prueba (reserva) de 1.536 lotes."""
from hashlib import sha256
import json
import platform

import torch
import matplotlib

from ajustar import BASE, EVIDENCIAS, Configuracion, entrenar, estimar_mlp
from diagnosticos import bootstrap, calidad, dependencia, descripcion, detalle_lotes, grupos, residuo, techo
from evaluar import keras
from datos_evaluacion import (
    LIMITE, comparar_bloques, crear_ridge, importancia, leer, limpiar, metricas, preparar,
)
import numpy as np
import sklearn
from graficos import eda
from graficos_evaluacion import aprendizaje, confusion, diagnostico, distribuciones, esquema, interpretacion, ranking
from seleccionar import csv_salida, json_atomico


def contrastar(fila, registro):
    for m in ("VP", "AP", "MAE_cP", "epoca_usada"):
        if not np.isclose(fila[m], registro[m], rtol=1e-6, atol=1e-8):
            raise ValueError(f"Selección incongruente en {m}: {fila[m]} vs. {registro[m]}")


def guardar_historial(nombre, historial):
    csv_salida(f"curva_{nombre}", [
        {"epoca": i + 1, **{clave: valores[i] for clave, valores in historial.items()}}
        for i in range(len(historial["loss"]))
    ])


def main():
    ficha = (EVIDENCIAS / "seleccion.json").read_bytes()
    ajuste = json.loads(ficha)
    assert len(ajuste["ensayos"]) == 150 and len(ajuste["tabla_validacion"]) == 30
    selec = Configuracion(**ajuste["seleccionada"])
    semilla = ajuste["semilla_final"]
    entradas = preparar(ajuste["imputacion"])
    x_e, y_e, x_v, y_v, imputa, escala = entradas
    centro, desv = float(y_e.mean()), float(y_e.std())
    _, ids_e, crudo_e, _ = leer("entrenamiento")
    _, ids_v, crudo_v, _ = leer("validacion")
    fila_base, base, curvas_base = entrenar(BASE, semilla, entradas)
    fila_final, final, curvas_final = entrenar(selec, semilla, entradas)
    for fila in (fila_base, fila_final):
        registro = next(f for f in ajuste["ensayos"] if f["semilla"] == semilla
                        and f["configuracion"] == fila["configuracion"])
        contrastar(fila, registro)
    ridge = crear_ridge(ajuste["alfa"], entradas)
    aportes_ridge_val = importancia(x_v, y_v, ridge)

    # Hasta este punto no se consulta la reserva y todos los modelos están fijados.
    lotes, ids_r, crudo_r, yr = leer("reserva_52024")
    assert len(yr) == 1536 and ids_r.isdisjoint(ids_e | ids_v)
    assert all(ident.startswith("MAL-52024-") for ident in ids_r)
    xr = limpiar(crudo_r)

    def pred_final(x):
        return estimar_mlp(final, x, imputa, escala, centro, desv)

    predicciones = {"MLP final": pred_final(xr), "Ridge cuadrático": ridge(xr),
                    "MLP base": estimar_mlp(base, xr, imputa, escala, centro, desv)}
    puntajes = {**predicciones, "Orden de llegada": -np.arange(len(yr))}
    resultados = [{"modelo": n, **metricas(yr, v, n in predicciones)} for n, v in puntajes.items()]
    bloques = comparar_bloques(yr, puntajes)
    intervalos = [bootstrap(bloques, "MLP final", otro) for otro in ("Ridge cuadrático", "MLP base")]
    p10, p90 = map(float, np.nanquantile(x_e[:, 5], [0.1, 0.9]))
    analisis_grupos = grupos(xr, yr, {k: predicciones[k] for k in ("MLP final", "Ridge cuadrático")}, (p10, p90))
    analisis_residuos = [{"modelo": n, **residuo(yr, v)} for n, v in predicciones.items()]
    aportes = importancia(xr, yr, pred_final)
    pdp = dependencia(x_e, xr, pred_final)
    particiones = (("Entrenamiento", 52021, crudo_e, x_e, y_e),
                   ("Validación", 52022, crudo_v, x_v, y_v),
                   ("Reserva", 52024, crudo_r, xr, yr))
    muestras = [{"nombre": n, "semilla": s, "lotes": len(y), "altos": int((y >= LIMITE).sum()),
                 "proporcion_altos": float((y >= LIMITE).mean())} for n, s, _, _, y in particiones]
    auditoria = [f for n, _, crudo, limpio, y in particiones for f in calidad(crudo, limpio, y, n)]
    tabla_eda = descripcion(crudo_e, x_e, y_e)
    graficos_eda = eda(EVIDENCIAS, x_e, y_e, tuple(f["variable"] for f in tabla_eda[:-1]), LIMITE)
    matriz = np.column_stack((x_e, y_e))
    correlaciones = []
    for j, fila in enumerate(tabla_eda[:-1]):
        validos = np.isfinite(matriz[:, j])
        correlaciones.append({"variable": fila["variable"], "pares": int(validos.sum()),
                              "r": float(np.corrcoef(matriz[validos, j], y_e[validos])[0, 1])})
    con_temp = np.isfinite(x_e[:, 5])
    a, b, _ = np.polyfit(x_e[con_temp, 5], y_e[con_temp], 2)
    arquitectura = [{"capa": capa.name, "tipo": type(capa).__name__,
                     "salida": int(capa.output.shape[-1]), "parametros": capa.count_params()}
                    for capa in final.layers]
    brechas = []
    for fila, curva in ((fila_base, curvas_base), (fila_final, curvas_final)):
        i = fila["epoca_usada"] - 1
        brechas.append({"configuracion": fila["configuracion"], "epoca": i + 1,
                        "MSE_ent": curva["mse_datos"][i], "MSE_val": curva["val_mse_datos"][i]})
    esquema(EVIDENCIAS, selec)
    distribuciones(EVIDENCIAS, x_e)
    aprendizaje(EVIDENCIAS, {"MLP base": (curvas_base, fila_base["epoca_usada"]),
                             "MLP final": (curvas_final, fila_final["epoca_usada"])})
    ranking(EVIDENCIAS, yr, predicciones)
    confusion(EVIDENCIAS, resultados)
    diagnostico(EVIDENCIAS, yr, predicciones)
    interpretacion(EVIDENCIAS, aportes, pdp)
    resumen = {
        "seleccion_sha256": sha256(ficha.replace(b"\r\n", b"\n")).hexdigest(), "muestras": muestras, "auditoria": auditoria,
        "eda": tabla_eda, "correlaciones": correlaciones, "graficos_eda": graficos_eda,
        "r_humedad_germinacion": float(np.corrcoef(x_e[np.isfinite(x_e[:, 1]), 1],
                                                  x_e[np.isfinite(x_e[:, 1]), 4])[0, 1]),
        "vertice_termico": float(-b / (2 * a)), "arquitectura": arquitectura,
        "parametros_entrenables": int(sum(np.prod(w.shape) for w in final.trainable_weights)),
        "validacion_fija": [fila_base, fila_final], "brechas": brechas, "resultados": resultados,
        "maximo_aciertos": techo(bloques), "intervalos": intervalos,
        "subgrupos": analisis_grupos, "temperatura_P10_P90": [p10, p90],
        "residuos": analisis_residuos, "importancia": aportes, "pdp": pdp,
        "versiones": {"python": platform.python_version(), "keras": keras.__version__,
                      "backend": keras.backend.backend(), "torch": torch.__version__,
                      "numpy": np.__version__, "sklearn": sklearn.__version__,
                      "matplotlib": matplotlib.__version__},
    }
    tablas = {"muestras": muestras, "calidad": auditoria, "eda": tabla_eda,
              "correlaciones": correlaciones, "capas": arquitectura,
              "reserva_metricas": resultados, "bloques": bloques, "bootstrap": intervalos,
              "subgrupos": analisis_grupos, "residuos": analisis_residuos,
              "importancia": aportes, "ridge_importancia_validacion": aportes_ridge_val,
              "dependencia": pdp, "brechas": brechas,
              "lotes_reserva": detalle_lotes(lotes, yr, puntajes)}
    for nombre, filas in tablas.items():
        csv_salida(nombre, filas)
    guardar_historial("base", curvas_base)
    guardar_historial("final", curvas_final)
    json_atomico(EVIDENCIAS / "resultado.json", resumen)
    print("Prueba final:", [(f["modelo"], f["VP"]) for f in resultados], flush=True)


if __name__ == "__main__":
    main()
