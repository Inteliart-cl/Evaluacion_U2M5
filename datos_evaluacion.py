"""Carga, preprocesamiento y evaluación reproducible por bloques."""

import csv
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score, confusion_matrix, mean_absolute_error, mean_squared_error,
    r2_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "evidencias_preliminares"
LOTE, FECHA, OBJETIVO = "id_lote_malta", "fecha_fin_germinacion", "viscosidad_ensayo_cP"
VARIABLES = (
    "duracion_remojo_h", "humedad_fin_remojo_pct", "oxigeno_disuelto_remojo_humedo_mg_l",
    "co2_extraccion_remojo_seco_pct_vol", "duracion_germinacion_h", "temp_media_lecho_c",
    "dispersion_termica_lecho_c",
)
NOMBRES = ("Remojo (h)", "Humedad (%)", "O₂ (mg/L)", "CO₂ (% v/v)",
           "Germinación (h)", "Temp. lecho (°C)", "Dispersión (°C)")
BLOQUE, CUPO, LIMITE, SEMILLA = 48, 12, 1.60, 2026


def leer(nombre):
    with (RAIZ / "datos" / f"{nombre}.csv").open(encoding="utf-8", newline="") as archivo:
        filas = sorted(csv.DictReader(archivo), key=lambda fila: (fila[FECHA], fila[LOTE]))
    ids = {fila[LOTE] for fila in filas}
    assert len(ids) == len(filas) and len(filas) % BLOQUE == 0
    x = np.array([[float(fila[v]) if fila[v] else np.nan for v in VARIABLES] for fila in filas])
    y = np.array([float(fila[OBJETIVO]) for fila in filas])
    assert np.isfinite(y).all() and len(np.unique(y >= LIMITE)) == 2
    return filas, ids, x, y


def limpiar(x):
    limpio = x.copy()
    limpio[(limpio[:, 1] < 0) | (limpio[:, 1] > 100), 1] = np.nan
    return limpio


def priorizar(puntajes):
    # Orden estable: los empates se resuelven por fecha y luego por ID.
    orden = np.argsort(-puntajes.reshape(-1, BLOQUE), axis=1, kind="stable")
    prioridad = np.zeros_like(orden, dtype=bool)
    np.put_along_axis(prioridad, orden[:, :CUPO], True, axis=1)
    return prioridad.ravel()


def metricas(y, estimado, viscosidad=True):
    alto = y >= LIMITE
    prioridad = priorizar(estimado)
    vn, fp, fn, vp = map(int, confusion_matrix(alto, prioridad, labels=[False, True]).ravel())
    return {
        "n": len(y), "altos": int(alto.sum()), "cupos": int(prioridad.sum()),
        "VP": vp, "FP": fp, "FN": fn, "VN": vn,
        "precision": vp / (vp + fp), "sensibilidad": vp / (vp + fn),
        "especificidad": vn / (vn + fp),
        "AP": average_precision_score(alto, estimado) if viscosidad else None,
        "AUC_ROC": roc_auc_score(alto, estimado) if viscosidad else None,
        "MAE_cP": mean_absolute_error(y, estimado) if viscosidad else None,
        "RMSE_cP": float(np.sqrt(mean_squared_error(y, estimado))) if viscosidad else None,
        "R2": r2_score(y, estimado) if viscosidad else None,
    }


def resumen_eda(crudo, x, y):
    resumen = []
    for i, (titulo, valores) in enumerate(zip((*NOMBRES, "Viscosidad (cP)"), np.column_stack((x, y)).T)):
        validos = valores[np.isfinite(valores)]
        q1, mediana, q3 = np.percentile(validos, [25, 50, 75])
        rango = q3 - q1
        faltantes = int(np.isnan(crudo[:, i]).sum()) if i < len(VARIABLES) else 0
        resumen.append({
            "variable": titulo, "validos": len(validos), "faltantes": faltantes,
            "invalidos": int(np.isnan(valores).sum()) - faltantes, "media": float(validos.mean()),
            "desv_est": float(validos.std(ddof=1)), "min": float(validos.min()), "Q1": float(q1),
            "mediana": float(mediana), "Q3": float(q3), "max": float(validos.max()),
            "atipicos": int(((validos < q1 - 1.5 * rango) | (validos > q3 + 1.5 * rango)).sum()),
        })
    return resumen


def comparar_bloques(y, puntajes):
    alto = y >= LIMITE
    aciertos = {
        nombre: (alto & priorizar(valores)).reshape(-1, BLOQUE).sum(axis=1)
        for nombre, valores in puntajes.items()
    }
    return [{"bloque": i + 1, "altos": int(a), **{n: int(v[i]) for n, v in aciertos.items()}}
            for i, a in enumerate(alto.reshape(-1, BLOQUE).sum(axis=1))]


def importancia(x, y, estimar):
    rng = np.random.default_rng(SEMILLA)
    referencia = average_precision_score(y >= LIMITE, estimar(x))
    salida = []
    for i, nombre in enumerate(NOMBRES):
        caidas = []
        for _ in range(20):
            alterado = x.copy()
            alterado[:, i] = rng.permutation(alterado[:, i])
            caidas.append(referencia - average_precision_score(y >= LIMITE, estimar(alterado)))
        salida.append({"variable": nombre, "caida_AP": float(np.mean(caidas)),
                       "desv_est": float(np.std(caidas, ddof=1))})
    return sorted(salida, key=lambda fila: -fila["caida_AP"])


def preparar(imputacion):
    _, ids_e, x_e, y_e = leer("entrenamiento")
    _, ids_v, x_v, y_v = leer("validacion")
    assert ids_e.isdisjoint(ids_v)
    x_e, x_v = limpiar(x_e), limpiar(x_v)
    imputa = SimpleImputer(strategy=imputacion).fit(x_e)
    escala = StandardScaler().fit(imputa.transform(x_e))
    return x_e, y_e, x_v, y_v, imputa, escala


def crear_ridge(alfa, datos):
    x_e, y_e, _, _, imputa, escala = datos

    def ampliar(x):
        z = escala.transform(imputa.transform(x))
        return np.column_stack((z, z[:, 5] ** 2))

    escalador_ampliado = StandardScaler().fit(ampliar(x_e))
    modelo = Ridge(alpha=alfa).fit(escalador_ampliado.transform(ampliar(x_e)), y_e)
    return lambda x: modelo.predict(escalador_ampliado.transform(ampliar(x)))
