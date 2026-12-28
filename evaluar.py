"""Comparación preliminar de cuatro redes densas y Ridge (semilla de prueba 52023)."""
import csv
import json
import os
from time import perf_counter

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import keras
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from datos_evaluacion import (
    BLOQUE, FECHA, LIMITE, LOTE, NOMBRES, OBJETIVO, SALIDA, SEMILLA, VARIABLES,
    comparar_bloques, importancia, leer, limpiar, metricas, priorizar, resumen_eda,
)
from graficos import graficar

CONFIGURACIONES = (
    ("MLP base", 0.001, 0.0, 0),
    ("MLP parada", 0.001, 0.0, 12),
    ("MLP L2", 0.001, 0.003, 12),
    ("MLP L2 tasa baja", 0.0005, 0.003, 12),
)


def guardar_csv(nombre, filas):
    with (SALIDA / f"{nombre}.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def entrenar_mlps(x, y, xv, yv):
    media, escala = float(y.mean()), float(y.std())
    resultados, modelos, historia = [], {}, {}
    for nombre, tasa, l2, paciencia in CONFIGURACIONES:
        keras.utils.set_random_seed(SEMILLA)
        regularizador = keras.regularizers.L2(l2) if l2 else None
        modelo = keras.Sequential([
            keras.Input(shape=(len(VARIABLES),)),
            keras.layers.Dense(32, activation="relu", kernel_regularizer=regularizador),
            keras.layers.Dense(16, activation="relu", kernel_regularizer=regularizador),
            keras.layers.Dense(1),
        ])
        modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=tasa), loss="mse",
                       metrics=[keras.metrics.MeanSquaredError(name="mse_datos")])
        callbacks = [keras.callbacks.EarlyStopping(
            monitor="val_mse_datos", patience=paciencia, restore_best_weights=True,
        )] if paciencia else []
        t0 = perf_counter()
        historial = modelo.fit(
            x, (y - media) / escala, validation_data=(xv, (yv - media) / escala),
            epochs=80, batch_size=64, callbacks=callbacks, verbose=0,
        ).history
        segundos = perf_counter() - t0
        epocas = len(historial["loss"])
        epoca_usada = int(np.argmin(historial["val_mse_datos"])) + 1 if callbacks else epocas
        pred = modelo.predict(xv, batch_size=256, verbose=0).ravel() * escala + media
        resultados.append({
            "modelo": nombre, "tasa": tasa, "l2": l2, "paciencia": paciencia,
            "parametros": modelo.count_params(), "epocas": epocas, "epoca_usada": epoca_usada,
            "segundos": segundos, **metricas(yv, pred),
        })
        print(f"{nombre}: {epocas} épocas, VP validación {resultados[-1]['VP']}", flush=True)
        modelos[nombre], historia[nombre] = modelo, historial
    resultados.sort(key=lambda fila: (-fila["VP"], -fila["AP"], fila["MAE_cP"]))
    return resultados, modelos, historia, media, escala


def diferencia_pareada(bloques):
    delta = np.array([b["MLP seleccionada"] - b["Ridge cuadrático"] for b in bloques])
    rng = np.random.default_rng(SEMILLA)
    replicas = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    inferior, superior = np.percentile(replicas, [2.5, 97.5])
    return {"total": int(delta.sum()), "media": float(delta.mean()),
            "ic_inf": float(inferior), "ic_sup": float(superior),
            "victorias": int((delta > 0).sum()), "empates": int((delta == 0).sum()),
            "derrotas": int((delta < 0).sum())}


def main():
    SALIDA.mkdir(exist_ok=True)
    _, ids_e, xe_crudo, ye = leer("entrenamiento")
    _, ids_v, xv_crudo, yv = leer("validacion")
    assert ids_e.isdisjoint(ids_v)
    xe, xv = limpiar(xe_crudo), limpiar(xv_crudo)
    imputador = SimpleImputer(strategy="mean").fit(xe)
    escalador = StandardScaler().fit(imputador.transform(xe))

    def transformar(x):
        return escalador.transform(imputador.transform(x)).astype("float32")

    # Formulación de Libre (U3M4): temperatura normalizada y su cuadrado,
    # con una segunda estandarización antes de aplicar Ridge con alfa 10.
    def base_ridge(x):
        z = escalador.transform(imputador.transform(x))
        return np.column_stack((z, z[:, 5] ** 2))

    escala_ridge = StandardScaler().fit(base_ridge(xe))
    ridge = Ridge(alpha=10).fit(escala_ridge.transform(base_ridge(xe)), ye)

    def puntuar_ridge(x):
        return ridge.predict(escala_ridge.transform(base_ridge(x)))

    validacion, modelos, historias, media, escala = entrenar_mlps(transformar(xe), ye, transformar(xv), yv)
    elegido = validacion[0]["modelo"]
    ridge_val = metricas(yv, puntuar_ridge(xv))
    # La prueba se abre con las configuraciones ya fijadas.
    filas_p, ids_p, xp_crudo, yp = leer("prueba")
    assert ids_p.isdisjoint(ids_e | ids_v)
    xp = limpiar(xp_crudo)

    def puntuar_mlp(x, nombre=elegido):
        return modelos[nombre].predict(transformar(x), batch_size=256, verbose=0).ravel() * escala + media

    puntajes = {"MLP seleccionada": puntuar_mlp(xp), "Ridge cuadrático": puntuar_ridge(xp),
                "Orden de llegada": -np.arange(len(yp))}
    if elegido != "MLP base":
        puntajes["MLP base"] = puntuar_mlp(xp, "MLP base")
    prueba = [{"modelo": n, **metricas(yp, v, n != "Orden de llegada")} for n, v in puntajes.items()]
    bloques = comparar_bloques(yp, puntajes)
    aportes = importancia(xp, yp, puntuar_mlp)
    resumen = resumen_eda(xe_crudo, xe, ye)
    graf = graficar(SALIDA, xe, ye, NOMBRES, historias, elegido, yp, puntajes, aportes, LIMITE)
    prioridades = {n: priorizar(v) for n, v in puntajes.items()}
    detalle = [{
        LOTE: fila[LOTE], FECHA: fila[FECHA], OBJETIVO: yp[i], "alto": int(yp[i] >= LIMITE),
        "bloque": i // BLOQUE + 1,
        **{f"prioridad_{n}": int(v[i]) for n, v in prioridades.items()},
        **{f"estimado_cP_{n}": v[i] for n, v in puntajes.items() if n != "Orden de llegada"},
    } for i, fila in enumerate(filas_p)]
    for nombre, filas in (("eda", resumen), ("validacion", validacion), ("prueba", prueba),
                          ("bloques", bloques), ("importancia", aportes), ("resultados_por_lote", detalle)):
        guardar_csv(nombre, filas)
    for idx, (nombre, historial) in enumerate(historias.items(), 1):
        guardar_csv(f"entrenamiento_{idx}", [
            {"modelo": nombre, "epoca": n + 1, **{k: v[n] for k, v in historial.items()}}
            for n in range(len(historial["loss"]))
        ])
    (SALIDA / "resumen.json").write_text(json.dumps({
        "seleccionada": elegido, "particiones": {
            n: {"n": len(y), "altos": int((y >= LIMITE).sum())}
            for n, y in (("entrenamiento", ye), ("validacion", yv), ("prueba", yp))
        },
        "val_ridge": ridge_val, "validacion": validacion, "prueba": prueba, "eda": resumen,
        "importancia": aportes, "graficos": graf, "delta_vs_ridge": diferencia_pareada(bloques),
        "versiones": {"keras": keras.__version__, "backend": keras.backend.backend(),
                      "numpy": np.__version__, "sklearn": sklearn.__version__},
    }, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Configuración seleccionada: {elegido}. Evidencias: {SALIDA}", flush=True)


if __name__ == "__main__":
    main()

