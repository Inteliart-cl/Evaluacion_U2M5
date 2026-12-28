"""Selecciona configuraciones en validación. Este módulo no abre el archivo de prueba."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from random import Random
from time import perf_counter

import numpy as np

from evaluar import keras
from datos_evaluacion import RAIZ, crear_ridge, metricas, preparar

EVIDENCIAS = RAIZ / "evidencias_finales"
SEMILLAS = (2026, 2027, 2028, 2029, 2030)
SEMILLA_FINAL = SEMILLAS[0]
ALFAS = (0.1, 1, 10, 100)


@dataclass(frozen=True)
class Configuracion:
    nombre: str
    neuronas: tuple
    dropout: float
    l2: float
    tasa: float
    batch: int
    normalizacion: bool
    paciencia: int = 12


BASE = Configuracion("Base", (32, 16), 0, 0, 0.001, 64, False, 0)
L2_INICIAL = replace(BASE, nombre="L2 inicial", l2=0.003, paciencia=12)


def transformar(x, imputa, escala):
    """Aplica imputación y escala ajustadas solo con entrenamiento."""
    return escala.transform(imputa.transform(x)).astype("float32")


def arquitectura(config, n_entradas=7):
    """Construye la MLP: bloques Densa, ReLU y dropout opcional, con salida lineal para regresión."""
    capas = [keras.Input(shape=(n_entradas,), name="entradas")]
    l2 = keras.regularizers.L2(config.l2) if config.l2 else None
    for i, n in enumerate(config.neuronas, start=1):
        capas.append(keras.layers.Dense(n, kernel_regularizer=l2, name=f"densa_{i}"))
        if config.normalizacion:
            capas.append(keras.layers.BatchNormalization(name=f"normalizacion_{i}"))
        capas.append(keras.layers.ReLU(name=f"relu_{i}"))
        if config.dropout:
            capas.append(keras.layers.Dropout(config.dropout, name=f"dropout_{i}"))
    capas.append(keras.layers.Dense(1, name="salida"))
    modelo = keras.Sequential(capas)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.tasa), loss="mse",
        metrics=[keras.metrics.MeanSquaredError(name="mse_datos")],
    )
    return modelo


def entrenar(config, semilla, datos):
    """Entrena con la viscosidad estandarizada y recupera la mejor época de validación si hay paciencia."""
    x_e, y_e, x_v, y_v, imputa, escala = datos
    keras.backend.clear_session()
    keras.utils.set_random_seed(semilla)
    modelo = arquitectura(config, x_e.shape[1])
    centro, desv = float(y_e.mean()), float(y_e.std())
    argumentos = []
    if config.paciencia:
        argumentos.append(keras.callbacks.EarlyStopping(
            monitor="val_mse_datos", patience=config.paciencia, restore_best_weights=True,
        ))
    comienzo = perf_counter()
    historial = modelo.fit(
        transformar(x_e, imputa, escala), (y_e - centro) / desv,
        validation_data=(transformar(x_v, imputa, escala), (y_v - centro) / desv),
        batch_size=config.batch, epochs=80, verbose=0, callbacks=argumentos,
    ).history
    epocas = len(historial["loss"])
    usada = int(np.argmin(historial["val_mse_datos"])) + 1 if argumentos else epocas
    pred = estimar_mlp(modelo, x_v, imputa, escala, centro, desv)
    fila = {"configuracion": config.nombre, "semilla": semilla, "epocas": epocas,
            "epoca_usada": usada, "segundos": perf_counter() - comienzo, **metricas(y_v, pred)}
    return fila, modelo, historial


def estimar_mlp(modelo, x, imputa, escala, centro, desv):
    """Predice y devuelve la estimación en cP."""
    datos = transformar(x, imputa, escala)
    return modelo.predict(datos, batch_size=2048, verbose=0).ravel() * desv + centro


def configuraciones():
    """Reúne la base, la L2 inicial y 28 combinaciones sorteadas sin repetición."""
    combinaciones = list(product(((16, 8), (32, 16), (64, 32)), (0, 0.1, 0.2),
                                 (0, 0.001, 0.003, 0.01), (0.0005, 0.001, 0.003),
                                 (32, 64), (False, True)))
    combinaciones.remove((L2_INICIAL.neuronas, L2_INICIAL.dropout, L2_INICIAL.l2,
                          L2_INICIAL.tasa, L2_INICIAL.batch, L2_INICIAL.normalizacion))
    muestra = Random(52025).sample(combinaciones, 28)
    return [BASE, L2_INICIAL, *(Configuracion(f"C{i:02d}", *c) for i, c in enumerate(muestra, 1))]


def tarea(entrada):
    config, imputacion, semilla = entrada
    fila, modelo, _ = entrenar(config, semilla, preparar(imputacion))
    return {"imputacion": imputacion, "parametros": modelo.count_params(), **fila}


def ejecutar(executor, tareas):
    filas = []
    for fila in executor.map(tarea, tareas, chunksize=1):
        filas.append(fila)
        print(f"{fila['configuracion']} / {fila['imputacion']} / {fila['semilla']}: "
              f"{fila['VP']} altos, {fila['epocas']} épocas", flush=True)
    return filas


def resumen(filas):
    salida = {}
    for clave in ("VP", "AP", "MAE_cP", "epocas", "segundos"):
        valores = [f[clave] for f in filas]
        salida[f"{clave}_media"] = float(np.mean(valores))
        salida[f"{clave}_DE"] = float(np.std(valores, ddof=1))
    return salida


def criterio(fila, sufijo=""):
    """Ordena por altos encontrados, luego por AP y finalmente por menor MAE."""
    return -fila[f"VP{sufijo}"], -fila[f"AP{sufijo}"], fila[f"MAE_cP{sufijo}"]


def seleccionar(trabajadores):
    """Elige imputación, red y alfa de Ridge usando solo validación."""
    candidatas = configuraciones()
    with ProcessPoolExecutor(max_workers=trabajadores) as executor:
        imputaciones = ejecutar(executor, [(L2_INICIAL, metodo, s)
                                           for metodo in ("mean", "median") for s in SEMILLAS])
        tabla_imputa = [{"metodo": metodo, **resumen([f for f in imputaciones if f["imputacion"] == metodo])}
                        for metodo in ("mean", "median")]
        imputacion = min(tabla_imputa, key=lambda fila: criterio(fila, "_media"))["metodo"]
        ensayos = ejecutar(executor, [(c, imputacion, s)
                                     for c in candidatas if c != L2_INICIAL for s in SEMILLAS])
    ensayos.extend(f for f in imputaciones if f["imputacion"] == imputacion)
    tabla = [{"configuracion": c.nombre, **resumen([f for f in ensayos if f["configuracion"] == c.nombre]),
              **{k: v for k, v in asdict(c).items() if k != "nombre"}} for c in candidatas]
    tabla.sort(key=lambda fila: criterio(fila, "_media"))
    elegida = next(c for c in candidatas if c.nombre == tabla[0]["configuracion"])
    datos = preparar(imputacion)
    _, _, xv, yv, _, _ = datos
    ridge = [{"alfa": a, **metricas(yv, crear_ridge(a, datos)(xv))} for a in ALFAS]
    ridge.sort(key=criterio)
    return {
        "imputacion": imputacion, "seleccionada": asdict(elegida), "semilla_final": SEMILLA_FINAL,
        "alfa": ridge[0]["alfa"], "imputaciones": tabla_imputa, "ensayos_imputacion": imputaciones,
        "tabla_validacion": tabla, "ensayos": ensayos, "ridge_validacion": ridge,
    }
