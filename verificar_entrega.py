"""Comprueba las evidencias guardadas sin entrenar ni modificar archivos."""

import csv
from hashlib import sha256
import json
from math import isclose
from statistics import mean, stdev

import numpy as np
from pandas import read_csv
from pandas.testing import assert_frame_equal

from datos_evaluacion import (
    BLOQUE, CUPO, FECHA, LIMITE, LOTE, RAIZ, comparar_bloques, crear_ridge, leer,
    importancia, limpiar, metricas, preparar, priorizar,
)
from diagnosticos import bootstrap, calidad, descripcion, grupos, residuo, techo
from generar_calidad_malta import simular_calidad_malta

EVIDENCIAS = RAIZ / "evidencias_finales"
SEMILLAS = {2026, 2027, 2028, 2029, 2030}
MLP, RIDGE, BASE, LLEGADA = "MLP final", "Ridge cuadrático", "MLP base", "Orden de llegada"


def exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def coinciden(esperado, observado, etiqueta):
    """Admite redondeo numérico de CSV y diferencias pequeñas entre plataformas."""
    for clave, valor in esperado.items():
        otro = observado[clave]
        if valor is None and otro == "":
            otro = None
        if isinstance(valor, (int, float)) and not isinstance(valor, bool):
            igual = isclose(float(otro), valor, rel_tol=1e-7, abs_tol=3e-8)
        else:
            igual = valor == otro
        exigir(igual, f"{etiqueta} / {clave}: esperado {valor}, observado {otro}")


def filas(nombre):
    with (EVIDENCIAS / f"{nombre}.csv").open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def tablas(esperado, observado, etiqueta):
    exigir(len(esperado) == len(observado), f"{etiqueta}: cantidad de filas incorrecta")
    for n, (a, b) in enumerate(zip(esperado, observado), 1):
        coinciden(a, b, f"{etiqueta}, fila {n}")


def ordenar_candidata(fila, sufijo=""):
    return -fila["VP" + sufijo], -fila["AP" + sufijo], fila["MAE_cP" + sufijo]


def verificar_seleccion(ficha, datos):
    candidatos = ficha["tabla_validacion"]
    ensayos = ficha["ensayos"]
    exigir(len(candidatos) == len({f["configuracion"] for f in candidatos}) == 30, "Configuraciones")
    exigir(len(ensayos) == 150, "Cantidad de entrenamientos")
    tablas(ensayos, filas("ensayos"), "Ensayos archivados")
    exigir(len(ficha["ensayos_imputacion"]) == 10, "Ensayos de imputación")
    grupos_validacion = [
        (r, [f for f in ensayos if f["configuracion"] == r["configuracion"]], ficha["imputacion"])
        for r in candidatos
    ] + [
        (r, [f for f in ficha["ensayos_imputacion"] if f["imputacion"] == r["metodo"]], r["metodo"])
        for r in ficha["imputaciones"]
    ]
    for resumen, grupo, imputacion in grupos_validacion:
        exigir(len(grupo) == 5 and {f["semilla"] for f in grupo} == SEMILLAS, "Semillas de validación")
        exigir(all(f["imputacion"] == imputacion for f in grupo), "Imputación de validación")
        calculado = {}
        for medida in ("VP", "AP", "MAE_cP"):
            valores = [f[medida] for f in grupo]
            calculado[medida + "_media"] = mean(valores)
            calculado[medida + "_DE"] = stdev(valores)
        coinciden(calculado, resumen, "Agregación en validación")

    mejor = min(candidatos, key=lambda fila: ordenar_candidata(fila, "_media"))
    mejor_imputacion = min(ficha["imputaciones"], key=lambda fila: ordenar_candidata(fila, "_media"))
    exigir(mejor["configuracion"] == ficha["seleccionada"]["nombre"], "Selección de red por validación")
    exigir(mejor_imputacion["metodo"] == ficha["imputacion"], "Selección de imputación por validación")
    exigir(ficha["semilla_final"] == 2026, "Semilla final")
    x_val, y_val = datos[2:4]
    ridge = []
    for f in ficha["ridge_validacion"]:
        medidas = metricas(y_val, crear_ridge(f["alfa"], datos)(x_val))
        coinciden(medidas, f, f"Ridge validación α={f['alfa']}")
        ridge.append({**medidas, "alfa": f["alfa"]})
    exigir({f["alfa"] for f in ridge} == {0.1, 1, 10, 100}, "Alfas de Ridge")
    exigir(min(ridge, key=ordenar_candidata)["alfa"] == ficha["alfa"], "Selección de Ridge")


def verificar_muestras(resultado):
    conjunto_ids = set()
    auditoria = []
    for nombre, semilla, n, etiqueta in (
        ("entrenamiento", 52021, 3072, "Entrenamiento"),
        ("validacion", 52022, 768, "Validación"),
        ("reserva_52024", 52024, 1536, "Reserva"),
    ):
        regenerado = simular_calidad_malta(semilla, n)
        regenerado[FECHA] = regenerado[FECHA].dt.strftime("%Y-%m-%d")
        almacenado = read_csv(RAIZ / "datos" / f"{nombre}.csv")
        assert_frame_equal(almacenado, regenerado, rtol=0, atol=1e-12)
        registros, ids, x, y = leer(nombre)
        exigir(len(ids) == n and ids.isdisjoint(conjunto_ids), "Particiones solapadas o incompletas")
        conjunto_ids.update(ids)
        altos = int((y >= LIMITE).sum())
        referencia = next(f for f in resultado["muestras"] if f["nombre"] == etiqueta)
        coinciden({"semilla": semilla, "lotes": n, "altos": altos, "proporcion_altos": altos / n},
                  referencia, etiqueta)
        auditoria.extend(calidad(x, limpiar(x), y, etiqueta))
        if nombre == "entrenamiento":
            tablas(descripcion(x, limpiar(x), y), resultado["eda"], "EDA")
    tablas(auditoria, resultado["auditoria"], "Calidad de entradas")
    return registros, x, y


def verificar_prueba(datos, alfa, resultado, reserva):
    registros, x, y = reserva
    lotes = filas("lotes_reserva")
    exigir(len(lotes) == len(registros), "Cantidad de predicciones")
    for i, (pred, origen) in enumerate(zip(lotes, registros)):
        coinciden({"lote": origen[LOTE], "fecha": origen[FECHA], "bloque": i // BLOQUE + 1,
                   "viscosidad_cP": y[i], "alto": int(y[i] >= LIMITE)}, pred, f"Lote {i + 1}")
    puntajes = {
        modelo: np.asarray([f[f"estimado_cP_{modelo}"] for f in lotes],
                           dtype=np.float64 if modelo == RIDGE else np.float32)
        for modelo in (MLP, RIDGE, BASE)
    }
    reconstruido = crear_ridge(alfa, datos)(limpiar(x))
    np.testing.assert_allclose(puntajes[RIDGE], reconstruido, rtol=0, atol=1e-12)
    puntajes[LLEGADA] = -np.arange(len(lotes))
    medidas = []
    for modelo, valores in puntajes.items():
        prioridad = priorizar(valores)
        esperado = np.asarray([f[f"prioridad_{modelo}"] for f in lotes], dtype=int)
        np.testing.assert_array_equal(prioridad, esperado)
        exigir(np.all(prioridad.reshape(-1, BLOQUE).sum(axis=1) == CUPO), f"{modelo}: cupo por bloque")
        medidas.append({"modelo": modelo, **metricas(y, valores, modelo != LLEGADA)})
    tablas(medidas, resultado["resultados"], "Métricas de la reserva")
    tablas(medidas, filas("reserva_metricas"), "CSV de métricas")
    bloques = comparar_bloques(y, puntajes)
    tablas(bloques, filas("bloques"), "Aciertos por bloque")
    exigir(techo(bloques) == resultado["maximo_aciertos"], "Máximo con cupo fijo")
    intervalos = [bootstrap(bloques, MLP, modelo) for modelo in (RIDGE, BASE)]
    tablas(intervalos, resultado["intervalos"], "Bootstrap pareado")
    tablas(intervalos, filas("bootstrap"), "CSV de bootstrap")
    umbrales = np.nanquantile(datos[0][:, 5], [0.1, 0.9])
    np.testing.assert_allclose(umbrales, resultado["temperatura_P10_P90"], rtol=0, atol=1e-12)
    tablas(grupos(limpiar(x), y, {n: puntajes[n] for n in (MLP, RIDGE)}, umbrales),
           resultado["subgrupos"], "Sensibilidad y error por subgrupo")
    tablas([{"modelo": n, **residuo(y, puntajes[n])} for n in (MLP, RIDGE, BASE)],
           resultado["residuos"], "Residuos")
    return medidas


def main():
    seleccion = (EVIDENCIAS / "seleccion.json").read_bytes()
    ficha = json.loads(seleccion)
    resultado = json.loads((EVIDENCIAS / "resultado.json").read_text(encoding="utf-8"))
    exigir(sha256(seleccion.replace(b"\r\n", b"\n")).hexdigest() == resultado["seleccion_sha256"], "Huella de selección")
    reserva = verificar_muestras(resultado)
    datos = preparar(ficha["imputacion"])
    verificar_seleccion(ficha, datos)
    validar_ridge = importancia(*datos[2:4], crear_ridge(ficha["alfa"], datos))
    tablas(validar_ridge, filas("ridge_importancia_validacion"), "Importancia de Ridge en validación")
    medidas = verificar_prueba(datos, ficha["alfa"], resultado, reserva)
    print("Particiones regeneradas, selección, Ridge, ranking, métricas y bootstrap verificados.")
    for f in medidas:
        print(f"{f['modelo']}: {f['VP']} altos encontrados, {f['cupos']} cupos.")


if __name__ == "__main__":
    main()
