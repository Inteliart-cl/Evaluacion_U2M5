"""Análisis descriptivo, evaluación por bloques y diagnóstico de la reserva."""
import numpy as np

from datos_evaluacion import BLOQUE, CUPO, LIMITE, NOMBRES, priorizar, resumen_eda


def calidad(crudo, limpio, y, nombre):
    filas = []
    for i, variable in enumerate(NOMBRES):
        faltan = int(np.isnan(crudo[:, i]).sum())
        faltan_limpio = int(np.isnan(limpio[:, i]).sum())
        filas.append({"muestra": nombre, "variable": variable, "lotes": len(y),
                      "faltantes": faltan, "invalidos": faltan_limpio - faltan,
                      "pct_faltantes": 100 * faltan / len(y)})
    return filas


def descripcion(crudo, x, y):
    tabla = resumen_eda(crudo, x, y)
    for fila in tabla:
        fila["pct_faltantes"] = 100 * fila["faltantes"] / len(y)
    return tabla


def grupos(x, y, predicciones, umbrales):
    t = x[:, 5]
    p10, p90 = umbrales
    extremos = np.isfinite(t) & ((t < p10) | (t > p90))
    centrales = np.isfinite(t) & (t >= p10) & (t <= p90)
    completo = np.isfinite(x).all(axis=1)
    clase = y >= LIMITE
    filas = []
    for modelo, pred in predicciones.items():
        seleccionado = priorizar(pred)
        for nombre, filtro in (("Completo", completo), ("Con imputación", ~completo),
                                ("Temperatura central", centrales), ("Temperatura extrema", extremos),
                                ("Temperatura sin registro", ~np.isfinite(t))):
            altos = int((filtro & clase).sum())
            vp = int((filtro & clase & seleccionado).sum())
            n = int(filtro.sum())
            filas.append({
                "modelo": modelo, "grupo": nombre, "n": n, "altos": altos, "VP": vp,
                "sensibilidad": vp / altos if altos else None,
                "MAE_cP": float(np.abs(y[filtro] - pred[filtro]).mean()) if n else None,
            })
    return filas


def bootstrap(bloques, candidato, referencia):
    delta = np.array([f[candidato] - f[referencia] for f in bloques])
    rng = np.random.default_rng(52026)
    medias = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    limites = np.quantile(medias, [0.025, 0.975])
    return {"comparacion": f"{candidato} menos {referencia}", "total": int(delta.sum()),
            "media_bloque": float(delta.mean()), "inferior": float(limites[0]),
            "superior": float(limites[1]), "gana": int((delta > 0).sum()),
            "empata": int((delta == 0).sum()), "pierde": int((delta < 0).sum())}


def dependencia(x_entrena, x_prueba, estimar):
    filas = []
    for i in (1, 6, 5):
        bajos, altos = np.nanquantile(x_entrena[:, i], [0.05, 0.95])
        for valor in np.linspace(bajos, altos, 21):
            alterno = x_prueba.copy()
            alterno[:, i] = valor
            filas.append({"variable": NOMBRES[i], "valor": float(valor),
                          "promedio_cP": float(estimar(alterno).mean())})
    return filas


def residuo(y, estimado):
    error = y - estimado
    return {"sesgo_cP": float(error.mean()), "DE_cP": float(error.std(ddof=1)),
            "p05_cP": float(np.quantile(error, 0.05)), "p95_cP": float(np.quantile(error, 0.95))}


def techo(bloques):
    return sum(min(fila["altos"], CUPO) for fila in bloques)


def detalle_lotes(filas, y, puntajes):
    prioridades = {nombre: priorizar(v) for nombre, v in puntajes.items()}
    return [{
        "lote": fila["id_lote_malta"], "fecha": fila["fecha_fin_germinacion"],
        "bloque": i // BLOQUE + 1, "viscosidad_cP": y[i], "alto": int(y[i] >= LIMITE),
        **{f"prioridad_{n}": int(v[i]) for n, v in prioridades.items()},
        **{f"estimado_cP_{n}": v[i] for n, v in puntajes.items() if n != "Orden de llegada"},
    } for i, fila in enumerate(filas)]
