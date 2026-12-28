"""Figuras para documentar el análisis y la evaluación de U2M5."""
from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from datos_evaluacion import LIMITE, NOMBRES
from graficos import AZUL, ROJO, VERDE, eda, guardar

COLORES = (AZUL, ROJO, VERDE)


def distribuciones(salida, x):
    for tipo in ("histogramas", "boxplots"):
        fig, paneles = plt.subplots(2, 4, figsize=(10, 4.25), layout="constrained")
        for eje, datos, nombre in zip(paneles.flat, x.T, NOMBRES):
            validos = datos[np.isfinite(datos)]
            if tipo == "histogramas":
                eje.hist(validos, bins=20, color=AZUL)
                eje.set_ylabel("Lotes")
            else:
                eje.boxplot(validos, orientation="horizontal", widths=0.45, showfliers=True,
                            flierprops={"markersize": 2, "alpha": 0.45})
                eje.set_yticks([])
            eje.set_xlabel(nombre)
        paneles.flat[-1].axis("off")
        guardar(fig, salida, tipo)


def aprendizaje(salida, historias):
    fig, paneles = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, layout="constrained")
    for eje, (nombre, (hist, usada)) in zip(paneles, historias.items()):
        t = np.arange(1, len(hist["mse_datos"]) + 1)
        eje.plot(t, hist["mse_datos"], color=AZUL, label="Entrenamiento")
        eje.plot(t, hist["val_mse_datos"], color=ROJO, label="Validación")
        eje.axvline(usada, ls=":", color="#555555", label=f"Época usada {usada}")
        eje.set(title=nombre, xlabel="Época", ylabel="MSE estandarizado")
        eje.legend(fontsize=8)
    guardar(fig, salida, "aprendizaje")


def ranking(salida, y, predicciones):
    fig, (pr, roc) = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for (nombre, pred), color in zip(predicciones.items(), COLORES):
        p, r, _ = precision_recall_curve(y >= LIMITE, pred)
        fpr, tpr, _ = roc_curve(y >= LIMITE, pred)
        pr.step(r, p, where="post", color=color, label=nombre)
        roc.plot(fpr, tpr, color=color, label=nombre)
    pr.axhline((y >= LIMITE).mean(), color="#555555", ls=":")
    roc.plot([0, 1], [0, 1], color="#555555", ls=":")
    pr.set(title="Precisión–sensibilidad", xlabel="Sensibilidad", ylabel="Precisión")
    roc.set(title="ROC", xlabel="Tasa de falsos positivos", ylabel="Sensibilidad")
    for eje in (pr, roc):
        eje.set(xlim=(0, 1), ylim=(0, 1.04))
        eje.legend(fontsize=8, loc="lower left")
    guardar(fig, salida, "pr_roc")


def diagnostico(salida, y, predicciones):
    fig, ejes = plt.subplots(2, 3, figsize=(9.5, 5.4), layout="constrained")
    minimo, maximo = y.min(), y.max()
    limite_error = max(np.max(np.abs(y - pred)) for pred in predicciones.values()) * 1.05
    for i, ((nombre, pred), color) in enumerate(zip(predicciones.items(), COLORES)):
        ejes[0, i].scatter(y, pred, s=5, color=color, alpha=0.25, linewidths=0)
        ejes[0, i].plot([minimo, maximo], [minimo, maximo], "k:", lw=1)
        ejes[0, i].set(title=nombre, xlabel="Observado (cP)", ylabel="Predicho (cP)",
                       xlim=(minimo, maximo), ylim=(minimo, maximo))
        ejes[1, i].scatter(pred, y - pred, s=5, color=color, alpha=0.25, linewidths=0)
        ejes[1, i].axhline(0, ls=":", color="black", linewidth=1)
        ejes[1, i].set(xlabel="Predicho (cP)", ylabel="Residuo (cP)", xlim=(minimo, maximo),
                       ylim=(-limite_error, limite_error))
    guardar(fig, salida, "regresion")


def confusion(salida, resultados):
    fig, ejes = plt.subplots(1, len(resultados), figsize=(9.3, 2.7), layout="constrained")
    escala = max(f["VN"] for f in resultados)
    for ax, f in zip(ejes, resultados):
        datos = np.array([[f["VN"], f["FP"]], [f["FN"], f["VP"]]])
        ax.imshow(datos, cmap="Blues", vmin=0, vmax=escala)
        for i, j in np.ndindex(datos.shape):
            ax.text(j, i, datos[i, j], ha="center", va="center",
                    color="white" if datos[i, j] > escala * 0.55 else "#111111")
        ax.set_title(f["modelo"], fontsize=9)
        ax.set_xticks((0, 1), ("Regular", "Prioridad"), fontsize=8)
        ax.set_yticks((0, 1), ("Bajo", "Alto"), fontsize=8)
    guardar(fig, salida, "confusion")


def interpretacion(salida, aportes, dependencia):
    fig, ax = plt.subplots(figsize=(7.7, 2.9), layout="constrained")
    ax.barh([f["variable"] for f in aportes], [f["caida_AP"] for f in aportes],
            xerr=[f["desv_est"] for f in aportes], color=AZUL, capsize=2)
    ax.invert_yaxis()
    ax.axvline(0, ls=":", color="black", linewidth=1)
    ax.set_xlabel("Caída de AP (media ± 1 DE)")
    guardar(fig, salida, "permutacion")

    fig, paneles = plt.subplots(1, 3, figsize=(9.3, 2.95), layout="constrained")
    for eje, (nombre, filas) in zip(paneles, groupby(dependencia, key=lambda f: f["variable"])):
        serie = list(filas)
        eje.plot([f["valor"] for f in serie], [f["promedio_cP"] for f in serie], color=AZUL)
        eje.set(xlabel=nombre, ylabel="Predicción media (cP)")
    guardar(fig, salida, "dependencia")


def esquema(salida, config):
    fig, ax = plt.subplots(figsize=(9.5, 1.55), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    posiciones = (0.10, 0.36, 0.63, 0.89)
    etiquetas = ["Entradas\n7 mediciones",
                 f"Bloque 1\n{config.neuronas[0]} neuronas",
                 f"Bloque 2\n{config.neuronas[1]} neuronas",
                 "Salida lineal\n1 estimación"]
    secuencia = ["Densa"]
    if config.normalizacion:
        secuencia.append("Normalización")
    secuencia.append("ReLU")
    if config.dropout:
        secuencia.append("Dropout")
    for x, etiqueta in zip(posiciones, etiquetas):
        ax.text(x, 0.62, etiqueta, ha="center", va="center", fontsize=11,
                bbox={"boxstyle": "round,pad=0.45", "fc": "#eef4f9", "ec": AZUL})
    for a, b in zip(posiciones, posiciones[1:]):
        ax.annotate("", xy=(b - 0.092, 0.62), xytext=(a + 0.093, 0.62),
                    arrowprops={"arrowstyle": "->", "color": AZUL, "lw": 1.5})
    ax.text(0.5, 0.13, "Capas de cada bloque: " + " → ".join(secuencia) +
            ". La estimación se reconvierte a cP.", ha="center", fontsize=10)
    guardar(fig, salida, "esquema")
