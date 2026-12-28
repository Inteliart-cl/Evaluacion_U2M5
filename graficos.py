"""Produce las figuras de la evaluación a partir de la ejecución."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

AZUL = "#245783"
ROJO = "#b84449"
VERDE = "#227367"


def guardar(figura, destino, nombre):
    figura.savefig(destino / f"{nombre}.png", dpi=180, facecolor="white")
    plt.close(figura)


def eda(destino, x, y, nombres, limite):
    fig, ejes = plt.subplots(2, 4, figsize=(10, 5.4), layout="constrained")
    for i, eje in enumerate(ejes.flat[:7]):
        eje.scatter(x[:, i], y, s=4, alpha=0.19, color=AZUL, linewidths=0)
        eje.axhline(limite, color=ROJO, lw=0.9, ls="--")
        eje.set(xlabel=nombres[i], ylabel="Viscosidad (cP)")
    temp = np.isfinite(x[:, 5])
    t = x[temp, 5]
    malla = np.linspace(t.min(), t.max())
    polinomio = np.polyfit(t, y[temp], 2)
    ejes.flat[5].plot(malla, np.polyval(polinomio, malla), color="#101010", lw=1.6)
    ejes.flat[7].hist(y, bins=28, color=AZUL)
    ejes.flat[7].axvline(limite, color=ROJO, lw=1.1, ls="--")
    ejes.flat[7].set(xlabel="Viscosidad (cP)", ylabel="Lotes")
    guardar(fig, destino, "eda_relaciones")

    matriz = np.column_stack((x, y))
    correlaciones = np.eye(matriz.shape[1])
    for i in range(matriz.shape[1]):
        for j in range(i):
            validos = np.isfinite(matriz[:, i]) & np.isfinite(matriz[:, j])
            correlaciones[i, j] = correlaciones[j, i] = np.corrcoef(
                matriz[validos, i], matriz[validos, j]
            )[0, 1]
    cortos = ["Remojo", "Humedad", "O₂", "CO₂", "Germinación", "Temp.", "Dispersión", "Viscosidad"]
    fig, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
    dibujo = ax.imshow(correlaciones, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(8), cortos, rotation=32, ha="right")
    ax.set_yticks(range(8), cortos)
    for i, j in np.ndindex(correlaciones.shape):
        valor = correlaciones[i, j]
        ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(valor) > 0.58 else "#151515")
    fig.colorbar(dibujo, ax=ax, shrink=0.82)
    guardar(fig, destino, "eda_correlaciones")
    return {"r_humedad_viscosidad": float(correlaciones[1, 7]),
            "r_temperatura_viscosidad": float(correlaciones[5, 7]),
            "r_humedad_remojo": float(correlaciones[1, 0]),
            "vertice_termico_C": float(-polinomio[1] / (2 * polinomio[0]))}


def arquitectura(destino):
    fig, ax = plt.subplots(figsize=(9.6, 1.65), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    centros = (0.10, 0.36, 0.61, 0.87)
    textos = ("Entradas\n7 variables", "Densa 1\n32 neuronas · ReLU",
              "Densa 2\n16 neuronas · ReLU", "Salida lineal\n1 estimación")
    for centro, texto in zip(centros, textos):
        ax.text(centro, 0.60, texto, ha="center", va="center", color="#10263c", fontsize=11,
                bbox={"boxstyle": "round,pad=0.55", "fc": "#ebf2f8", "ec": AZUL})
    for anterior, siguiente in zip(centros, centros[1:]):
        ax.annotate("", xy=(siguiente - 0.103, 0.60), xytext=(anterior + 0.108, 0.60),
                    arrowprops={"arrowstyle": "->", "color": AZUL, "lw": 1.5})
    ax.text(0.50, 0.10, "La estimación se convierte de la escala de entrenamiento a cP.",
            ha="center", va="center", color="#374759", fontsize=10)
    guardar(fig, destino, "arquitectura")


def graficar(destino, x, y, nombres, historias, elegido, yp, puntajes, aportes, limite):
    datos_eda = eda(destino, x, y, nombres, limite)
    arquitectura(destino)
    fig, ejes = plt.subplots(2, 2, figsize=(8.8, 5.4), layout="constrained")
    for eje, (nombre, historia) in zip(ejes.flat, historias.items()):
        epocas = np.arange(1, len(historia["mse_datos"]) + 1)
        eje.plot(epocas, historia["mse_datos"], color=AZUL, label="Entrenamiento")
        eje.plot(epocas, historia["val_mse_datos"], color=ROJO, label="Validación")
        usada = int(np.argmin(historia["val_mse_datos"])) + 1 if nombre != "MLP base" else epocas[-1]
        eje.axvline(usada, ls=":", lw=1, color="#555555")
        eje.set(title=nombre, xlabel="Época", ylabel="MSE estandarizado", yscale="log")
        eje.legend(fontsize=8)
    guardar(fig, destino, "curvas_entrenamiento")

    fig, (pr, roc) = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    clase = yp >= limite
    for (nombre, valores), color in zip(puntajes.items(), (AZUL, ROJO, "#555555", VERDE)):
        if nombre == "Orden de llegada":
            continue
        precision, sensibilidad, _ = precision_recall_curve(clase, valores)
        fp, vp, _ = roc_curve(clase, valores)
        pr.step(sensibilidad, precision, where="post", color=color, label=nombre)
        roc.plot(fp, vp, color=color, label=nombre)
    pr.axhline(clase.mean(), ls=":", color="#555555")
    roc.plot([0, 1], [0, 1], ls=":", color="#555555")
    pr.set(title="Precisión–sensibilidad", xlabel="Sensibilidad", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.04))
    roc.set(title="Curva ROC", xlabel="Tasa de falsos positivos", ylabel="Sensibilidad", xlim=(0, 1), ylim=(0, 1.04))
    for eje in (pr, roc):
        eje.legend(fontsize=8, loc="lower left")
    guardar(fig, destino, "curvas_prueba")

    fig, eje = plt.subplots(figsize=(7.7, 3.25), layout="constrained")
    eje.barh([a["variable"] for a in aportes], [a["caida_AP"] for a in aportes],
             xerr=[a["desv_est"] for a in aportes], color=AZUL, capsize=2)
    eje.invert_yaxis()
    eje.axvline(0, color="#555555", lw=0.8)
    eje.set_xlabel("Disminución de AP al permutar (media ± 1 DE)")
    guardar(fig, destino, "importancia")
    return datos_eda

