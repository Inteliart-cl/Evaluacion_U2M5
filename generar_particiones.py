"""Genera muestras independientes con el simulador de U3M4."""
from generar_calidad_malta import RAIZ, simular_calidad_malta

PARTICIONES = {"entrenamiento": (52021, 3072), "validacion": (52022, 768), "prueba": (52023, 1536)}

if __name__ == "__main__":
    destino = RAIZ / "datos"
    destino.mkdir(exist_ok=True)
    for nombre, (semilla, cantidad) in PARTICIONES.items():
        datos = simular_calidad_malta(semilla, cantidad)
        datos.to_csv(destino / f"{nombre}.csv", index=False, date_format="%Y-%m-%d")
        print(f"{nombre}: {cantidad} lotes, semilla {semilla}")

