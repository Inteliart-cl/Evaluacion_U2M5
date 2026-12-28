"""Genera el conjunto de prueba final (reserva), distinto de la prueba preliminar."""
from generar_calidad_malta import RAIZ, simular_calidad_malta

SEMILLA_RESERVA = 52024
LOTES_RESERVA = 1536

if __name__ == "__main__":
    datos = RAIZ / "datos"
    datos.mkdir(exist_ok=True)
    simular_calidad_malta(SEMILLA_RESERVA, LOTES_RESERVA).to_csv(
        datos / "reserva_52024.csv", index=False, date_format="%Y-%m-%d"
    )
