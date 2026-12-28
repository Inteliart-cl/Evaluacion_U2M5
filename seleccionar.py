"""Ejecuta la búsqueda en validación y guarda la selección antes de abrir la reserva."""
import argparse
import csv
import json
from pathlib import Path

from ajustar import EVIDENCIAS, seleccionar


def json_atomico(ruta: Path, contenido):
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(contenido, ensure_ascii=False, indent=2, allow_nan=False),
                        encoding="utf-8")
    temporal.replace(ruta)


def csv_salida(nombre, filas):
    with (EVIDENCIAS / f"{nombre}.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trabajadores", type=int, default=4)
    args = parser.parse_args()
    EVIDENCIAS.mkdir(exist_ok=True)
    ajuste = seleccionar(args.trabajadores)
    for clave in ("imputaciones", "ensayos_imputacion", "tabla_validacion", "ensayos", "ridge_validacion"):
        csv_salida(clave, ajuste[clave])
    json_atomico(EVIDENCIAS / "seleccion.json", ajuste)
    print("Selección congelada:", ajuste["imputacion"], ajuste["seleccionada"],
          "alfa Ridge=", ajuste["alfa"], "semilla final=", ajuste["semilla_final"], flush=True)


if __name__ == "__main__":
    main()
