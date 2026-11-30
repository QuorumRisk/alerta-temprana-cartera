"""Referencia de cartera completa sobre las 30.000 cuentas de UCI.

Uso: python run_cartera_completa.py
Resultados en reports/cartera_completa/.
"""

from __future__ import annotations

from pathlib import Path

from src.benchmark.cartera_completa import ejecutar
from src.data.carga import descargar_uci

RAIZ = Path(__file__).resolve().parent

if __name__ == "__main__":
    resultado = ejecutar(descargar_uci(RAIZ / "data"), RAIZ / "reports" / "cartera_completa")
    final = resultado["modelos"]["final"]
    print(
        f"AUC {final['roc_auc']:.3f} · KS {final['ks']:.3f} · "
        f"decil 1 {100 * final['tasa_decil_1']:.1f} % · deciles ordenados: {final['deciles_ordenados']}"
    )
