"""Pruebas sin red de la referencia de cartera completa."""

from __future__ import annotations

import unittest

import numpy as np

from src.benchmark.cartera_completa import captura, construir_matriz, es_monotona, tabla_deciles
from tests.test_pipeline import filas_de_prueba


class CarteraCompleta(unittest.TestCase):
    def test_matriz_sin_infinitos_y_con_estados(self):
        x = construir_matriz(filas_de_prueba())
        self.assertEqual(x.shape, (3, 49))
        self.assertIn("estado_pay_0", x.columns)
        self.assertFalse(np.isinf(x.to_numpy(dtype=float)).any())

    def test_deciles_suman_y_ordenan(self):
        rng = np.random.default_rng(3)
        prob = rng.random(1000)
        y = (rng.random(1000) < prob).astype(int)
        tabla = tabla_deciles(y, prob)
        self.assertEqual(int(tabla["cuentas"].sum()), 1000)
        self.assertEqual(int(tabla["incumplimientos"].sum()), int(y.sum()))
        self.assertAlmostEqual(float(tabla["captura_acumulada"].iloc[-1]), 1.0)
        self.assertTrue(tabla["tasa"].iloc[0] > tabla["tasa"].iloc[-1])

    def test_monotonia_detecta_cruces(self):
        y = np.zeros(100, dtype=int)
        y[:2], y[10:15] = 1, 1
        prob = np.linspace(1, 0, 100)
        self.assertFalse(es_monotona(tabla_deciles(y, prob)))

    def test_captura_completa(self):
        y = np.array([1, 0, 1, 0])
        self.assertEqual(captura(y, np.array([0.9, 0.1, 0.8, 0.2]), 0.5), 1.0)


if __name__ == "__main__":
    unittest.main()
