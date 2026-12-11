"""Streamlit integration smoke tests; synthetic records only."""
import unittest
from streamlit.testing.v1 import AppTest

SCRIPT = """
import streamlit as st
import pandas as pd
from weighted_view import render, weight_column
from engine import MD_LABELS
mode = st.sidebar.radio("Ponderación", ["Sin ponderar", "Ponderado"])
d = pd.DataFrame({
    "producto": ["Dama"] * 40 + ["Hombre"] * 40,
    "edad_rango": ["18 - 25", "26 - 35"] * 40,
    "sexo": ["Mujer"] * 40 + ["Hombre"] * 40,
    "area_nielsen": ["Área 1"] * 80,
    "nse": ["C"] * 80,
    "cadena": ["Tienda"] * 80,
    "marca": ["Marca"] * 80,
    "weight": [2.] * 40 + [0.5] * 40,
    "decision_validacion": ["Sí"] * 80,
    "facilidad_encontrar": ["Fácil"] * 80,
    "decision_1": ["A", "B"] * 40,
    "decision_2": ["B", "C"] * 40,
    "decision_3": ["C", "A"] * 40,
    "anaquel_1": ["A", "B"] * 40,
    "anaquel_2": ["B", "C"] * 40,
    "sust_marca": ["Otra marca"] * 80,
    "sust_tono": ["Otra tienda"] * 80,
    "sust_promocion": [None] * 80,
    "barrera_principal": [None] * 80,
})
for col in MD_LABELS:
    d[col] = 100 / len(MD_LABELS)
if mode == "Ponderado":
    render(d, ["producto", "sexo"], MD_LABELS)
else:
    st.metric("Base real", len(d))
"""

class StreamlitWeightedTests(unittest.TestCase):
    def test_switch_and_filters(self):
        at = AppTest.from_string(SCRIPT, default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.radio[0].value, "Sin ponderar")
        at.radio[0].set_value("Ponderado").run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Base real"], "80")
        self.assertAlmostEqual(float(metrics["Base efectiva"]), 58.8, places=1)
        tables = [e.value for e in at.dataframe]
        product = next(t for t in tables if "producto" in t.columns)
        self.assertAlmostEqual(product.loc[product.producto == "Dama", "pct"].iloc[0], 80)
        at.multiselect(key="weighted_producto").set_value(["Dama"]).run()
        self.assertFalse(at.exception)
        self.assertEqual({m.label:m.value for m in at.metric}["Base real"], "40")
        at.multiselect(key="weighted_sexo").set_value(["Hombre"]).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Sin entrevistas" in w.value for w in at.warning))
        at.radio[0].set_value("Sin ponderar").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "80")

if __name__ == "__main__":
    unittest.main()
