import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from weighted_view import weight_column,weights,neff,distribution,conditional,drivers,fit_pl,shelf

class WeightedTests(unittest.TestCase):
    def setUp(self):
        self.d=pd.DataFrame({"weight":[1.,2.,3.,4.],"PONDERAD":[1.,2.,3.,4.],
            "decision_1":["A","A","B","B"],"decision_2":["B","C","A","C"],
            "decision_3":["C","B","C","A"],"anaquel_1":["A","A","B","C"],
            "anaquel_2":["B","C","C","A"],"md1":[10,20,30,40],"md2":[90,80,70,60]})
    def test_legacy_and_invalid(self):
        self.assertIsNone(weight_column(self.d.drop(columns=["weight","PONDERAD"])))
        for v in [0,-1,np.nan,np.inf,2]:
            x=self.d.copy(); x.loc[0,"weight"]=v
            with self.assertRaises(ValueError): weight_column(x)
    def test_distributions(self):
        original=self.d.copy(deep=True)
        t=distribution(self.d,"decision_1").set_index("decision_1")
        self.assertAlmostEqual(t.loc["A","pct"],30)
        self.assertAlmostEqual(t.loc["B","pct"],70)
        self.assertAlmostEqual(neff(weights(self.d)),100/30)
        t=conditional(self.d,["decision_1"],"decision_2")
        np.testing.assert_allclose(t.groupby("decision_1").pct_condicional.sum(),100)
        t=drivers(self.d,{"md1":"one","md2":"two"}).set_index("driver")
        self.assertAlmostEqual(t.loc["one","score"],30)
        self.assertAlmostEqual(t.score.sum(),100)
        assert_frame_equal(self.d,original)
    def test_pl(self):
        opts,p=fit_pl(self.d)
        self.assertAlmostEqual(p.sum(),1)
        self.assertTrue((p>0).all())
        t=shelf(self.d,reps=10)
        self.assertAlmostEqual(t.prob_estimada.sum(),100)
        self.assertAlmostEqual(t.nivel_recomendacion.max(),100)
    def test_scale_invariance(self):
        x=self.d.copy(); x[["weight","PONDERAD"]]*=5
        np.testing.assert_allclose(distribution(x,"decision_1").pct,distribution(self.d,"decision_1").pct)
        self.assertAlmostEqual(neff(weights(x)),neff(weights(self.d)))


class ExportTests(unittest.TestCase):
    def test_excel_roundtrip(self):
        from io import BytesIO
        from openpyxl import load_workbook
        from weighted_view import build_excel
        table=pd.DataFrame({'edad':['18 - 25','26 - 35','56+'],'n':[53,101,55],'pct':[9.692205,21.030814,14.454172]})
        metadata={'modo':'ponderado','n':452,'n_eff':367.8085,'suma_pesos':452.0}
        data=build_excel({'G2a - Rango de edad':table},metadata)
        wb=load_workbook(BytesIO(data),data_only=True)
        self.assertEqual(len(wb.sheetnames),2)
        self.assertEqual(wb['Metadatos']['A2'].value,'ponderado')
        self.assertEqual(wb['Metadatos']['B2'].value,452)
        self.assertAlmostEqual(wb['Metadatos']['C2'].value,367.8085)
        actual=pd.read_excel(BytesIO(data),sheet_name=1)
        assert_frame_equal(actual,table,check_exact=False,rtol=1e-12)
    def test_excel_empty_and_formula_literal(self):
        from io import BytesIO
        from openpyxl import load_workbook
        from weighted_view import build_excel
        b=build_excel({'Vacío':pd.DataFrame(columns=['n','pct']),'Etiquetas':pd.DataFrame({'label':['=1+1']})},{'modo':'ponderado'})
        w=load_workbook(BytesIO(b),data_only=False)
        self.assertEqual(w.worksheets[1].max_row,1)
        self.assertEqual(w.worksheets[2]['A2'].data_type,'s')
        self.assertEqual(w.worksheets[2]['A2'].value,'=1+1')

if __name__=="__main__": unittest.main()
