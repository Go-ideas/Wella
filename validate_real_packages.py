"""Local acceptance test for actual encrypted packages. Never commit the inputs.
Run from repository root:
python validate_real_packages.py OLD.goideas NEW.goideas
"""
import argparse
import getpass
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from secure_io import decrypt_sqlite_bytes, sqlite_connection_from_bytes
from engine import load_database_connection, MD_LABELS, executive_kpis, decision_stage_summary, maxdiff_compare, top_routes, shelf_priority, substitution_kpis, friction_summary
from weighted_view import weight_column, weights, neff, distribution, conditional, drivers, shelf, build_excel
from weighted_models import journey, shelf_conditional
from io import BytesIO

def load(path, password):
    con=sqlite_connection_from_bytes(decrypt_sqlite_bytes(path.read_bytes(),password))
    try:
        assert con.execute('pragma integrity_check').fetchone()[0]=='ok'
        return load_database_connection(con)[0]
    finally: con.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('old',type=Path); ap.add_argument('new',type=Path)
    args=ap.parse_args()
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.old,args.new)}
    password=getpass.getpass('Clave de acceso (no se guarda): ')
    old,new=(load(p,password) for p in (args.old,args.new))
    del password
    assert len(old)==401 and weight_column(old) is None
    assert len(new)==452 and weight_column(new) is not None
    originals=[x.copy(deep=True) for x in (old,new)]
    for d in (old,new):
        for name,sub in [('total',d),*d.groupby('producto')]:
            executive_kpis(sub); decision_stage_summary(sub); maxdiff_compare(sub,d)
            top_routes(sub); shelf_priority(sub); substitution_kpis(sub); friction_summary(sub)
            print('PASS original engine',len(d),name,len(sub))
    for name,sub in [('total',new),*new.groupby('producto')]:
        for col in ['edad_rango','sexo','nse','area_nielsen','cadena','producto','decision_1','decision_2','decision_3','sust_marca','sust_tono','sust_promocion','anaquel_1','anaquel_2','barrera_principal']:
            t=distribution(sub,col)
            assert t.empty or np.isclose(t.pct.sum(),100)
            assert t.n.sum()==sub[col].notna().sum()
        assert np.isclose(drivers(sub,MD_LABELS).score.sum(),100,atol=.02)
        j=journey(sub,new,simulations=1000)
        assert np.isclose(j.posterior_mean_pct.sum(),100)
        assert np.isclose(j.p_top1_pct.sum(),100)
        assert (j.n_eff_d3<=j.base_d3+1e-8).all()
        for first in sub.anaquel_1.dropna().unique():
            t=shelf_conditional(sub,first,new)
            assert np.isclose(t.prob_condicional.sum(),100)
        print('PASS weighted models',name,len(sub))
    age=distribution(new,'edad_rango').sort_values('edad_rango')
    np.testing.assert_allclose(age.pct.round(1),[9.7,21.0,28.9,26.0,14.5])
    assert np.isclose(neff(weights(new)),367.808469,atol=1e-5)
    pl=shelf(new,reps=300)
    assert np.isclose(pl.prob_estimada.sum(),100)
    meta={'modo':'ponderado','n':len(new),'n_eff':neff(weights(new)),'suma_pesos':weights(new).sum()}
    data=build_excel({'Edad':age,'Anaquel':pl},meta)
    for i,expected in enumerate([age,pl],1):
        actual=pd.read_excel(BytesIO(data),sheet_name=i)
        assert_frame_equal(actual,expected.reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-10)
    for d,original in zip((old,new),originals): assert_frame_equal(d,original)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    print('PASS SPSS age, Kish, bootstrap, Excel and unchanged encrypted packages')
    print('Numerical acceptance only; interactive upload and full historical output comparison remain separate.')
if __name__=='__main__': main()
