"""Opt-in weighted analysis; never mutates the uploaded dataframe."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def weight_column(df):
    cols = [c for c in ('weight', 'PONDERAD') if c in df]
    if not cols:
        return None
    arrays = [pd.to_numeric(df[c], errors='coerce').to_numpy(float) for c in cols]
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in arrays):
        raise ValueError('Ponderadores inválidos')
    if len(arrays) == 2 and not np.allclose(arrays[0], arrays[1], rtol=1e-9, atol=1e-12):
        raise ValueError('Las dos columnas de ponderación no coinciden')
    return cols[0]


def weights(df):
    return pd.to_numeric(df[weight_column(df)], errors='raise').astype(float)


def neff(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum()**2 / np.dot(w, w)) if len(w) and np.dot(w, w) else 0.


def distribution(df, cols):
    cols = [cols] if isinstance(cols, str) else list(cols)
    d = df.dropna(subset=cols).copy()
    d['_w'] = weights(d)
    d['_w2'] = d['_w']**2
    t = d.groupby(cols, dropna=False).agg(n=('_w','size'), masa=('_w','sum'), suma_w2=('_w2','sum')).reset_index()
    t['pct'] = 100*t.masa/d['_w'].sum() if len(d) else np.nan
    t['n_eff'] = t.masa**2/t.suma_w2
    return t.drop(columns='suma_w2').sort_values('pct', ascending=False).reset_index(drop=True)


def drivers(df, labels):
    rows=[]
    for c,label in labels.items():
        d=df.dropna(subset=[c]); w=weights(d)
        rows.append((label,float(np.average(d[c],weights=w)) if len(d) else np.nan,len(d),neff(w)))
    return pd.DataFrame(rows,columns=['driver','score','n','n_eff']).sort_values('score',ascending=False)


def conditional(df, prefix, next_col):
    d=df.dropna(subset=list(prefix)+[next_col]); t=distribution(d,list(prefix)+[next_col])
    t['pct_condicional']=100*t.masa/t.groupby(list(prefix)).masa.transform('sum')
    return t


def fit_pl(df, options=None):
    d=df.dropna(subset=['anaquel_1','anaquel_2']); d=d[d.anaquel_1!=d.anaquel_2]
    opts=list(options) if options is not None else sorted(set(d.anaquel_1)|set(d.anaquel_2))
    if not len(d) or len(opts)<2: raise ValueError('Base insuficiente para Plackett-Luce')
    idx={v:i for i,v in enumerate(opts)}; a=d.anaquel_1.map(idx).to_numpy(int); b=d.anaquel_2.map(idx).to_numpy(int)
    w=weights(d).to_numpy(); w=w/w.sum()*neff(w)
    def objective(x):
        u=np.r_[x,0.]; p=np.exp(u-u.max()); p=p/p.sum()
        return -np.dot(w,np.log(p[a])+np.log(p[b])-np.log1p(-p[a]))+1e-6*np.dot(u,u)
    fit=minimize(objective,np.zeros(len(opts)-1),method='L-BFGS-B',bounds=[(-18,18)]*(len(opts)-1))
    if not fit.success: raise ValueError('Plackett-Luce no convergió')
    u=np.r_[fit.x,0.]; p=np.exp(u-u.max()); return opts,p/p.sum()


def shelf(df, reps=300, seed=20261001):
    d=df.dropna(subset=['anaquel_1','anaquel_2']); d=d[d.anaquel_1!=d.anaquel_2].reset_index(drop=True)
    opts,p=fit_pl(d); rng=np.random.default_rng(seed)
    boot=np.array([fit_pl(d.iloc[rng.integers(0,len(d),len(d))],opts)[1] for _ in range(reps)])
    ranks=np.argsort(np.argsort(-boot,axis=1),axis=1)+1
    relative=100*p/p.max(); consistency=100*(len(opts)-ranks.mean(axis=0))/(len(opts)-1)
    score=.65*relative+.35*consistency
    return pd.DataFrame({'organizacion':opts,'prob_estimada':100*p,'ic_bajo':100*np.quantile(boot,.025,axis=0),'ic_alto':100*np.quantile(boot,.975,axis=0),'estabilidad_top1':100*(ranks==1).mean(axis=0),'nivel_recomendacion':100*score/score.max(),'n':len(d),'n_eff':neff(weights(d))}).sort_values('nivel_recomendacion',ascending=False)


def render(df, filter_columns, labels):
    import streamlit as st
    from io import BytesIO
    st.title('Wella | Lectura ponderada')
    st.caption('Vista independiente · pesos originales · sin modificar el archivo')
    d=df.copy()
    for c in filter_columns:
        selected=st.sidebar.multiselect(c,sorted(df[c].dropna().unique()),key='weighted_'+c)
        if selected: d=d[d[c].isin(selected)]
    if d.empty: st.warning('Sin entrevistas para esta selección'); return
    n=len(d); eff=neff(weights(d)); c1,c2,c3=st.columns(3)
    c1.metric('Base real',n); c2.metric('Base efectiva',f'{eff:.1f}'); c3.metric('Suma de pesos',f'{weights(d).sum():.2f}')
    if min(n,eff)<30: st.warning('Base insuficiente para reportar porcentajes.'); return
    if min(n,eff)<100: st.warning('Lectura exploratoria o direccional: interpretar con cautela.')
    tabs=st.tabs(['Resumen','Decisión','MaxDiff HB','Sustitución','Anaquel']); tables={}
    def show(name,t):
        tables[name]=t; st.subheader(name); st.dataframe(t,hide_index=True,use_container_width=True)
    with tabs[0]:
        for c in ['producto','decision_validacion','facilidad_encontrar']: show(c,distribution(d,c))
        st.caption('Perfil de la selección: n = entrevistas reales; masa = frecuencia ponderada exacta; pct = porcentaje válido; n_eff = base efectiva de cada fila.')
        for c, title in [('edad_rango','G2a - Rango de edad'),('sexo','G1 - Sexo'),('area_nielsen','G4a - Área Nielsen'),('nse','G5 - NSE'),('cadena','F7 - Cadena')]:
            t = distribution(d,c)
            if c == 'edad_rango':
                t = t.sort_values(c).reset_index(drop=True)
                t['pct_acumulado'] = t.pct.cumsum()
            show(title,t)
    with tabs[1]:
        for c in ['decision_1','decision_2','decision_3']: show(c,distribution(d,c))
        show('Rutas D1 D2 D3',distribution(d,['decision_1','decision_2','decision_3']))
        show('D2 dado D1',conditional(d,['decision_1'],'decision_2'))
        show('D3 dado D1 D2',conditional(d,['decision_1','decision_2'],'decision_3'))
        st.caption('Probabilidades observadas ponderadas; distintas de las estimaciones modeladas.')
        if st.checkbox('Estimar journey bayesiano ponderado',key='weighted_journey'):
            from weighted_models import journey
            try:
                st.caption('Modelo empírico-bayesiano con pseudoconteos ajustados a Kish por nodo e intervalos de credibilidad del 90%.')
                show('Journey bayesiano ponderado',journey(d,df))
            except ValueError as exc: st.warning(str(exc))
    with tabs[2]:
        t=drivers(d,labels).merge(drivers(df,labels)[['driver','score']].rename(columns={'score':'total'}),on='driver'); t['delta']=t.score-t.total
        show('MaxDiff HB ponderado',t); st.bar_chart(t.set_index('driver')[['score','total']])
    with tabs[3]:
        for c in ['sust_marca','sust_tono','sust_promocion']:
            t=distribution(d,c)
            size=st.number_input('Compradores simulados',min_value=1,max_value=1000000,value=1000,key='weighted_sim_'+c)
            if t.empty:
                st.info('Sin respuestas válidas para este escenario.')
                t['esperados']=pd.Series(dtype=int)
            else:
                expected=t.pct.to_numpy()*size/100
                whole=np.floor(expected).astype(int)
                order=np.argsort(-(expected-whole))
                whole[order[:int(size-whole.sum())]]+=1
                t['esperados']=whole
            show(c,t)
    with tabs[4]:
        show('Primera prioridad',distribution(d,'anaquel_1')); show('Segunda prioridad',distribution(d,'anaquel_2')); show('Prioridad condicional observada',conditional(d,['anaquel_1'],'anaquel_2')); show('Barreras',distribution(d,'barrera_principal'))
        opts=sorted(set(d.anaquel_1.dropna())|set(d.anaquel_2.dropna()))
        if len(opts)>1:
            from weighted_models import shelf_conditional
            first=st.selectbox('Primera organización del anaquel',opts,key='weighted_shelf_first')
            try:
                st.caption('Estimación condicional suavizada; las ramas con menos de 30 casos reales o efectivos son exploratorias.')
                show('Modelo condicional ponderado',shelf_conditional(d,first,df))
            except ValueError as exc: st.warning(str(exc))
        if st.checkbox('Estimar Plackett-Luce ponderado y bootstrap (300 réplicas)',key='weighted_pl'):
            try: show('Plackett-Luce',shelf(d))
            except ValueError as exc: st.warning(str(exc))
    import zipfile
    buf=BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('metadatos.csv',pd.DataFrame([{'modo':'ponderado','n':n,'n_eff':eff,'suma_pesos':weights(d).sum()}]).to_csv(index=False))
        for name,t in tables.items(): z.writestr(name+'.csv',t.to_csv(index=False))
    st.download_button('Exportar resultados ponderados (CSV ZIP)',buf.getvalue(),'Wella_ponderado.zip','application/zip')
    excel_bytes=build_excel(tables,{'modo':'ponderado','n':n,'n_eff':eff,'suma_pesos':weights(d).sum()})
    st.download_button('Exportar resultados ponderados (Excel)',excel_bytes,'Wella_ponderado.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


def build_excel(tables,metadata):
    from openpyxl.utils import get_column_letter
    import re
    from io import BytesIO
    excel=BytesIO()
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        pd.DataFrame([metadata]).to_excel(writer,sheet_name='Metadatos',index=False)
        for i,(name,t) in enumerate(tables.items(),1):
            sheet=f'{i:02d}_'+re.sub(r'[^A-Za-z0-9 _-]','_',name)[:27]
            t.to_excel(writer,sheet_name=sheet,index=False)
        for ws in writer.sheets.values():
            ws.freeze_panes='A2'
            ws.auto_filter.ref=ws.dimensions
            for j,col in enumerate(ws.columns,1):
                ws.column_dimensions[get_column_letter(j)].width=min(60,max(14,max(len(str(cell.value or '')) for cell in col)+2))
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value,str) and cell.value.startswith('='):
                        cell.data_type='s'
                    if isinstance(cell.value,float): cell.number_format='0.0000'
    return excel.getvalue()
