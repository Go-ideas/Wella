"""Independent weighted empirical-Bayes extensions; no changes to legacy models."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from weighted_view import weights, neff
from bayesian_journey import (SequentialBayesConfig, SequentialBayesFit,
    _estimate_kappa, _normalize_on_allowed, posterior_route_summary)

STAGES = ['decision_1','decision_2','decision_3']

def prepare(df):
    d=df.dropna(subset=STAGES).copy()
    for c in STAGES: d[c]=d[c].astype(str).str.strip()
    return d[(d[STAGES[0]]!=d[STAGES[1]]) & (d[STAGES[0]]!=d[STAGES[2]]) & (d[STAGES[1]]!=d[STAGES[2]])]

def counts(d,col,cats):
    w=weights(d)
    if not len(d): return np.zeros(len(cats))
    mass=w.groupby(d[col]).sum().reindex(cats,fill_value=0).to_numpy(float)
    return mass/mass.sum()*neff(w)

def fit_weighted(df,reference=None,config=None):
    cfg=config or SequentialBayesConfig(simulations=5000)
    d=prepare(df)
    if d.empty: raise ValueError('Sin rutas completas válidas')
    ref=prepare(reference) if reference is not None else d
    if ref.empty: ref=d
    cats=sorted(set().union(*(set(x[c]) for x in (d,ref) for c in STAGES)))
    k=len(cats)
    if k<3: raise ValueError('Se requieren tres criterios distintos')
    def group(col, sub, ref_candidates, excluded):
        allowed=np.array([c not in excluded for c in cats])
        obs=counts(sub,col,cats)
        prior=np.zeros(k)
        for rr in ref_candidates:
            prior=counts(rr,col,cats)
            if prior[allowed].sum()>0: break
        prior=_normalize_on_allowed(prior+allowed*1e-6,allowed)
        return obs,prior,allowed
    g1=group(STAGES[0],d,[ref],[])
    groups2={}; groups3={}
    for a in cats:
        ds=d[d[STAGES[0]]==a]; rs=ref[ref[STAGES[0]]==a]
        groups2[a]=group(STAGES[1],ds,[rs,ref],[a])
        for b in cats:
            if a==b: continue
            groups3[a,b]=group(STAGES[2],ds[ds[STAGES[1]]==b],[rs[rs[STAGES[1]]==b],rs,ref],[a,b])
    k1=_estimate_kappa([g1],cfg.prior_grid)
    k2=_estimate_kappa(list(groups2.values()),cfg.prior_grid)
    k3=_estimate_kappa(list(groups3.values()),cfg.prior_grid)
    def alpha(g,kap): return np.where(g[2],g[0]+kap*g[1],0.)
    return SequentialBayesFit(cats,alpha(g1,k1),
        {a:alpha(g,k2) for a,g in groups2.items()},
        {a:alpha(g,k3) for a,g in groups3.items()},
        g1[0],{a:g[0] for a,g in groups2.items()},
        {a:g[0] for a,g in groups3.items()},
        {'d1':k1,'d2':k2,'d3':k3},len(d),{'n_eff':neff(weights(d))},cfg)

def journey(df,reference=None,simulations=5000):
    fit=fit_weighted(df,reference,SequentialBayesConfig(simulations=simulations))
    t=posterior_route_summary(fit,simulations=simulations)
    d=prepare(df)
    real2=d.groupby(STAGES[0]).size()
    real3=d.groupby(STAGES[:2]).size()
    t['base_d2']=t['first'].map(real2).fillna(0).astype(int)
    t['base_d3']=[real3.get((a,b),0) for a,b in zip(t['first'],t['second'])]
    t['n_eff_d1']=fit.qa['n_eff']
    t['n_eff_d2']=[fit.stage2_counts[a].sum() for a in t['first']]
    t['n_eff_d3']=[fit.stage3_counts[a,b].sum() for a,b in zip(t['first'],t['second'])]
    t['lectura']=np.where(t[['base_d2','base_d3','n_eff_d2','n_eff_d3']].min(axis=1)<30,'Exploratoria / modelada','Modelada')
    return t

def shelf_conditional(df,first,reference=None,strength=8.):
    def clean(x):
        x=x.dropna(subset=['anaquel_1','anaquel_2']).copy()
        return x[x.anaquel_1!=x.anaquel_2]
    d=clean(df); ref=clean(reference) if reference is not None else d
    opts=sorted((set(d.anaquel_1)|set(d.anaquel_2)|set(ref.anaquel_1)|set(ref.anaquel_2))-{first})
    if not opts: raise ValueError('Sin alternativas de anaquel')
    sub=d[d.anaquel_1==first]
    prior=counts(ref[ref.anaquel_1==first],'anaquel_2',opts)
    if not prior.sum(): prior=counts(ref,'anaquel_2',opts)
    prior=(prior+1e-6)/(prior+1e-6).sum()
    obs=counts(sub,'anaquel_2',opts)
    alpha=obs+strength*prior
    p=alpha/alpha.sum()
    low=beta.ppf(.025,alpha,np.maximum(alpha.sum()-alpha,1e-9))
    high=beta.ppf(.975,alpha,np.maximum(alpha.sum()-alpha,1e-9))
    if len(opts)==1: low=high=np.ones(1)
    return pd.DataFrame({'organizacion':opts,'prob_condicional':100*p,'ic_bajo':100*low,'ic_alto':100*high,'n_rama':len(sub),'n_eff':neff(weights(sub))}).sort_values('prob_condicional',ascending=False)
