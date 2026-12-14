from pathlib import Path
from hashlib import sha256
import json
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.optimize import root
from scipy.special import expit, logit
from scipy.stats import gaussian_kde
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIGEST = 'd540c390007ace9c794ba86852af26d0b97524f0f7734468c355d184cd8e4734'
SEEDS = [8101, 8102, 8103, 8104, 8105]
GRID = [.01, .1, 1, 10]
CLINICAL = ['age','male','smoking','alcohol','displaced','pauwels_III','angle','diabetes']
BLOCK = ['AP_span_ratio','AK_relative','AL_relative']
SPECS = {'B1_V43': CLINICAL, 'BG_V43': CLINICAL + BLOCK}

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def save(table, relative):
    pd.DataFrame(table).to_csv(OUT / (relative + '.csv'), index=False, encoding='utf-8-sig')

def norm(series):
    return pd.to_numeric(series.map(lambda x: re.sub(r'(?<=\d)[,，]\s*(?=\d)', '.', x.strip()) if isinstance(x,str) else x), errors='coerce')

def firth(frame, terms):
    y=frame.ONFH.to_numpy()
    x=np.column_stack([np.ones(len(frame)), *(frame[t].to_numpy() for t in terms)])
    def score(b, components=False):
        prob=expit(x@b)
        weight=np.maximum(prob*(1-prob),1e-12)
        inv=np.linalg.inv(x.T@(weight[:,None]*x))
        leverage=weight*np.einsum('ij,jk,ik->i',x,inv,x)
        individual=x*(y-prob+leverage*(.5-prob))[:,None]
        return individual if components else individual.sum(axis=0)
    result=root(score,np.zeros(x.shape[1]),tol=1e-9)
    assert np.max(np.abs(score(result.x))) < 1e-6
    cols=np.eye(x.shape[1])*1e-5
    jac=np.column_stack([(score(result.x+c)-score(result.x-c))/2e-5 for c in cols])
    bread=np.linalg.inv(jac)
    by_cluster=pd.DataFrame(score(result.x,True)).groupby(frame.patient_cluster.to_numpy()).sum().to_numpy()
    se=np.sqrt(np.diag(bread@(by_cluster.T@by_cluster)@bread.T))
    return np.exp([result.x[1],result.x[1]-1.96*se[1],result.x[1]+1.96*se[1]])

def clinical(d, source):
    rows=[]
    for term in [*CLINICAL,'hypertension','glucocorticoid']:
        cov = [v for v in ['age','male','displaced'] if v!=term]
        for label, adj in [('Unadjusted',[]),('Adjusted',cov)]:
            x=d[['ONFH','patient_cluster',term,*adj]].dropna().copy()
            x[term] /= 10 if term in ['age','angle'] else 1
            cases=int(x.ONFH.sum())
            exposed=int(x[term].eq(1).sum()) if term not in ['age','angle'] else None
            exposed_cases=int(x.loc[x[term].eq(1),'ONFH'].sum()) if exposed is not None else None
            rows.append([source,term,'per 10 units' if term in ['age','angle'] else '1 vs 0',label,', '.join(adj),len(x),cases,exposed,exposed_cases,*firth(x,[term,*adj])])
    save(pd.DataFrame(rows,columns=['Source','Exposure','Unit','Model','Adjustment','Hips','Events','Exposed','Exposed events','OR','Lower','Upper']),f'03_CLINICAL_RISK/V43_FINAL_CLINICAL_ASSOCIATION/Risk_{source}')

def estimator(cols, c=1):
    return make_pipeline(ColumnTransformer([('index_predictors',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),cols)]),
                         LogisticRegression(C=c,max_iter=1500))

def metric(y,p):
    return np.array([roc_auc_score(y,p),average_precision_score(y,p),log_loss(y,p),brier_score_loss(y,p)])

def profile(frame, label, reps):
    names=['AUROC','AP','Log loss','Brier']
    keys = list(SPECS)
    first=frame[keys[0]].reset_index(drop=True)
    ref=first[['study_episode_id','ONFH','patient_cluster']]
    assert frame[keys[1]].reset_index(drop=True)[ref.columns].equals(ref)
    ids=[g.index.to_numpy() for _,g in first.groupby('patient_cluster')]
    y=first.ONFH.to_numpy()
    probs=[frame[k].Score.to_numpy() for k in keys]
    rng=np.random.default_rng(86431)
    estimates=[metric(y,p) for p in probs]
    draws=[]
    while len(draws)<reps:
        i=np.concatenate([ids[j] for j in rng.integers(len(ids),size=len(ids))])
        if y[i].min()!=y[i].max():
            draws.append([metric(y[i],p[i]) for p in probs])
    arr=np.array(draws)
    results=[]
    for n,est,a in zip([*keys,'Delta BG - B1'],[*estimates,estimates[1]-estimates[0]],[arr[:,0],arr[:,1],arr[:,1]-arr[:,0]]):
        for j,k in enumerate(names):
            results.append([label,n,k,est[j],*np.quantile(a[:,j],[.025,.975])])
    for n,p in zip(keys,probs):
        a=pd.DataFrame({'y':y,'score':logit(np.clip(p,1e-8,1-1e-8)),'cluster':first.patient_cluster})
        for term,formula,offset in [('Calibration-in-the-large','y ~ 1',a.score),('Calibration slope','y ~ score',None)]:
            import statsmodels.api as sm
            fit=smf.glm(formula,a,family=sm.families.Binomial(),offset=offset).fit(cov_type='cluster',cov_kwds={'groups':a.cluster})
            results.append([label,n,term,fit.params.iloc[-1],*fit.conf_int().iloc[-1]])
    return pd.DataFrame(results,columns=['Dataset','Model','Metric','Estimate','Lower','Upper'])
