# Базовое решение: регулярные выражения + TF-IDF + LightGBM. Запуск из корня репозитория.
import pandas as pd,json,sys,numpy as np,re
sys.path.insert(0,'baseline')
from cand import *
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack
V=['Goods','Transport','Realty','Services']
def load(n):return pd.read_csv(f'data/{n}.csv',dtype=str,keep_default_na=False)
def build(d):
    F=[];L=[];R=[];meta=[]
    for i,r in enumerate(d.itertuples()):
        m=json.loads(r.payload);C={}
        nb=sum(not x['side'] for x in m)
        sv=[value(v) for x in m if x['side'] for v,_ in spans(x['text'])]
        for j,x in enumerate(m):
            if x['side']:continue
            for v,p in spans(x['text']):
                if len(v)<40: C[v]=(j,p)   # last occurrence
        if not C:continue
        vals={v:value(v) for v in C};mx=max(vals.values())
        bm=max(vals.values())
        for v,(j,p) in C.items():
            t=m[j]['text'];a=t[max(0,p-60):p];b=t[p+len(v):p+len(v)+40]
            prev=next((m[k]['text'] for k in range(j-1,-1,-1) if m[k]['side']),'')[-100:]
            nxt=next((m[k]['text'] for k in range(j+1,len(m)) if m[k]['side']),'')[:80]
            x=vals[v]
            F.append([V.index(r.vertical),x,np.log1p(x),x/(mx+1e-9),sum(o>x for o in vals.values()),len(C),len(v),len(v.split()),j,j/len(m),len(m)-j,nb,p,len(t),
                int(any(c.isdigit() for c in v)),int(bool(re.search('р|₽',v))),int(bool(re.search('тыс|т|к|k',v))),int(v.endswith('.')),
                max(sv,default=0)/(x+1),min(sv,default=0)/(x+1),int(x in sv),int(any(value(s)==x for s,_ in spans(prev))),int('?' in b),
                sum(v!=o and (v in o or o in v) for o in C),sum(v!=o and v in o for o in C)])
            L.append(f'{a} __P__ {b}'); R.append(f'{prev} __B__ {t[:200]} __S__ {nxt}')
            meta.append((i,v))
    return np.array(F),L,R,pd.DataFrame(meta,columns=['i','v'])
tr,va,te=load('train'),load('val'),load('test')
D={k:build(x) for k,x in zip(['tr','va','te'],[tr,va,te])}
y=lambda d,meta:(d.target.values[meta.i]==meta.v.values).astype(int)
F,L,R,M=D['tr'];Y=y(tr,M)
v1=TfidfVectorizer(analyzer='char',ngram_range=(1,4),min_df=3,sublinear_tf=True)
v2=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=3,sublinear_tf=True,max_features=150000)
X={'tr':hstack([v1.fit_transform(L),v2.fit_transform(R)]).tocsr()}
for k in ['va','te']:X[k]=hstack([v1.transform(D[k][1]),v2.transform(D[k][2])]).tocsr()
lr=lambda:LogisticRegression(C=4,max_iter=300,solver='liblinear')
gkf=GroupKFold(5);oof=np.zeros(len(Y))
for a,b in gkf.split(F,Y,M.i):oof[b]=lr().fit(X['tr'][a],Y[a]).predict_proba(X['tr'][b])[:,1]
full=lr().fit(X['tr'],Y)
S={'tr':oof,**{k:full.predict_proba(X[k])[:,1] for k in ['va','te']}}
def feats(k):
    f,_,_,m=D[k];s=pd.Series(S[k]);g=s.groupby(m.i)
    mx=g.transform('max')
    return np.column_stack([f,s,s/mx,mx-s,g.transform('sum'),g.rank(ascending=False)])
G=feats('tr')
P={k:0 for k in ['va','te']}
for seed in range(5):
    g=lgb.train(dict(objective='binary',learning_rate=.02,num_leaves=31,min_data_in_leaf=30,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=2,seed=seed,verbose=-1),lgb.Dataset(G,Y),1200)
    for k in P:P[k]=P[k]+g.predict(feats(k))/5
def predict(d,k,th):
    m=D[k][3].assign(p=P[k]);b=m.loc[m.groupby('i').p.idxmax()]
    out=np.array(['NONE']*len(d),dtype=object)
    for r in b.itertuples():
        if r.p>th[d.vertical.iat[r.i]]:out[r.i]=r.v
    return out
def f1(d,pred,v):
    s=d.vertical.values==v;t=d.target.values[s];p=pred[s]
    return 2*((t==p)&(p!='NONE')).sum()/((t!='NONE').sum()+(p!='NONE').sum())
grid=np.arange(.15,.75,.025)
th={v:max(grid,key=lambda t:f1(va,predict(va,'va',{x:t for x in V}),v)) for v in V}
for name,t in [('порог 0.4',{v:.4 for v in V}),('подобранные пороги',th)]:
    p=predict(va,'va',t);s=[f1(va,p,v) for v in V]
    print(name,{v:round(x,4) for v,x in zip(V,s)},'macro',round(np.mean(s),4))
ok=set(map(tuple,D['va'][3][y(va,D['va'][3])==1].values));print('покрытие кандидатами val',len(ok)/(va.target!='NONE').sum())
print(th)
th={v:float(.5*th[v]+.5*.4) for v in V}
out=pd.DataFrame({'chat_id':te.chat_id,'target_price':predict(te,'te',th)})
out.to_csv('baseline/answer_baseline.csv',index=False,encoding='utf-8')
assert len(out)==len(te) and out.chat_id.is_unique and (out.target_price!='').all()
print(len(out),(out.target_price!='NONE').groupby(te.vertical).mean().round(3).to_dict())
