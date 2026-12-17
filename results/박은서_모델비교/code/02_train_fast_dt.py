"""모델별 자동 탐색. 사용법: 02_train.py <cache> <model> <총 후보 수>
결과는 results_<model>.jsonl에 후보마다 바로 저장되고, 다시 실행하면 이어서 진행한다.
random_state는 어디에도 설정하지 않는다."""
import sys, json, time, warnings, traceback
from pathlib import Path
import numpy as np, joblib
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

W = [None, 3, 5, 10, 20, 40, 80, "balanced"]   # 불량(1) 클래스 가중치, 정상은 1
P = lambda **k: k
SPACE = {
 "DT": dict(cls=DecisionTreeClassifier, fixed=dict(max_features="sqrt"), batch=1,
   grid=dict(max_depth=[3,5,7,10,14,20,30,None], min_samples_leaf=[1,5,10,20,50,100,300], class_weight=W, criterion=["gini","entropy"]),
   start=[P(max_depth=3,min_samples_leaf=100,class_weight=None,criterion="gini"),
          P(max_depth=5,min_samples_leaf=20,class_weight=20,criterion="gini"),
          P(max_depth=7,min_samples_leaf=50,class_weight=40,criterion="entropy"),
          P(max_depth=7,min_samples_leaf=100,class_weight=10,criterion="gini"),
          P(max_depth=5,min_samples_leaf=100,class_weight="balanced",criterion="gini"),
          P(max_depth=20,min_samples_leaf=5,class_weight=5,criterion="entropy"),
          P(max_depth=30,min_samples_leaf=20,class_weight=80,criterion="entropy")]),
 "RF": dict(cls=RandomForestClassifier, fixed=dict(n_jobs=-1), batch=1,
   grid=dict(n_estimators=[50,100,200], max_depth=[8,12,16,24,None], min_samples_leaf=[1,2,5,10,20,50], max_features=["log2","sqrt",0.06], class_weight=W),
   start=[P(n_estimators=100,max_depth=None,min_samples_leaf=1,max_features="sqrt",class_weight=None),
          P(n_estimators=100,max_depth=12,min_samples_leaf=20,max_features=0.06,class_weight=40),
          P(n_estimators=100,max_depth=None,min_samples_leaf=5,max_features=0.06,class_weight=20),
          P(n_estimators=100,max_depth=16,min_samples_leaf=10,max_features="sqrt",class_weight=80),
          P(n_estimators=100,max_depth=24,min_samples_leaf=50,max_features="sqrt",class_weight="balanced"),
          P(n_estimators=100,max_depth=None,min_samples_leaf=2,max_features="sqrt",class_weight=10)]),
 "ET": dict(cls=ExtraTreesClassifier, fixed=dict(n_jobs=-1), batch=1,
   grid=dict(n_estimators=[50,100,200], max_depth=[8,12,16,24,None], min_samples_leaf=[1,2,5,10,20,50], max_features=["log2","sqrt",0.06], class_weight=W),
   start=[P(n_estimators=100,max_depth=None,min_samples_leaf=1,max_features="sqrt",class_weight=None),
          P(n_estimators=100,max_depth=12,min_samples_leaf=20,max_features=0.06,class_weight=40),
          P(n_estimators=100,max_depth=None,min_samples_leaf=5,max_features=0.06,class_weight=20),
          P(n_estimators=100,max_depth=16,min_samples_leaf=10,max_features="sqrt",class_weight=80),
          P(n_estimators=100,max_depth=24,min_samples_leaf=50,max_features="sqrt",class_weight="balanced"),
          P(n_estimators=100,max_depth=None,min_samples_leaf=2,max_features="sqrt",class_weight=10)]),
 "HGB": dict(cls=HistGradientBoostingClassifier, fixed=dict(early_stopping=False), batch=1,
   grid=dict(learning_rate=[0.03,0.05,0.1,0.2], max_iter=[100,200,400], max_leaf_nodes=[15,31,63,127], min_samples_leaf=[20,50,100,300], l2_regularization=[0.0,1.0,10.0,50.0], class_weight=W),
   start=[P(learning_rate=0.1,max_iter=100,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=0.0,class_weight=None),
          P(learning_rate=0.1,max_iter=100,max_leaf_nodes=31,min_samples_leaf=50,l2_regularization=1.0,class_weight=20),
          P(learning_rate=0.05,max_iter=200,max_leaf_nodes=63,min_samples_leaf=100,l2_regularization=10.0,class_weight=40),
          P(learning_rate=0.1,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=10.0,class_weight=10),
          P(learning_rate=0.05,max_iter=100,max_leaf_nodes=127,min_samples_leaf=300,l2_regularization=50.0,class_weight=80),
          P(learning_rate=0.1,max_iter=100,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=0.0,class_weight="balanced")]),
 "LR": dict(cls=LogisticRegression, fixed=dict(solver="lbfgs", max_iter=500), batch=1,
   grid=dict(C=[1e-5,1e-4,1e-3,1e-2,1e-1,1.0,10.0], class_weight=W),
   start=[P(C=1.0,class_weight=None), P(C=1e-3,class_weight=20), P(C=1e-1,class_weight=40),
          P(C=1e-4,class_weight=10), P(C=1e-2,class_weight=80), P(C=1e-5,class_weight="balanced")]),
}

def metrics(y, pred):
    tp=int(((y==1)&pred).sum()); fn=int(((y==1)&~pred).sum()); fp=int(((y==0)&pred).sum()); tn=int(((y==0)&~pred).sum())
    d=dict(TP=tp,FN=fn,FP=fp,TN=tn); note=[]
    def ratio(a,b,name):
        if b==0: note.append(f"{name}: 분모 0으로 계산 불가"); return None
        return a/b
    d["recall"]=ratio(tp,tp+fn,"재현율"); d["fpr"]=ratio(fp,fp+tn,"오탐률")
    if tp+fn>0 and tp+fp==0:
        d["precision"]=0.0; d["f1"]=0.0; note.append("불량 예측 0건이라 정밀도와 F1을 0으로 기록")
    else:
        d["precision"]=ratio(tp,tp+fp,"정밀도"); d["f1"]=ratio(2*tp,2*tp+fp+fn,"F1")
    d["note"]="; ".join(note); return d

def cw(w): return {0:1,1:w} if isinstance(w,(int,float)) else w

class Preproc:
    """나무 계열: 결측(NaN) 그대로 사용. LR: Train 평균 대체 + Train 평균·표준편차 표준화."""
    def __init__(s, name): s.name=name
    def fit(s, X):
        if s.name=="LR":
            n=np.zeros(X.shape[1]); a=np.zeros(X.shape[1]); b=np.zeros(X.shape[1])
            blocks=[(i,min(i+50000,len(X))) for i in range(0,len(X),50000)]
            for i,j in blocks:
                c=X[i:j]; n+=(~np.isnan(c)).sum(0); a+=np.nansum(c,0,dtype=np.float64)
            s.mean=a/np.maximum(n,1)
            # 결측을 평균으로 대체한 뒤의 표준편차
            for i,j in blocks: b+=np.nansum((X[i:j].astype(np.float64)-s.mean)**2,0)
            sd=np.sqrt(b/len(X)); s.const=sd<1e-9; s.scale=np.where(s.const,1.0,sd)
        return s
    def transform(s, X):
        if s.name!="LR": return X
        out=np.empty(X.shape,np.float32)
        for i in range(0,len(X),50000):
            z=(X[i:i+50000].astype(np.float64)-s.mean)/s.scale; z[:,s.const]=0
            out[i:i+50000]=np.nan_to_num(z,nan=0.0)
        return out

def main():
    cache, name, total = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    work=Path(__file__).resolve().parent; S=SPACE[name]; G=S["grid"]
    log=work/f"results_{name}.jsonl"; bestf=cache/f"best_{name}.joblib"
    res=[json.loads(l) for l in open(log,encoding="utf-8")] if log.exists() else []
    Xtr=np.load(cache/"X_train.npy"); ytr=np.load(cache/"y_train.npy")
    Xva=np.load(cache/"X_val.npy"); yva=np.load(cache/"y_val.npy")
    pp=Preproc(name).fit(Xtr); Xtr=pp.transform(Xtr); Xva=pp.transform(Xva)
    key=lambda p: json.dumps(p,sort_keys=True)
    def best():
        b=None
        for r in res:
            if r["ok"] and r["f1"] is not None and (b is None or (r["f1"],r["recall"])>(b["f1"],b["recall"])): b=r
        return b
    def neighbours(c):
        out=[]
        for k,vals in G.items():
            i=vals.index(c[k])
            for d in (1,-1):
                if 0<=i+d<len(vals): out.append({**c,k:vals[i+d]})
        return out
    def next_batch():
        done={key(r["params"]) for r in res}
        todo=[p for p in S["start"] if key(p) not in done]
        if todo: return "넓은 탐색", todo
        # 상위 설정부터 한 항목만 한 칸 옮긴, 아직 실행하지 않은 조합
        ranked=sorted([r for r in res if r["ok"]], key=lambda r:(-r["f1"],-r["recall"],r["no"]))
        for r in ranked:
            c=[p for p in neighbours(r["params"]) if key(p) not in done]
            if c:
                np.random.shuffle(c)   # 시드 미설정
                return "주변 탐색", c
        return None, []
    def run(p):
        t=time.time()
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                m=S["cls"](**{**p,"class_weight":cw(p["class_weight"])},**S["fixed"]).fit(Xtr,ytr)
                pr=m.predict_proba(Xva)[:,list(m.classes_).index(1)]
            r=dict(ok=True,**metrics(yva,pr>=0.5),warnings=sorted({str(x.message)[:160] for x in w}))
            if name=="LR": r["n_iter"]=int(np.max(m.n_iter_))
            return r,m,time.time()-t
        except Exception as e:
            traceback.print_exc()
            return dict(ok=False,error=f"{type(e).__name__}: {e}"[:400]),None,time.time()-t
    while len(res)<total:
        stage,c=next_batch()
        if not c: print("탐색할 조합 없음"); break
        c=c[:min(6 if name=="DT" and stage=="넓은 탐색" else S["batch"],total-len(res))]
        outs=Parallel(n_jobs=len(c),backend="threading")(delayed(run)(p) for p in c) if len(c)>1 else [run(c[0])]
        for p,(r,m,sec) in zip(c,outs):
            old=best(); r={"no":len(res)+1,"stage":stage,"params":p,"seconds":round(sec,1),**r}
            res.append(r)
            if r["ok"] and best() is r: joblib.dump(dict(no=r["no"],params=p,model=m,preproc=pp),bestf)
            with open(log,"a",encoding="utf-8") as f: f.write(json.dumps(r,ensure_ascii=False)+"\n")
            print(name,r["no"],stage,p,f"{sec:.0f}s",{k:r.get(k) for k in("f1","recall","precision","TP","FP","error","n_iter")},flush=True)
        del outs
if __name__=="__main__": main()
