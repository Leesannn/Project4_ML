"""Bosch three-file sklearn benchmark. Run: python train_validate.py --data-dir PATH.

No test data or old experiment cache is used. Id is a join key, never a feature.
All learned feature selection/encoders/imputers use only the training interval.
"""
import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
CHUNK = 20000

def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)

def locate(root, name):
    p = root / name
    return p / name if p.is_dir() else p

def groups(columns):
    result = {}
    for c in columns:
        result.setdefault(c.rsplit('_', 1)[0], []).append(c)
    return result

def prepare(root, out):
    paths = {k: locate(root, 'train_' + k + '.csv') for k in ('numeric', 'date', 'categorical')}
    labels = pd.read_csv(paths['numeric'], usecols=['Id', 'Response'], dtype={'Id':'int32','Response':'uint8'})
    ids, y = labels.Id.to_numpy(), labels.Response.to_numpy()
    assert len(np.unique(ids)) == len(ids) and set(np.unique(y)) == {0, 1}
    n = len(ids)
    np.save(out/'ids.npy', ids)
    np.save(out/'y.npy', y)
    # Read every date column; aggregate within each station, retaining missingness.
    dcols = list(pd.read_csv(paths['date'], nrows=0).columns.drop('Id'))
    dg = groups(dcols)
    names = [s + '_' + stat for s in dg for stat in ('first','last','count')]
    date = np.lib.format.open_memmap(out/'date.npy', mode='w+', dtype='float32', shape=(n,len(names)+3))
    starts, ends = np.empty(n, 'float32'), np.empty(n, 'float32')
    offset = 0
    for df in pd.read_csv(paths['date'], chunksize=CHUNK, dtype={'Id':'int32',**dict.fromkeys(dcols,'float32')}):
        stop = offset+len(df)
        assert np.array_equal(ids[offset:stop], df.Id.to_numpy()), 'date Id mismatch'
        a = df[dcols].to_numpy()
        first, last = np.fmin.reduce(a, axis=1), np.fmax.reduce(a, axis=1)
        starts[offset:stop], ends[offset:stop] = first, last
        values = []
        for cols in dg.values():
            z = df[cols].to_numpy()
            values.extend([np.fmin.reduce(z, axis=1)-first, np.fmax.reduce(z,axis=1)-first, np.isfinite(z).sum(axis=1)])
        date[offset:stop] = np.column_stack(values+[first,last-first,np.isfinite(a).sum(axis=1)])
        offset = stop
        if offset % 200000 == 0: log(f'date {offset:,}/{n:,}')
    assert offset == n
    names += ['product_start','product_duration','date_record_count']
    known = np.isfinite(starts) & np.isfinite(ends)
    cut1, cut2 = np.quantile(starts[known], [.6,.8], method='higher')
    split = np.full(n, -1, 'int8')
    split[known & (starts < cut1) & (ends < cut1)] = 0
    split[known & (starts >= cut1) & (starts < cut2) & (ends < cut2)] = 1
    split[known & (starts >= cut2)] = 2
    np.save(out/'split.npy',split)
    tr = split == 0
    # Stream all numeric columns. Select with training-only standardized class differences,
    # both measurement values (zero filled for screening) and missingness.
    nc = list(pd.read_csv(paths['numeric'], nrows=0).columns.drop(['Id','Response']))
    sums = np.zeros((2,len(nc))); squares=sums.copy(); present=sums.copy()
    offset=0
    for df in pd.read_csv(paths['numeric'], chunksize=CHUNK, dtype={'Id':'int32','Response':'uint8',**dict.fromkeys(nc,'float32')}):
        stop=offset+len(df)
        assert np.array_equal(ids[offset:stop],df.Id.to_numpy())
        assert np.array_equal(y[offset:stop],df.Response.to_numpy())
        a=df[nc].to_numpy()
        for cls in (0,1):
            z=a[tr[offset:stop] & (y[offset:stop]==cls)].astype('float64')
            present[cls]+=np.isfinite(z).sum(axis=0)
            z=np.nan_to_num(z)
            sums[cls]+=z.sum(axis=0); squares[cls]+=(z*z).sum(axis=0)
        offset=stop
        if offset % 200000==0: log(f'numeric screen {offset:,}/{n:,}')
    assert offset == n
    counts=np.bincount(y[tr],minlength=2)[:,None]
    means=sums/counts; variance=np.maximum(squares/counts-means*means,0)
    value_score=np.abs(means[1]-means[0])/np.sqrt(variance[0]/counts[0]+variance[1]/counts[1]+1e-20)
    rate=present/counts
    missing_score=np.abs(rate[1]-rate[0])/np.sqrt((rate*(1-rate)/counts).sum(axis=0)+1e-20)
    rank=np.maximum(value_score,missing_score)
    selected=np.argsort(-rank,kind='stable')[:160]
    selected=np.sort(selected)
    use=[nc[i] for i in selected]
    pd.DataFrame({'feature':nc,'screening_score':rank,'selected':[i in selected for i in range(len(nc))]}).to_csv(out/'numeric_screening.csv',index=False)
    num=np.lib.format.open_memmap(out/'numeric.npy',mode='w+',dtype='float32',shape=(n,len(use)))
    offset=0
    for df in pd.read_csv(paths['numeric'],usecols=['Id',*use],chunksize=CHUNK,dtype={'Id':'int32',**dict.fromkeys(use,'float32')}):
        stop=offset+len(df); assert np.array_equal(ids[offset:stop],df.Id.to_numpy())
        num[offset:stop]=df[use].to_numpy(); offset=stop
    assert offset==n
    # All categorical columns contribute station record counts; deterministic representative
    # columns retain actual category values, encoded using the training interval only.
    cc=list(pd.read_csv(paths['categorical'],nrows=0).columns.drop('Id'))
    cg=groups(cc)
    reps=[cols[i] for cols in cg.values() for i in np.unique(np.linspace(0,len(cols)-1,min(3,len(cols))).round().astype(int))]
    cat_counts=np.lib.format.open_memmap(out/'cat_counts.npy',mode='w+',dtype='float32',shape=(n,len(cg)))
    parts=[]; offset=0
    for df in pd.read_csv(paths['categorical'],chunksize=CHUNK,dtype={'Id':'int32',**dict.fromkeys(cc,'str')}):
        stop=offset+len(df); assert np.array_equal(ids[offset:stop],df.Id.to_numpy()), 'categorical Id mismatch'
        cat_counts[offset:stop]=np.column_stack([df[cols].notna().sum(axis=1) for cols in cg.values()])
        parts.append(df[reps]); offset=stop
        if offset % 200000==0: log(f'categorical {offset:,}/{n:,}')
    assert offset==n
    cat=pd.concat(parts,ignore_index=True); del parts
    enc=OrdinalEncoder(max_categories=64,handle_unknown='use_encoded_value',unknown_value=np.nan,encoded_missing_value=np.nan,dtype=np.float32)
    enc.fit(cat.loc[tr].to_numpy(dtype=object,na_value=np.nan))
    encoded=np.lib.format.open_memmap(out/'categorical.npy',mode='w+',dtype='float32',shape=cat.shape)
    for i in range(0,n,CHUNK):
        encoded[i:i+CHUNK]=enc.transform(cat.iloc[i:i+CHUNK].to_numpy(dtype=object,na_value=np.nan))
    joblib.dump(enc,out/'category_encoder.joblib')
    del cat; gc.collect()
    full_names=use+names+[s+'_categorical_count' for s in cg]+reps
    raw=np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype='float32',shape=(n,len(full_names)))
    for i in range(0,n,CHUNK):
        raw[i:i+CHUNK]=np.column_stack([num[i:i+CHUNK],date[i:i+CHUNK],cat_counts[i:i+CHUNK],encoded[i:i+CHUNK]])
    # Remove constant columns, but preserve presence/absence signals in constant measured values.
    lo=np.full(raw.shape[1],np.inf); hi=np.full(raw.shape[1],-np.inf); seen=np.zeros(raw.shape[1],int)
    for i in range(0,n,CHUNK):
        z=np.asarray(raw[i:i+CHUNK])[tr[i:i+CHUNK]]
        finite=np.isfinite(z)
        lo=np.minimum(lo,np.min(z,axis=0,where=finite,initial=np.inf))
        hi=np.maximum(hi,np.max(z,axis=0,where=finite,initial=-np.inf)); seen+=finite.sum(axis=0)
    keep=(seen>0)&((lo<hi)|(seen<tr.sum()))
    presence=(lo==hi)&(seen>0)&(seen<tr.sum())
    cat_start=len(use)+len(names)+len(cg)
    categorical=np.arange(raw.shape[1])>=cat_start
    for i in range(0,n,CHUNK): raw[i:i+CHUNK,presence]=np.isfinite(raw[i:i+CHUNK,presence])
    metadata={'sources':{k:str(v) for k,v in paths.items()},'source_stats':{k:{'bytes':v.stat().st_size,'mtime_ns':v.stat().st_mtime_ns} for k,v in paths.items()},
        'rows':n,'defects':int(y.sum()),'cutoffs':[float(cut1),float(cut2)],
        'numeric_input_columns':len(nc),'date_input_columns':len(dcols),'categorical_input_columns':len(cc),
        'numeric_selected':use,'categorical_representatives':reps,'raw_feature_names':full_names,
        'keep_indices':np.flatnonzero(keep).tolist(),'presence_indices':np.flatnonzero(presence).tolist(),
        'feature_names':[s for s,k in zip(full_names,keep) if k],
        'categorical_mask':(categorical[keep]&~presence[keep]).tolist(),
        'splits':{name:{'rows':int((split==i).sum()),'defects':int(y[split==i].sum())} for i,name in enumerate(['train','validation','holdout'])},
        'excluded_rows':int((split<0).sum()),'seed':SEED}
    raw.flush()
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    log('Feature preparation complete: '+str(len(metadata['feature_names']))+' features')

def threshold_mcc(y,p):
    order=np.argsort(-p,kind='stable'); yy=y[order]; pp=p[order]
    end=np.r_[np.flatnonzero(pp[1:]!=pp[:-1]),len(pp)-1]
    tp=np.cumsum(yy,dtype='float64')[end]; fp=end+1-tp
    fn=yy.sum()-tp; tn=len(yy)-yy.sum()-fp
    den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=np.divide(tp*tn-fp*fn,den,out=np.zeros_like(tp),where=den>0)
    i=np.argmax(mcc)
    return float(pp[end[i]]),float(mcc[i])

def metrics(y,p,t):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'ap':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),
        'mcc':float(matthews_corrcoef(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),
        'accuracy':float(accuracy_score(y,pred)),'threshold':float(t),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def train(out, resume_models=False):
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    raw=np.load(out/'features.npy',mmap_mode='r'); y=np.load(out/'y.npy'); split=np.load(out/'split.npy')
    keep=meta['keep_indices']; cat=np.array(meta['categorical_mask'])
    xtr=np.asarray(raw[split==0][:,keep]); xv=np.asarray(raw[split==1][:,keep]); ytr=y[split==0]; yv=y[split==1]
    # Protect histogram binning from almost-constant continuous columns whose
    # rare second value may be absent from sklearn's internal binning sample.
    stable=[]
    for i in range(xtr.shape[1]):
        if cat[i]:
            stable.append(i)
            continue
        v=xtr[np.isfinite(xtr[:,i]),i]
        _,counts=np.unique(v,return_counts=True)
        if len(counts)>1 and counts.sum()-counts.max()>=200:
            stable.append(i)
    meta['boosting_keep_indices']=stable
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    def boosted(**params):
        return make_pipeline(ColumnTransformer([('stable','passthrough',stable)],remainder='drop'),
            HistGradientBoostingClassifier(categorical_features=cat[stable],early_stopping=False,random_state=SEED,**params))
    log(f'Train={len(ytr):,}, validation={len(yv):,}; all training rows retained')
    candidates={
        'Dummy':DummyClassifier(strategy='prior'),
        'Linear_SGD':make_pipeline(SimpleImputer(strategy='constant',fill_value=0,add_indicator=True),StandardScaler(),
            SGDClassifier(loss='log_loss',class_weight='balanced',alpha=.001,max_iter=40,tol=1e-3,random_state=SEED)),
        'ExtraTrees':make_pipeline(SimpleImputer(strategy='constant',fill_value=-999,add_indicator=True),
            ExtraTreesClassifier(n_estimators=100,max_depth=18,min_samples_leaf=8,max_features='sqrt',class_weight='balanced',n_jobs=8,random_state=SEED)),
        'HistGB':boosted(max_iter=140,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=5),
        'HistGB_balanced':boosted(max_iter=140,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=120,l2_regularization=10,class_weight='balanced')}
    results={}; val_scores={}; best_score=-np.inf; winner=None
    model_dir=out/'candidate_models'; model_dir.mkdir(exist_ok=True)
    with threadpool_limits(limits=8):
        for name,model in candidates.items():
            log('Fitting '+name); began=time.time()
            cache_path=model_dir/(name+'.joblib')
            notes=[]
            reused=resume_models and cache_path.exists()
            if reused:
                cached=joblib.load(cache_path)
                assert cached['source_stats']==meta['source_stats'] and cached['feature_names']==meta['feature_names']
                assert repr(cached['model'])==repr(model), 'Candidate parameters changed; rerun without --resume-models'
                model=cached['model']; notes=cached['warnings']; log('Reused fitted candidate '+name)
            else:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always'); model.fit(xtr,ytr)
                notes=list(dict.fromkeys(str(w.message) for w in caught))
                joblib.dump({'model':model,'source_stats':meta['source_stats'],'feature_names':meta['feature_names'],'warnings':notes},cache_path,compress=3)
            p=model.predict_proba(xv)[:,1]
            t,score=threshold_mcc(yv,p)
            # For an uninformative prior, the sensible fixed baseline predicts normal.
            if name=='Dummy': t=.5
            results[name]={'validation':metrics(yv,p,t),'fit_and_validation_seconds_this_run':round(time.time()-began,2),'reused_fitted_candidate':reused,
                'warnings':notes}
            val_scores[name]=p
            log(f'{name}: validation AP={results[name]["validation"]["ap"]:.5f}, MCC={results[name]["validation"]["mcc"]:.5f}')
            if name!='Dummy' and score>best_score:
                best_score=score; winner=name
                joblib.dump({'model':model,'threshold':t,'metadata':meta,'model_name':name,'sklearn_version':__import__('sklearn').__version__},out/'best_model.joblib',compress=3)
            del model; candidates[name]=None; gc.collect()
        # Winner and threshold frozen before accessing final holdout labels for evaluation.
        chosen=joblib.load(out/'best_model.joblib')
        xt=np.asarray(raw[split==2][:,keep]); yt=y[split==2]
        p=chosen['model'].predict_proba(xt)[:,1]; t=chosen['threshold']
        final=metrics(yt,p,t)
        ids=np.load(out/'ids.npy')[split==2]
        pd.DataFrame({'Id':ids,'Response':yt,'risk_score':p,'prediction':(p>=t).astype(int)}).to_csv(out/'holdout_predictions.csv',index=False)
    result={'selection_rule':'highest validation MCC with validation-only threshold tuning; ties follow candidate order',
        'winner':winner,'validation_comparison':results,'holdout':final,'metadata':meta,
        'notes':['Temporal holdout; no cross validation.','No training undersampling or test data used.',
            'Offline end-of-production snapshot; not an early-warning evaluation.',
            'Balanced model scores are ranking scores, not calibrated defect probabilities.',
            'Final holdout used only once after model/threshold selection. Deployment refit not performed.']}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame({k:v['validation'] for k,v in results.items()}).T.to_csv(out/'model_comparison.csv',index_label='model')
    plot_report(out,result,yv,val_scores,yt,p)
    log('Finished: '+winner+' holdout '+json.dumps(final))

def plot_report(out,result,yv,scores,yt,p):
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(2,3,figsize=(19,11),layout='constrained')
    meta=result['metadata']; final=result['holdout']; winner=result['winner']; comp=result['validation_comparison']
    ax=axes[0,0]; counts=[meta['rows']-meta['defects'],meta['defects']]
    ax.bar(['정상','불량'],counts,color=['#336B87','#C26744']); ax.set_yscale('log'); ax.set_ylabel('제품 수 (로그 축)')
    ax.set_ylim(top=max(counts)*2)
    for i,v in enumerate(counts): ax.text(i,v*1.15,f'{v:,}',ha='center')
    ax.set_title(f'전체 불량 비율 {meta["defects"]/meta["rows"]:.3%}')
    ax=axes[0,1]; keys=list(comp); xs=np.arange(len(keys)); width=.37
    ax.bar(xs-width/2,[comp[k]['validation']['ap'] for k in keys],width,label='AP (PR 곡선 요약)',color='#336B87')
    ax.bar(xs+width/2,[comp[k]['validation']['mcc'] for k in keys],width,label='MCC (임계값 조정 후)',color='#C26744')
    ax.set_xticks(xs,keys,rotation=20); ax.legend(fontsize=9); ax.set_title('검증 구간 모델 비교')
    ax=axes[0,2]
    for k,v in scores.items():
        pr,re,_=precision_recall_curve(yv,v); ax.step(re,pr,where='post',label=k,linewidth=1.5)
    ax.axhline(yv.mean(),color='gray',ls='--',label='무작위 기준'); ax.set(xlabel='재현율',ylabel='정밀도',title='검증 구간 PR 곡선'); ax.legend(fontsize=8)
    ax=axes[1,0]; cm=np.array([[final['tn'],final['fp']],[final['fn'],final['tp']]])
    ax.imshow(np.log1p(cm),cmap='Blues'); ax.set_xticks([0,1],['예측 정상','예측 불량']); ax.set_yticks([0,1],['실제 정상','실제 불량'])
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()*.1 else 'black',fontsize=15)
    ax.set_title(f'최종 평가 혼동행렬: {winner}')
    ax=axes[1,1]; pr,re,th=precision_recall_curve(yt,p); fpr,tpr,_=roc_curve(yt,p)
    ax.step(re,pr,where='post',color='#336B87',label=f'AP={final["ap"]:.4f}')
    ax.axhline(yt.mean(),color='gray',ls='--'); ax.scatter([final['recall']],[final['precision']],color='#C26744',s=65,label='검증에서 고정한 임계값')
    ax.set(xlabel='재현율',ylabel='정밀도',title='최종 평가 PR 곡선'); ax.legend(fontsize=9)
    ax=axes[1,2]; ax.axis('off')
    ax.text(0,1,f'선택 모델: {winner}\n\n최종 평가 제품 {len(yt):,}개 / 불량 {yt.sum():,}개\nMCC  {final["mcc"]:.4f}\n정밀도  {final["precision"]:.2%}\n재현율  {final["recall"]:.2%}\nAP  {final["ap"]:.4f}\nROC-AUC  {final["roc_auc"]:.4f}\n\n불량 {final["tp"]:,}개 탐지 / {final["fn"]:,}개 놓침\n정상 {final["fp"]:,}개를 불량으로 판정\n\n생산 시각 순서 분리. 최종 평가에서 재조정 없음.\n완성품 기록 기준 분석이며 조기 경보 성능은 아님.',va='top',fontsize=12,linespacing=1.7)
    fig.suptitle('Bosch 불량 판별 | 세 train 파일을 사용한 sklearn 모델 검증',fontsize=20)
    fig.savefig(out/'dashboard.png',dpi=150); plt.close(fig)
    import html
    rows=''.join('<tr><td>'+k+'</td>'+''.join(f'<td>{v["validation"][m]:.4f}</td>' for m in ['ap','mcc','precision','recall'])+'</tr>' for k,v in comp.items())
    splits=''.join(f'<li>{k}: {v["rows"]:,}건, 불량 {v["defects"]:,}건</li>' for k,v in meta['splits'].items())
    report=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Bosch 모델 검증 결과</title>
    <style>body{{font-family:Malgun Gothic,sans-serif;max-width:1250px;margin:36px auto;padding:20px;color:#233B50;line-height:1.8}}img{{width:100%}}table{{border-collapse:collapse}}td,th{{padding:10px 20px;border-bottom:1px solid #ddd}}code{{background:#eee;padding:3px}}</style>
    <h1>Bosch 불량 판별 모델 검증</h1><p>선택 모델은 <b>{winner}</b>입니다. 최종 평가 MCC {final['mcc']:.4f}, 정밀도 {final['precision']:.2%}, 재현율 {final['recall']:.2%}입니다.</p>
    <p>불량 {final['tp']:,}개를 탐지했고 {final['fn']:,}개를 놓쳤습니다. 정상 제품 {final['fp']:,}개를 불량으로 판정했습니다.</p>
    <p><b>현재 임계값에서 불량의 {1-final['recall']:.2%}를 놓쳤습니다.</b> 최종 평가가 한 생산 기간에 한정되므로, 현장 적용을 검토할 때는 다른 생산 기간과 허용 가능한 오탐률에서도 성능을 확인해야 합니다.</p>
    <img src="dashboard.png" alt="클래스 분포, 모델 비교, PR 곡선, 혼동행렬">
    <h2>데이터와 정답</h2><p>train_numeric의 Response가 정답입니다. 세 CSV의 Id와 행 수를 전체 확인했습니다. Id와 Response는 입력 변수에서 제외했습니다. sample_submission은 정답이 아니며 사용하지 않았습니다. test 파일도 사용하지 않았습니다.</p>
    <p>원본 수치형 {meta['numeric_input_columns']}열을 모두 검사해 학습 구간의 클래스 간 측정값·결측 비율 차이가 큰 160열을 선택했습니다. 날짜 {meta['date_input_columns']}열은 공정별 최초·최종 시각과 기록 수, 제품 시작 시각·소요 시간으로 집계했습니다. 범주형 {meta['categorical_input_columns']}열은 모두 공정별 기록 수에 반영하고 공정당 최대 3개 대표 열의 값을 인코딩했습니다. 원본의 모든 열을 그대로 모델에 넣은 실험은 아닙니다. 최종 입력은 {len(meta['feature_names'])}개입니다.</p>
    <p>부스팅에는 학습 구간의 비결측 값에서 최빈값 이외의 관측이 200건 미만인 연속형 변수를 추가로 제외해 {len(meta['boosting_keep_indices'])}개를 사용했습니다. 희소 변수의 내부 구간화 안정성을 위한 학습 전처리입니다. 범주형 지정 변수는 이 추가 필터에서 유지했습니다.</p>
    <h2>검증 방법</h2><ul>{splits}</ul><p>최초 생산 시각의 60%, 80% 경계는 {meta['cutoffs']}입니다. 경계를 넘어서 생산 기록이 이어진 제품과 시각이 없는 제품 {meta['excluded_rows']:,}건은 제외했습니다. 경계 시각이 같은 제품을 서로 다른 구간으로 나누지 않았습니다. 학습 구간의 정상 제품도 전부 사용했습니다.</p>
    <p>변수 선택·범주 인코딩·대체·스케일링은 학습 구간에서만 계산했습니다. 각 모델의 판정 임계값은 검증 구간에서 MCC를 최대화하도록 고르고, 검증 MCC로 모델을 선택했습니다. 그 뒤 선택 모델만 최종 평가 구간에서 한 번 평가했습니다. 교차 검증은 수행하지 않았습니다. 임계값 {final['threshold']:.8g}를 최종 평가에서 조정하지 않았습니다.</p>
    <h2>검증 구간 비교</h2><table><tr><th>모델</th><th>AP</th><th>MCC</th><th>정밀도</th><th>재현율</th></tr>{rows}</table>
    <p>AP는 average precision으로 PR 곡선을 요약하며 사다리꼴 적분 PR-AUC와 계산식이 다릅니다. MCC는 -1~1 범위의 이진 분류 지표입니다. 정상만 예측해도 전체 정확도가 {1-meta['defects']/meta['rows']:.2%}이므로 정확도만으로 선택하지 않았습니다. 클래스 가중 모델의 risk score는 보정된 불량 확률이 아닙니다.</p>
    <h2>해석 범위와 다음 단계</h2><p>이번 실험은 완성품의 전체 생산 기록을 이용한 오프라인 판별입니다. 실제 불량 판정 시각은 제공되지 않아 조기 경보 성능을 뜻하지 않습니다. 단일 시계열 분할과 제한된 모델 후보 중 선택한 기준 모델이며, 전역 최적 모델을 보장하지 않습니다. 반복 시간 분할 검증과 오탐·미탐 비용에 따른 임계값 검토가 다음 단계입니다.</p>
    <p>저장된 best_model.joblib은 위 최종 평가에 사용한 학습 구간 모델입니다. 전체 train 재학습은 아직 하지 않았습니다. test_numeric, test_date, test_categorical이 있으면 동일한 전처리로 예측할 수 있지만 별도 정답 없이는 test 성능 검증이 불가능합니다.</p>
    <p><a href="model_comparison.csv">검증 비교 CSV</a> · <a href="results.json">전체 결과와 변수 목록</a> · <a href="holdout_predictions.csv">최종 평가 예측</a></p>
    <p>구현 참고: <a href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html">scikit-learn HistGradientBoostingClassifier 공식 문서</a></p></html>'''
    (out/'report.html').write_text(report,encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--reuse-features',action='store_true',help='Reuse locally prepared features after verifying source metadata')
    parser.add_argument('--resume-models',action='store_true',help='Reuse completed candidate checkpoints with identical settings')
    args=parser.parse_args(); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    if not args.reuse_features: prepare(args.data_dir,out)
    else:
        meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
        for k,v in meta['sources'].items():
            p=Path(v); assert p.stat().st_size==meta['source_stats'][k]['bytes'] and p.stat().st_mtime_ns==meta['source_stats'][k]['mtime_ns'], 'Source changed; rebuild features'
    train(out,resume_models=args.resume_models)

if __name__=='__main__': main()
