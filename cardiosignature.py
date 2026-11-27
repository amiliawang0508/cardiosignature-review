"""Research prototype: classify annotated normal (N) vs PVC (V) ECG beats.
Not a diagnostic device. Synthetic mode is strictly a software smoke test.
"""
from pathlib import Path
import argparse, json, sys, platform, urllib.request, time
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, precision_score, recall_score, f1_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
N_POINTS = 64
RECORDS = '100 101 103 105 106 108 109 111 112 113 114 115 116 117 118 119 121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215 219 220 221 222 223 228 230 231 232 233 234'.split()
# 102,104,107,217 excluded a priori because of paced beats.
BASE = 'https://physionet.org/files/mitdb/1.0.0/'
MODELS = ['statistics', 'waveform', 'signature_L2', 'signature_L3', 'statistics_signature_L3']


def download_db(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(RECORDS):
        for ext in ('hea','dat','atr'):
            dest = root / f'{r}.{ext}'
            if dest.exists() and dest.stat().st_size > 0: continue
            tmp = dest.with_suffix(dest.suffix + '.tmp')
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(BASE + dest.name, timeout=60) as f:
                        tmp.write_bytes(f.read())
                    if not tmp.stat().st_size: raise ValueError('Empty download')
                    tmp.replace(dest); break
                except Exception:
                    if tmp.exists(): tmp.unlink()
                    if attempt == 2: raise
                    time.sleep(2**attempt)
        print(f'Data {i+1}/{len(RECORDS)}: {r}', flush=True)
    return root


def load_mitdb(root):
    import wfdb
    root = Path(root)
    if not (root/'100.hea').exists():
        found = sorted(root.rglob('100.hea'))
        if len(found) != 1: raise FileNotFoundError('Cannot locate a unique 100.hea in data directory')
        root = found[0].parent
    waves=[]; labels=[]; groups=[]; records=[]; samples=[]; audit=[]
    for r in RECORDS:
        rec=wfdb.rdrecord(str(root/r)); ann=wfdb.rdann(str(root/r),'atr')
        names=[x.upper().replace(' ','') for x in rec.sig_name]
        if 'MLII' not in names:
            audit.append(dict(record=r, status='excluded: no MLII lead', N=0, V=0, excluded_other=0, excluded_invalid=0)); continue
        channel=names.index('MLII'); sig=rec.p_signal[:, channel]
        if str(rec.units[channel]).lower() != 'mv':
            raise ValueError(f'Unexpected unit {rec.units[channel]} in {r}')
        left, right=round(.25*rec.fs), round(.45*rec.fs)
        n=v=other=invalid=0
        for s, symbol in zip(ann.sample, ann.symbol):
            if symbol not in ('N','V'):
                other+=1; continue
            if s-left<0 or s+right>len(sig): invalid+=1; continue
            w=sig[s-left:s+right]
            if not np.isfinite(w).all(): invalid+=1; continue
            # Fixed-duration, annotation-centred window; linear interpolation to 64 samples.
            w=np.interp(np.linspace(0,len(w)-1,N_POINTS), np.arange(len(w)),w)
            waves.append(w); labels.append(int(symbol=='V')); groups.append('201_202' if r in ('201','202') else r)
            records.append(r); samples.append(int(s)); n+=symbol=='N'; v+=symbol=='V'
        audit.append(dict(record=r,status='included',N=n,V=v,excluded_other=other,excluded_invalid=invalid))
    return np.asarray(waves),np.asarray(labels),np.asarray(groups),np.asarray(records),np.asarray(samples),audit


def synthetic_data():
    """Artificial pulse shapes, deliberately not a proxy for clinical performance."""
    rng=np.random.default_rng(SEED); t=np.linspace(-.25,.45,N_POINTS)
    waves=[]; labels=[]; groups=[]; samples=[]; audit=[]
    for i in range(24):
        record=f'sim{i:02}'; n=0; v=0
        gain=rng.uniform(.65,1.5); drift=rng.uniform(-.15,.15)
        for j in range(100):
            y=int(rng.random()<.18); k=rng.normal(0,.010)
            width=rng.uniform(.018,.037) if not y else rng.uniform(.036,.085)
            w=gain*(np.exp(-((t-k)/width)**2) - .25*np.exp(-((t-k-.05)/.026)**2) + .23*np.exp(-((t-.2)/.07)**2))
            if y: w-=rng.uniform(.1,.6)*np.exp(-((t-.13)/.07)**2)
            w+=drift*t+rng.normal(0,.045,size=t.shape); waves.append(w); labels.append(y); groups.append(record); samples.append(j*360); n+=1-y; v+=y
        audit.append(dict(record=record,status='synthetic',N=n,V=v,excluded_other=0,excluded_invalid=0))
    return np.array(waves),np.array(labels),np.array(groups),np.array(groups),np.array(samples),audit


def center(w):
    return w-np.median(w[:,:10],axis=1,keepdims=True)


def signature(paths, level=3, batch=1024):
    """Exact truncated tensor signature of piecewise-linear paths via Chen multiplication.
    Output levels 1..level, in lexicographic tensor-index order. No learned parameters.
    """
    if level not in (2,3): raise ValueError('Only truncation levels 2 and 3 supported')
    res=[]; dim=paths.shape[-1]
    for start in range(0,len(paths),batch):
        increments=np.diff(paths[start:start+batch],axis=1); n=len(increments)
        a=np.zeros((n,dim)); b=np.zeros((n,dim,dim)); c=np.zeros((n,dim,dim,dim))
        for v in increments.transpose(1,0,2):
            vv=np.einsum('ni,nj->nij',v,v)*.5
            if level==3:
                c+=np.einsum('nij,nk->nijk',b,v)+np.einsum('ni,njk->nijk',a,vv)+np.einsum('nij,nk->nijk',vv,v)/3
            b+=np.einsum('ni,nj->nij',a,v)+vv
            a+=v
        res.append(np.concatenate([a,b.reshape(n,-1)]+([c.reshape(n,-1)] if level==3 else []),axis=1))
    return np.concatenate(res,axis=0)


def features(w):
    w=center(w); d=np.diff(w,axis=1); peak=np.argmax(np.abs(w),axis=1)
    stats=np.column_stack([w.mean(1),w.std(1),w.min(1),w.max(1),np.ptp(w,axis=1),
        np.mean(np.abs(w),1),np.sqrt(np.mean(w*w,1)),np.quantile(w,.25,axis=1),np.quantile(w,.75,axis=1),
        np.abs(d).mean(1),np.abs(d).max(1),d.std(1),peak/(N_POINTS-1),
        np.mean(np.abs(w)>np.max(np.abs(w),axis=1,keepdims=True)*.5,axis=1)])
    # 3D path: normalized time, ECG amplitude (mV), cumulative absolute variation (mV).
    path=np.stack([np.broadcast_to(np.linspace(0,1,N_POINTS),w.shape),w,
                   np.column_stack([np.zeros(len(w)),np.cumsum(np.abs(d),axis=1)])],axis=2)
    sig=signature(path)
    return dict(statistics=stats,waveform=w,signature_L2=sig[:,:12],signature_L3=sig,
                statistics_signature_L3=np.column_stack([stats,sig]))


def partition(groups,y):
    tr,rest=next(GroupShuffleSplit(n_splits=1,train_size=.60,random_state=SEED).split(y,groups=groups))
    a,b=next(GroupShuffleSplit(n_splits=1,train_size=.5,random_state=SEED+1).split(y[rest],groups=groups[rest]))
    val,test=rest[a],rest[b]
    sets=[set(groups[i]) for i in (tr,val,test)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    if any(len(np.unique(y[i]))!=2 for i in (tr,val,test)):
        raise ValueError('Fixed split has a missing class; report and revise protocol before evaluation.')
    return tr,val,test


def threshold_at_recall(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    candidates=np.where(recall[:-1]>=.90)[0]
    best=max(candidates,key=lambda i:(precision[i],thresholds[i]))
    return float(thresholds[best])


def score(y,p,threshold):
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred),F1=f1_score(y,pred),false_positives_per_1000_N=1000*fp/(tn+fp),
                flagged_fraction=float(pred.mean()),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def corrupt(w,snr,seed):
    rng=np.random.default_rng(seed); noise=rng.normal(size=w.shape)
    rms=np.sqrt(np.mean((w-w.mean(1,keepdims=True))**2,axis=1,keepdims=True))
    noise*=rms/(10**(snr/20)*np.maximum(np.sqrt(np.mean(noise**2,axis=1,keepdims=True)),1e-12))
    return w+noise


def bootstrap_ap_diff(y,groups,p_sig,p_base,reps=300):
    rng=np.random.default_rng(SEED+99); unique=np.unique(groups); idx=[np.flatnonzero(groups==g) for g in unique]; diffs=[]
    for _ in range(reps):
        ii=np.concatenate([idx[j] for j in rng.integers(0,len(unique),len(unique))])
        if len(np.unique(y[ii]))<2: continue
        diffs.append(average_precision_score(y[ii],p_sig[ii])-average_precision_score(y[ii],p_base[ii]))
    return dict(valid_replicates=len(diffs),requested=reps,lower_95=float(np.quantile(diffs,.025)) if diffs else None,upper_95=float(np.quantile(diffs,.975)) if diffs else None)


def plots(out,y,w,predictions,metrics,thresholds,tag):
    plt.figure(figsize=(8,5))
    for m,p in predictions.items():
        pre,rec,_=precision_recall_curve(y,p); plt.plot(rec,pre,label=f'{m} (AP={average_precision_score(y,p):.3f})')
    plt.axhline(y.mean(),ls='--',color='grey',label='prevalence baseline'); plt.xlabel('Recall');plt.ylabel('Precision');plt.legend(fontsize=8);plt.title(f'Precision-recall | {tag}');plt.tight_layout();plt.savefig(out/'precision_recall.png',dpi=160);plt.close()
    plt.figure(figsize=(8,5))
    for m,g in metrics.groupby('model',sort=False):
        g=g.set_index('condition').loc[['clean','20dB','10dB','5dB']];plt.plot(g.index,g.AP,marker='o',label=m)
    plt.xlabel('Test corruption condition');plt.ylabel('Average precision');plt.ylim(0,1.03);plt.legend(fontsize=8);plt.title(f'Noise sensitivity | {tag}');plt.tight_layout();plt.savefig(out/'noise.png',dpi=160);plt.close()
    m='signature_L3'; p=predictions[m]; pred=p>=thresholds[m]
    fig,ax=plt.subplots(figsize=(6,5));cm=confusion_matrix(y,pred,labels=[0,1]);ax.imshow(cm,cmap='Blues');
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=14)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['N','PVC'],yticklabels=['N','PVC'],xlabel='Predicted',ylabel='Reference',title=f'Signature L3 | {tag}');fig.tight_layout();fig.savefig(out/'confusion.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,5),sharex=True); t=np.linspace(-.25,.45,N_POINTS)
    for ax,(a,b,title) in zip(axes.ravel(),[(0,0,'True normal'),(1,1,'True PVC'),(0,1,'False alarm'),(1,0,'Missed PVC')]):
        idx=np.where((y==a)&(pred==b))[0]
        if len(idx):
            i=idx[0];ax.plot(t,w[i]);ax.set_title(f'{title} | score={p[i]:.2f}')
        else:ax.set_title(f'{title} | no examples')
        ax.axvline(0,color='grey',ls=':');ax.set_xlabel('Time relative to reference beat (s)');ax.set_ylabel('mV (or arbitrary synthetic units)')
    fig.suptitle(f'Example windows | {tag}');fig.tight_layout();fig.savefig(out/'cases.png',dpi=160);plt.close(fig)


def html_report(out, tag, metrics, split, comparison):
    import html, base64
    table=metrics[['condition','model','AP','precision','recall','F1','false_positives_per_1000_N']].to_html(index=False,float_format=lambda x:f'{x:.3f}',border=0)
    images=[]
    for name, desc in [('precision_recall.png','Precision–recall curves'),('noise.png','Noise stress test'),('confusion.png','L3 confusion matrix'),('cases.png','Selected error examples')]:
        b64=base64.b64encode((out/name).read_bytes()).decode()
        images.append(f'<section><h2>{desc}</h2><img alt="{desc}" src="data:image/png;base64,{b64}"></section>')
    doc=f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CardioSignature | Evaluation</title><style>body{{font:16px system-ui;color:#173147;background:#eef4f7;margin:0}}main{{max-width:1100px;margin:auto;padding:32px 20px}}header,section{{background:white;padding:22px;margin-bottom:16px;border-radius:12px}}h1,h2{{margin:0 0 12px}}h2{{font-size:20px}}.warning{{color:#9a3412;font-weight:600}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #dce5eb}}th{{background:#eef4f7}}.scroll{{overflow:auto}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}}code{{font-size:13px}}</style><main><header><h1>CardioSignature AI</h1><p class="warning">{html.escape(tag)} · Not a diagnostic device</p><p>Reference-centred normal vs PVC classification. Held-out group evaluation. Other beat classes excluded.</p><p>Test: {split['test']['N']} N, {split['test']['V']} V; {len(split['test']['groups'])} subject groups.</p></header><section><h2>Primary comparison</h2><p>Signature L3 minus statistical baseline AP: {comparison['difference']:.4f}. Exploratory paired group-bootstrap interval: {comparison['lower_95']} to {comparison['upper_95']}.</p></section><section><h2>All test conditions</h2><div class="scroll">{table}</div><p>Thresholds selected on validation; AP is threshold-independent. Added noise is simulated.</p></section><div class="plots">{''.join(images)}</div><section><h2>Limitations</h2><p>Reference beat positions provided; N/V labels only. No automatic detection, external validation or demonstrated clinical benefit. Scores are not calibrated probabilities.</p></section></main></html>"""
    (out/'report.html').write_text(doc,encoding='utf-8')


def run(args):
    out=Path(args.out or ('results_synthetic' if args.synthetic else 'results_mitdb'))
    out.mkdir(parents=True,exist_ok=True)
    tag='SYNTHETIC SMOKE TEST — not clinical evidence' if args.synthetic else 'MIT-BIH retrospective N vs V'
    if args.synthetic: w,y,groups,records,samples,audit=synthetic_data()
    else:
        if args.download:download_db(args.data)
        w,y,groups,records,samples,audit=load_mitdb(args.data)
    print(tag, len(y), 'beats', len(np.unique(groups)), 'groups',flush=True)
    tr,val,te=partition(groups,y)
    pd.DataFrame(audit).to_csv(out/'data_audit.csv',index=False)
    split={k:dict(records=sorted(set(records[i])),groups=sorted(set(groups[i])),N=int((y[i]==0).sum()),V=int((y[i]==1).sum())) for k,i in [('train',tr),('validation',val),('test',te)]}
    env=dict(mode='synthetic' if args.synthetic else 'mitdb',seed=SEED,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__)
    if not args.synthetic:
        import wfdb
        env['wfdb']=wfdb.__version__
    (out/'protocol.json').write_text(json.dumps(dict(environment=env,split=split),indent=2))
    train=features(w[tr]);valid=features(w[val]);classifiers={};thresholds={};val_rows=[]
    for m in MODELS:
        # Same fixed classifier and train-only feature scaling across representations.
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='liblinear',random_state=SEED,max_iter=2000))
        clf.fit(train[m],y[tr]); p=clf.predict_proba(valid[m])[:,1];thresholds[m]=threshold_at_recall(y[val],p);classifiers[m]=clf
        val_rows.append(dict(model=m,threshold=thresholds[m],**score(y[val],p,thresholds[m])))
    pd.DataFrame(val_rows).to_csv(out/'validation_metrics.csv',index=False)
    rows=[]; clean={}; predframes=[]
    for cond,snr in [('clean',None),('20dB',20),('10dB',10),('5dB',5)]:
        test_w=w[te] if snr is None else corrupt(w[te],snr,SEED+3)
        ft=features(test_w)
        for m in MODELS:
            p=classifiers[m].predict_proba(ft[m])[:,1];threshold=thresholds[m]
            rows.append(dict(condition=cond,model=m,threshold=threshold,**score(y[te],p,threshold)))
            if cond=='clean':clean[m]=p
            predframes.append(pd.DataFrame(dict(condition=cond,model=m,record=records[te],group=groups[te],sample=samples[te],reference=y[te],score=p,flag=(p>=threshold).astype(int))))
        print('Evaluated',cond,flush=True)
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'test_metrics.csv',index=False)
    pd.concat(predframes,ignore_index=True).to_csv(out/'test_predictions.csv.gz',index=False,compression='gzip')
    # Prespecified primary paired comparison, clustered by held-out patient group.
    diff=average_precision_score(y[te],clean['signature_L3'])-average_precision_score(y[te],clean['statistics'])
    comparison=dict(primary='signature_L3 minus statistics, clean test AP',difference=float(diff),**bootstrap_ap_diff(y[te],groups[te],clean['signature_L3'],clean['statistics']))
    (out/'primary_comparison.json').write_text(json.dumps(comparison,indent=2))
    plots(out,y[te],w[te],clean,metrics,thresholds,tag)
    html_report(out,tag,metrics,split,comparison)
    primary=metrics[metrics.condition=='clean'][['model','AP','precision','recall','F1','false_positives_per_1000_N']]
    print(primary.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    lines=['# Evaluation output','',f'**{tag}**','',f'Test sample: {len(te)} beats from {len(set(groups[te]))} subject groups. PVC fraction: {y[te].mean():.4f}.','', 'AP = average precision (stepwise precision-recall summary). The threshold was selected on validation to maximize precision while attaining recall ≥ 0.90 there; this does not guarantee test recall.','', '| Model | AP | Precision | Recall | F1 | False positives / 1000 normal beats |','|---|---:|---:|---:|---:|---:|']
    for row in primary.itertuples(index=False,name=None):lines.append('| '+' | '.join([row[0]]+[f'{x:.4f}' for x in row[1:]])+' |')
    lines+=['',f'Primary comparison (AP difference): {diff:.4f}. Patient-group bootstrap percentile interval: {comparison["lower_95"]} to {comparison["upper_95"]} ({comparison["valid_replicates"]} valid replicates). Small number of held-out groups limits inference.','', 'See test_metrics.csv for stress tests. Added Gaussian noise is simulated, not a complete model of ECG artifacts. Other beat types excluded. Reference beat positions provided. Not a diagnostic device. No general-population prevalence or clinical benefit claims.','']
    (out/'EVALUATION.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Saved',out.resolve())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data/mitdb');p.add_argument('--out');p.add_argument('--download',action='store_true');p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    if args.synthetic and args.download:p.error('Choose synthetic or download, not both.')
    run(args)
