"""Genuine dynamic estimates with horizon-specific, pointwise uncertainty."""
import math
import numpy as np
import pandas as pd
from . import adapters
from .data import COHORT
from .reporting import critical

SUPPORTED={'cdh','stacked','lpdid'}

def _dynamic_fit(name,prepared,options,window,native=False):
    if name!='lpdid':return adapters.fit(name,prepared,options,native=native,event_window=window)
    if window is None:raise ValueError('LP events require an explicit event window')
    rows=[]
    for h in range(window[0],window[1]+1):
        if h==-1:
            rows.append(dict(event_time=-1,estimate=0.,status='REFERENCE'))
            continue
        # The public scalar entry point requires a nonnegative upper horizon.
        # Negative leads are recovered from a call whose pooled target is h=0;
        # post-treatment horizons are each estimated separately. A long failed
        # pooled target therefore does not erase shorter identified horizons.
        try:
            fitted=adapters.fit(name,prepared,options,native=native,
                                event_window=(h,h) if h>=0 else (h,0))
            rows.append(next(r for r in fitted['events'] if r['event_time']==h))
        except Exception as exc:
            rows.append(dict(event_time=h,estimate=None,status='IDENTIFICATION_FAILURE',error=str(exc)))
    return dict(events=rows)

def _finite(value):
    return value is not None and math.isfinite(float(value))

def _count(name,prepared,point,event):
    h=event['event_time']
    if name=='cdh':
        return len({cell[0] for cell in point.get('support',[]) if cell[2]==h+1})
    if name=='stacked':
        stack=point['stack']
        return stack.loc[(stack.z==1)&(stack.e==h),'c'].nunique()
    if name=='lpdid' and 'sample_rows' in event:
        # The pinned LP backend indexes _prepare's unit/time sorted frame.
        frame=prepared.data.sort_values([prepared.unit,prepared.time]).reset_index(drop=True)
        used=frame.iloc[event['sample_rows']]
        return used.loc[used[COHORT]==used[prepared.time],prepared.cluster].nunique()
    return math.nan

def standardized_events(name,prepared,options,window,level,point,evaluator=None):
    raw=point.get('events',[])
    evaluate=evaluator or (lambda p,native:_dynamic_fit(name,p,options,window,native))
    native_error=''
    try:
        native=evaluate(prepared,True)
        native_rows={v['event_time']:v for v in native.get('events',[])}
    except Exception as exc:
        native={};native_rows={};native_error=str(exc)
    clusters=tuple(prepared.data[prepared.cluster].unique())
    deletions=[]
    for cluster in clusters:
        try:
            p=evaluate.without_cluster(prepared,cluster) if hasattr(evaluate,'without_cluster') else prepared.without_cluster(cluster)
            reduced=evaluate(p,False)
            deletions.append({'cluster':str(cluster),'events':{v['event_time']:v for v in reduced.get('events',[])}})
        except Exception as exc:
            deletions.append({'cluster':str(cluster),'events':{},'reason':str(exc)})
    rows=[]
    for event in raw:
        h=event['event_time'];estimate=event.get('estimate')
        row=dict(estimator=name,event_time=h,estimate=estimate,native_se=math.nan,native_df=math.nan,
                 native_ll=math.nan,native_ul=math.nan,jackknife_se=math.nan,jackknife_df=len(clusters)-1,
                 jackknife_ll=math.nan,jackknife_ul=math.nan,n_treated_clusters=_count(name,prepared,point,event),
                 confidence_level=level,ci_method='pointwise',status='PASS',status_code=0,
                 native_status='UNAVAILABLE',jackknife_status='UNAVAILABLE',reason='')
        if h==-1 and estimate==0:
            row.update(status='REFERENCE_PERIOD',status_code=3,native_status='REFERENCE_PERIOD',jackknife_status='REFERENCE_PERIOD')
            rows.append(row);continue
        if not _finite(estimate):
            row.update(status='ESTIMATION_FAILED',status_code=1,reason=event.get('error','event estimate unavailable'))
            rows.append(row);continue
        nr=native_rows.get(h,{})
        se=nr.get('native_se')
        if _finite(se) and se>0:
            df=nr.get('native_df',native.get('native_df'))
            if name=='cdh' or (name=='lpdid' and df is None):df=math.inf
            if df is not None and (_finite(df) or math.isinf(df)):
                q=critical(level,df)
                row.update(native_se=se,native_df=df,native_ll=estimate-q*se,native_ul=estimate+q*se,native_status='PASS')
        values=[d['events'].get(h,{}).get('estimate') for d in deletions]
        if len(clusters)>=2 and all(_finite(v) for v in values):
            values=np.asarray(values,dtype=float)
            se=math.sqrt((len(values)-1)/len(values)*np.sum((values-values.mean())**2))
            # Degenerate uncertainty is not interpreted as a valid interval.
            floor=64*np.finfo(float).eps*max(1.,abs(estimate),np.max(np.abs(values)))
            if math.isfinite(se) and se>floor:
                q=critical(level,len(clusters)-1)
                row.update(jackknife_se=se,jackknife_ll=estimate-q*se,jackknife_ul=estimate+q*se,jackknife_status='PASS')
        if row['native_status']!='PASS' or row['jackknife_status']!='PASS':
            reason=[]
            if row['native_status']!='PASS':reason.append(native_error or 'native horizon variance unavailable')
            if row['jackknife_status']!='PASS':reason.append('one or more required horizon deletions failed or variance is degenerate')
            row.update(status='INFERENCE_UNAVAILABLE',status_code=2,reason='; '.join(reason))
        rows.append(row)
    return rows,deletions

def add_events(result,prepared,options,window,level,evaluators=None):
    rows=[]
    for name,detail in result.details.items():
        if name not in SUPPORTED:
            detail['event_status']={'status':'UNSUPPORTED','reason':'this adapter exposes no verified dynamic coefficients'}
            continue
        if 'point' not in detail and name!='lpdid':
            detail['event_status']={'status':'ESTIMATION_FAILED','reason':'scalar estimation failed'}
            continue
        opts=dict(options.get(name,{}));routed=opts.pop('event_window',window)
        if name=='stacked' and routed is not None and routed[0]==0:routed=(-1,routed[1])
        point=detail.get('point')
        if name=='cdh':
            requested=range(routed[0],routed[1]+1) if routed is not None else range(opts.get('effects',1))
            existing={row['event_time']:row for row in point.get('events',[])}
            point=dict(point,events=[existing.get(h,dict(event_time=h,estimate=None,error='requested horizon has no estimable comparison')) for h in requested])
        if name=='lpdid':
            try:point=_dynamic_fit(name,prepared,opts,routed)
            except Exception as exc:
                detail['event_status']={'status':'UNSUPPORTED','reason':str(exc)}
                continue
        evaluator=(evaluators or {}).get(name) if name=='cdh' else None
        if evaluator is not None:
            evaluator.event_variance=True  # Retained deletion-event SE metadata.
        events,deletions=standardized_events(name,prepared,opts,routed,level,point,evaluator)
        rows.extend(events)
        detail['event_deletions']=deletions
        detail['event_status']={'status':'PASS' if all(r['status_code'] in (0,3) for r in events) else 'PARTIAL',
                                'ci_method':'pointwise; native backend reference and Student t(G-1) jackknife'}
    result.events=pd.DataFrame(rows)
    return result

def plot_events(result,model=None,ci_method='native',path=None):
    if ci_method not in ('native','jackknife'):raise ValueError('ci_method must be native or jackknife')
    frame=result.events
    required={'native_ll','native_ul','jackknife_ll','jackknife_ul','n_treated_clusters'}
    if frame is None or frame.empty or not required.issubset(frame):
        raise ValueError('request event_study=True for a supported dynamic estimator first')
    key='model' if 'model' in frame else 'estimator'
    names=frame[key].unique()
    if model is None:
        if len(names)!=1:raise ValueError('select a model for the event plot')
        model=names[0]
    frame=frame.loc[frame[key]==model].sort_values('event_time')
    if frame.empty:raise ValueError('unknown event model')
    try:import matplotlib.pyplot as plt
    except ImportError as exc:raise ImportError('install didsuitepy[plots] to plot events') from exc
    fig,ax=plt.subplots(figsize=(7,4))
    valid=frame.estimate.notna()
    ax.plot(frame.event_time,pd.to_numeric(frame.estimate,errors='coerce'),'o-',color='#176B87',label='Estimate')
    ci=valid & frame[ci_method+'_ll'].notna() & frame[ci_method+'_ul'].notna()
    if ci.any():
        a=frame.loc[ci]
        ax.errorbar(a.event_time,a.estimate,yerr=np.array([a.estimate-a[ci_method+'_ll'],a[ci_method+'_ul']-a.estimate]),
                    fmt='none',capsize=4,color='#176B87',label=f'{100*a.confidence_level.iloc[0]:g}% {ci_method} pointwise interval')
    for _,r in frame.loc[valid].iterrows():
        if pd.notna(r.n_treated_clusters):ax.annotate(f'n={int(r.n_treated_clusters)}',(r.event_time,r.estimate),xytext=(5,8),textcoords='offset points',fontsize=8)
    ax.axhline(0,color='0.4',linestyle='--',linewidth=.8)
    ax.set_xticks(frame.event_time.unique());ax.margins(x=.12)
    ax.set(xlabel='Periods relative to treatment',ylabel='Estimated treatment effect',title=str(model))
    ax.legend(frameon=False);fig.tight_layout()
    if path is not None:fig.savefig(path,bbox_inches='tight')
    return ax
