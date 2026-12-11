"""Method-labelled confidence intervals and dependency-free publication tables."""
from functools import lru_cache
import math
from pathlib import Path
from statistics import NormalDist
import pandas as pd
from .probability import student_two_sided

@lru_cache(maxsize=256)
def critical(level,df=None):
    if not 0<level<1: raise ValueError('level must be between zero and one')
    if df is None or math.isinf(float(df)): return NormalDist().inv_cdf((1+level)/2)
    if not math.isfinite(float(df)) or df<=0: return math.nan
    lo,hi=0.,1.
    while student_two_sided(hi,df)>1-level: hi*=2
    for _ in range(90):
        mid=(lo+hi)/2
        if student_two_sided(mid,df)>1-level:lo=mid
        else:hi=mid
    return (lo+hi)/2

def add_intervals(result,level,options):
    if not 0<level<1: raise ValueError('level must be between zero and one')
    result.summary['confidence_level']=float(level)
    variants=[]
    for index,row in result.summary.iterrows():
        estimator=row['estimator']; detail=result.details[estimator]
        option=options.get(estimator,{})
        variant=estimator.upper()
        if estimator=='csdid':
            metadata=detail.get('point',{}).get('metadata',{})
            method=metadata.get('common_method',metadata.get('method',option.get('method',option.get('est_method','dripw'))))
            variant='CSDID-'+{'reg':'RA','ra':'RA','dr':'DRIPW','dripw':'DRIPW','ipw':'IPW','stdipw':'IPW'}.get(method,str(method).upper())
        if estimator=='cdh':variant='CDH'
        variants.append(variant)
        for method in ('native','jackknife'):
            se=row.get(method+'_se'); df=row.get('native_df' if method=='native' else 'jackknife_df')
            lo=hi=math.nan; reference='unavailable'
            if se is not None and pd.notna(se) and se>0 and pd.notna(row.estimate):
                if method=='native':
                    distribution=detail['methods'].get('native',{}).get('result',{}).get('native_distribution')
                    if distribution=='normal':df=None;reference='normal'
                    elif distribution=='student_t' and pd.notna(df):reference=f'Student t({df:g})'
                    else:df=math.nan
                else: reference=f'Student t({df:g})' if pd.notna(df) else 'unavailable'
                q=critical(level,df)
                if math.isfinite(q):lo=row.estimate-q*se;hi=row.estimate+q*se
            result.summary.loc[index,method+'_ci_lower']=lo
            result.summary.loc[index,method+'_ci_upper']=hi
            result.summary.loc[index,method+'_ci_reference']=reference
    result.summary['estimator_variant']=variants
    return result

def table(result,full=False):
    identifier='model' if 'model' in result.summary else 'estimator'
    cols=[identifier,'estimator_variant','estimate','native_se','jackknife_se','status']
    if full:cols=[identifier,'estimator_variant','target_label','estimate','native_se','native_ci_lower','native_ci_upper','native_p',
                  'jackknife_se','jackknife_ci_lower','jackknife_ci_upper','jackknife_p','ri_beta_p','ri_t_native_p','confidence_level','native_ci_reference','jackknife_ci_reference','status']
    if full:cols += [method+'_status' for method in ('point','native','jackknife','ri_beta','ri_t_native')]
    return result.summary[[c for c in cols if c in result.summary]].copy()

def _format(value):
    if value is None or (not isinstance(value,(list,tuple,dict)) and pd.isna(value)):return 'N/A'
    if isinstance(value,(float,int)) and not isinstance(value,bool):return f'{value:.6g}'
    return str(value)

def _latex(text):
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in text)

def export_table(result,path=None,format='markdown',replace=False):
    if format not in ('markdown','latex'):raise ValueError('format must be markdown or latex')
    identifier='model' if 'model' in result.summary else 'estimator'
    headers=['Method','SE','CI lower','CI upper','p-value','Status']
    lines=[]
    escape=lambda s:s.replace('|',r'\|').replace('\r',' ').replace('\n',' ')
    for _,r in result.summary.iterrows():
        title=f"{r[identifier]}: {r.get('estimator_variant',r.estimator)}; estimate = {_format(r.estimate)}"
        target=str(r.target_label)
        rows=[]
        for method,label in [('native','Native'),('jackknife','Jackknife'),('ri_beta','Coefficient RI'),('ri_t_native','Native-studentized RI')]:
            rows.append([label,_format(r.get(method+'_se')),_format(r.get(method+'_ci_lower')),
                         _format(r.get(method+'_ci_upper')),_format(r.get(method+'_p')),
                         str(r.get(method+'_status','unavailable'))])
        reference=f"{100*r.confidence_level:g}% intervals: native {_format(r.get('native_ci_reference'))}; jackknife {_format(r.get('jackknife_ci_reference'))}."
        if format=='markdown':
            lines += ['### '+escape(title),'',escape(target),'',
                      '| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
            lines += ['| '+' | '.join(map(escape,row))+' |' for row in rows]
            lines += ['',escape(reference),'']
        else:
            lines += [r'\noindent\textbf{'+_latex(title)+r'}\par',_latex(target)+r'\par\smallskip',
                      r'\begin{tabular}{lrrrrl}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
            lines += [' & '.join(map(_latex,row))+r' \\' for row in rows]
            lines += [r'\bottomrule',r'\end{tabular}\par\smallskip',_latex(reference)+r'\par\medskip','']
    text='\n'.join(lines)+'\n'
    note='Intervals use the reported native reference or Student t(G-1) for the jackknife. N/A means unavailable or not requested. Targets can differ across rows.'
    text+=(_latex(note)+r'\par'+'\n') if format=='latex' else '\n'+note+'\n'
    if path is not None:
        p=Path(path)
        if p.exists() and not replace:raise FileExistsError(p)
        p.write_text(text,encoding='utf-8')
    return text
