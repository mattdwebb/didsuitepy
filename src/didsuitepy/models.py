"""Named specifications, explicit analysis samples, and safe assignment sharing."""
from collections.abc import Mapping
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
from .data import prepare, COHORT
from .assignments import assignment_set


def _bucket_hash(value):
    """A short locator only; sharing always checks the complete identity."""
    return hashlib.sha256(value).hexdigest()


def run_named(data, specifications, arguments):
    from .suite import didsuite, SuiteResult, _methods, _estimator_name
    if not isinstance(specifications, Mapping) or not specifications:
        raise ValueError("specifications must be a nonempty mapping of unique model names")
    if arguments['estimators'] != 'all' or arguments['estimator_options']:
        raise ValueError("use estimator and options inside each named specification")
    frame = pd.DataFrame(data)
    methods = _methods(arguments['inference'])
    hasri = bool(set(methods) & {'ri_beta','ri_t_native'})
    supplied = arguments['assignments']
    definitions = []
    for name, spec in specifications.items():
        if not isinstance(name,str) or not name.strip() or not isinstance(spec,Mapping):
            raise ValueError("every specification requires a nonempty string name and mapping")
        if set(spec)-{'estimator','covariates','options','sample'} or 'estimator' not in spec:
            raise ValueError("specification keys: estimator, covariates, options, sample")
        estimator = _estimator_name(spec['estimator'])
        covariates = spec.get('covariates',arguments['covariates'])
        covariates = [covariates] if isinstance(covariates,str) else list(covariates or ())
        mask = spec.get('sample',np.ones(len(frame),dtype=bool))
        if callable(mask): mask = mask(frame.copy())
        if isinstance(mask,pd.Series) and not mask.index.equals(frame.index):
            raise ValueError("sample Series index must match input row order exactly")
        mask = np.asarray(mask)
        if mask.shape != (len(frame),) or mask.dtype.kind != 'b':
            raise ValueError("sample must be a Boolean selector with one value per input row")
        required = list(dict.fromkeys([arguments[k] for k in ('y','time','unit','group','cluster','assignment_unit','gvar','treatment','weights') if arguments[k] is not None]+covariates))
        complete = frame[required].notna().all(axis=1).to_numpy()
        selected = mask & complete
        positions = np.flatnonzero(selected)
        subset = frame.iloc[positions].copy()
        prep = prepare(subset,**{k:arguments[k] for k in ('y','time','unit','group','cluster','assignment_unit','gvar','treatment','weights','data_mode')},covariates=covariates)
        opts = dict(spec.get('options',{}))
        point_args = dict(arguments,estimators=estimator,covariates=covariates,estimator_options={estimator:opts},inference='point',assignments=None,event_study=False)
        preflight = didsuite(subset,**point_args)
        point = preflight.details[estimator].get('point',{})
        structure = prep.data[[prep.assignment_unit,prep.cluster,prep.time,COHORT]]
        sample_bytes = positions.astype('<i8').tobytes()+pd.util.hash_pandas_object(structure,index=False).to_numpy(dtype='<u8').tobytes()
        sample_hash = hashlib.sha256(sample_bytes).hexdigest()
        # Equality of declared rows alone does not certify different estimators'
        # internal samples. Share within a family only, also checking the exposed
        # supported comparisons or exact stacked regression row membership.
        support = point.get('support')
        if 'stack' in point:
            support = sorted(set(point['stack']['row'].astype(int)))
        if support is None:
            support = {k:opts.get(k) for k in ('event_window','effects','control_group','weighting','aggregation_weights','covariate_lag')}
        support_key = json.dumps([estimator,support,arguments['event_window']],sort_keys=True,default=str,separators=(',',':'))
        share_key = _bucket_hash(sample_bytes+support_key.encode())
        # Preserve the legacy digest/seed for ordinary inputs, but do not use
        # either pandas row hashes or a support object's string representation
        # as proof of equality. The complete row positions, typed histories,
        # and actual support object are retained without display truncation.
        full_key = pickle.dumps((positions.tolist(),tuple(structure.columns),
             tuple(map(str,structure.dtypes)),tuple(structure.itertuples(index=False,name=None)),
             estimator,support,arguments['event_window']),protocol=4)
        definitions.append(dict(name=name,estimator=estimator,covariates=covariates,options=opts,
             data=subset,prepared=prep,positions=positions,share_key=share_key,full_key=full_key,sample_hash=sample_hash,
             selected_by_user=int(mask.sum()),removed_missing=int((mask & ~complete).sum())))
    buckets={};sharing_groups=[]
    for d in definitions:
        bucket=buckets.setdefault(d['share_key'],[])
        group=next((entry for entry in bucket if entry['full_key']==d['full_key']),None)
        if group is None:
            group={'full_key':d['full_key'],'collision_index':len(bucket),'members':0,'draws':None}
            bucket.append(group);sharing_groups.append(group)
        group['members']+=1;d['sharing_group']=group
    if hasri and supplied is not None and not isinstance(supplied,Mapping) and len(sharing_groups)>1:
        raise ValueError("one supplied assignment matrix cannot be shared across different samples/support; provide a mapping keyed by model name")
    if isinstance(supplied,Mapping) and set(supplied)!=set(specifications):
        raise ValueError("per-model assignments must name every specification exactly")
    results=[]; details={}; events=[]; diagnostics=[]; method_diagnostics=[]
    base=definitions[0]
    for d in definitions:
        prep=d['prepared']; name=d['name']; group=d['sharing_group'];shared_count=group['members']
        draws=None
        if hasri:
            if isinstance(supplied,Mapping):
                draws=assignment_set(prep.cohorts,units=prep.units,supplied=supplied[name])
            else:
                if group['draws'] is None:
                    derived=int(hashlib.sha256((str(arguments['seed'])+'|'+d['share_key']).encode()).hexdigest()[:8],16) % (2**31-1)
                    # Distinguish the exceptional case of unequal full keys in
                    # one digest bucket; collision-free streams are unchanged.
                    derived=(derived+group['collision_index']) % (2**31-1)
                    group['draws']=assignment_set(prep.cohorts,units=prep.units,reps=arguments['ri_reps'],seed=derived,exact=arguments['exact'],supplied=supplied)
                draws=group['draws']
        call=dict(arguments,estimators=d['estimator'],covariates=d['covariates'],estimator_options={d['estimator']:d['options']},assignments=draws)
        call['_ri_model']=name
        result=didsuite(d['data'],**call)
        row=result.summary.copy(); row.insert(0,'model',name)
        row['sample_signature']=d['sample_hash']; row['sample_nobs']=len(d['data'])
        row['sample_dropped_missing']=d['removed_missing']
        row['ri_shared']=bool(hasri and not isinstance(supplied,Mapping) and shared_count>1)
        reason=('NOT_REQUESTED' if not hasri else 'PER_MODEL_SUPPLIED' if isinstance(supplied,Mapping) else
                'IDENTICAL_ROWS_ASSIGNMENT_STRUCTURE_AND_SUPPORT' if shared_count>1 else
                'INDEPENDENT_STREAM_SAMPLE_OR_SUPPORT_DIFFERS' if len(definitions)>1 else 'SINGLE_MODEL')
        row['ri_sharing_reason']=reason
        results.append(row); details[name]=result.details[d['estimator']]
        dr=result.diagnostics.copy();dr.insert(0,'model',name);method_diagnostics.append(dr)
        details[name]['analysis_sample']={'positions':d['positions'].tolist(),'signature':d['sample_hash'],
             'periods':sorted(prep.data[prep.time].unique().tolist()),'clusters':list(map(str,prep.data[prep.cluster].unique())),
             'cohorts':sorted(set(prep.cohorts)-{0.0}),'backend_support_checked':True,
             'sharing_scope':'same estimator family; exposed support/stack rows checked; no cross-family common-sample claim'}
        details[name]['assignments']=draws
        if result.events is not None and not result.events.empty:
            ev=result.events.copy();ev.insert(0,'model',name);events.append(ev)
        clusters=set(map(str,prep.data[prep.cluster])); baseclusters=set(map(str,base['prepared'].data[base['prepared'].cluster]))
        periods=set(prep.data[prep.time]); baseperiods=set(base['prepared'].data[base['prepared'].time])
        diagnostics.append({'model':name,'nobs':len(d['data']),'nclusters':len(clusters),
            'n_treated_clusters':len(set(prep.data.loc[prep.data[COHORT]>0,prep.cluster])),
            'n_control_clusters':len(set(prep.data.loc[prep.data[COHORT]==0,prep.cluster])),
            'cohorts':sorted(set(prep.cohorts)-{0.0}),'periods':sorted(periods),
            'same_sample_as_first':np.array_equal(d['positions'],base['positions']),
            'overlap_with_first':len(set(d['positions'])&set(base['positions'])),
            'clusters_removed_from_first':sorted(baseclusters-clusters),'clusters_added_to_first':sorted(clusters-baseclusters),
            'periods_removed_from_first':sorted(baseperiods-periods),'periods_added_to_first':sorted(periods-baseperiods),
            'missing_rows_removed':d['removed_missing'],'ri_sharing_reason':reason})
    return SuiteResult(pd.concat(results,ignore_index=True),details,
                       {d['name']:details[d['name']]['assignments'] for d in definitions},
                       pd.concat(events,ignore_index=True) if events else pd.DataFrame(),
                       sample_diagnostics=pd.DataFrame(diagnostics),
                       diagnostics=pd.concat(method_diagnostics,ignore_index=True))
