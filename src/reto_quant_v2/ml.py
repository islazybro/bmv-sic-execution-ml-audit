"""Origin-only features, purged validation and the closed E4-C ladder."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm,rankdata,spearmanr
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import minimize

MODELS=("zero","mean","ridge","ridge_interactions_huber","tree_depth2","knn_75","knn_150")
LAGS=(1,5,10,20)
MIN_CROSS_SECTION=30
DELTA=1.345


@dataclass(frozen=True)
class Sample:
    origin: int
    maturity: int
    features: np.ndarray
    target: np.ndarray
    scale: np.ndarray


def rank_gauss(values,minimum=MIN_CROSS_SECTION):
    x=np.asarray(values,dtype=float)
    valid=np.isfinite(x).all(axis=1)
    if valid.sum()<minimum:
        return None
    result=np.full_like(x,np.nan)
    u=(rankdata(x[valid],axis=0,method="average")-.5)/valid.sum()
    result[valid]=norm.ppf(np.clip(u,.01,.99))
    return result


def features_at(returns,origin):
    data=np.asarray(returns,dtype=float)
    if not 19<=origin<len(data):
        return None
    hist=data[origin-19:origin+1]
    sigma=hist.std(axis=0,ddof=1)
    sigma=np.where(sigma>1e-12,sigma,np.nan)
    finite = sigma[np.isfinite(sigma)]
    if not len(finite):
        return None,sigma
    vol=sigma/np.median(finite)
    simple=np.column_stack([hist[-lag:].sum(axis=0)/(sigma*np.sqrt(lag)) for lag in LAGS]+[vol])
    return rank_gauss(np.column_stack((simple,simple[:,:4]*vol[:,None]))),sigma


def samples(returns,last_known,horizon=5):
    if not 0<=last_known<len(returns) or horizon<1:
        raise ValueError("INVALID_SAMPLE_WINDOW")
    result=[]
    for origin in range(19,last_known-horizon+1):
        x,scale=features_at(returns,origin)
        if x is not None:
            y=np.prod(1+returns[origin+1:origin+horizon+1],axis=0)-1
            scale=scale*np.sqrt(horizon)
            result.append(Sample(origin,origin+horizon,x,y,scale))
    return result


def purged(rows,origin,embargo=20):
    if embargo<20:
        raise ValueError("EMBARGO_BELOW_20")
    return [r for r in rows if r.maturity<=origin-embargo]


def huber_error(error,delta=DELTA):
    e=np.abs(error)
    return np.where(e<=delta,.5*e*e,delta*(e-.5*delta))


def predictor(name,training):
    if name not in MODELS:
        raise ValueError("UNREGISTERED_MODEL")
    if name=="zero":
        return lambda x:np.zeros(len(x))
    if not training:
        raise ValueError("NO_MATURE_TRAINING_TARGETS")
    x=np.concatenate([r.features for r in training])
    y=np.concatenate([r.target/r.scale for r in training])
    keep=np.isfinite(x).all(axis=1)&np.isfinite(y)
    x,y=x[keep],y[keep]
    if not len(y):
        raise ValueError("NO_MATURE_TRAINING_TARGETS")
    if name=="mean":
        return lambda x:np.full(len(x),y.mean())
    if name=="ridge_interactions_huber":
        design=np.column_stack((np.ones(len(x)),x))
        pen=np.r_[0.,np.full(x.shape[1],.01)]
        def objective(w):
            err=y-design@w
            return huber_error(err).mean()+.5*np.sum(pen*w*w),-design.T@np.clip(err,-DELTA,DELTA)/len(y)+pen*w
        res=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B")
        if not res.success:
            raise ValueError("HUBER_FIT_FAILED")
        return lambda test:res.x[0]+test@res.x[1:]
    columns=slice(None,5)
    if name=="ridge":
        model=Ridge(alpha=.01*len(x))
    elif name=="tree_depth2":
        model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=20,random_state=0)
    else:
        k=int(name.split("_")[-1])
        if len(x)<k:
            raise ValueError("INSUFFICIENT_KNN_SUPPORT")
        model=KNeighborsRegressor(n_neighbors=k,n_jobs=1)
    model.fit(x[:,columns],y)
    return lambda test:model.predict(test[:,columns])


def predict(name,training,row):
    pred=np.full(len(row.features),np.nan)
    valid=np.isfinite(row.features).all(axis=1)
    if valid.any():
        pred[valid]=predictor(name,training)(row.features[valid])*row.scale[valid]
    return pred


def hac(values,origins,lag=5):
    x=np.asarray(values,dtype=float)
    when=np.asarray(origins,dtype=int)
    if len(x)!=len(when) or len(np.unique(when))!=len(x):
        raise ValueError("INVALID_HAC_ORIGINS")
    if len(x)<2:
        return {"mean":float(x.mean()) if len(x) else None,"se":None,"t":None}
    e=x-x.mean()
    pair=np.abs(when[:,None]-when[None,:])
    kernel=np.maximum(1-pair/(lag+1),0)
    variance=max(float(e@kernel@e)/len(x)**2,0)
    se=np.sqrt(variance)
    return {"mean":float(x.mean()),"se":float(se),"t":float(x.mean()/se) if se>0 else None}


def metrics(predictions,reference,actual,scales,origins,nested=None):
    loss, ic, slopes, cw, lo, so, co=[],[],[],[],[],[],[]
    for a,b,y,s,t in zip(predictions,reference,actual,scales,origins,strict=True):
        mask=np.isfinite(a)&np.isfinite(b)&np.isfinite(y)&np.isfinite(s)&(s>0)
        if not mask.any():
            continue
        a,b,y,s=a[mask],b[mask],y[mask],s[mask]
        loss.append(np.mean(s*s*(huber_error((y-a)/s)-huber_error((y-b)/s))))
        lo.append(t)
        if len(a)>1 and np.std(a)>0 and np.std(y)>0:
            ic.append(float(spearmanr(a,y).statistic))
            slopes.append(np.cov(a,y,ddof=1)[0,1]/np.var(a,ddof=1))
            so.append(t)
        if nested is not None:
            cw.append(np.mean((y-b)**2-(y-a)**2+(b-a)**2))
            co.append(t)
    return {"huber_delta_d2":hac(loss,lo),"spearman":float(np.mean(ic)) if ic else None,
            "fama_macbeth":hac(slopes,so),"clark_west":hac(cw,co) if nested else None,
            "matched_origins":len(lo)}


def tilt(base,z,kappa):
    base=np.asarray(base,dtype=float)
    z=np.asarray(z,dtype=float)
    if not 0<=kappa<=1 or not np.isfinite(z).all() or np.any(base<0) or base.sum()<=0:
        raise ValueError("INVALID_SIGNAL_TILT")
    adjusted=base*np.exp(kappa*np.clip(z,-2,2))
    return adjusted/adjusted.sum()


def net_gate(returns, decisions, baseline, fee_by_asset, q3, origins, alpha=.05):
    """Paired net validation. All assets share the same entry/exit/rotation convention."""
    r=np.asarray(returns)
    w,b=np.asarray(decisions),np.asarray(baseline)
    fee=np.asarray(fee_by_asset)
    q3=np.asarray(q3)
    if r.shape!=w.shape or r.shape!=b.shape or fee.shape!=(r.shape[1],) or len(q3)!=len(r):
        raise ValueError("INVALID_ML_GATE_PANEL")
    def net(weights):
        # Independent evaluation slices carry entry and exit; additional L1
        # turnover is a conservative separate penalty for signal churn.
        turn=np.vstack((np.zeros_like(weights[0]),np.abs(np.diff(weights,axis=0))))
        return (weights*r).sum(axis=1)-(2*weights+turn)@fee
    nv, nb=net(w),net(b)
    delta=hac(nv-nb,origins)
    improvement=float(np.mean((nv>q3).astype(float)-(nb>q3).astype(float)))
    lower=delta["mean"]-norm.ppf(1-alpha)*delta["se"] if delta["se"] is not None else None
    passed=bool(lower is not None and lower>0 and improvement>0)
    return {"net_delta":delta,"net_delta_lower":lower,"podium_delta":improvement,"passed":passed,
            "code":"ADMITTED" if passed else "NO_NET_TOURNAMENT_VALUE"}


def ladder_evaluation(returns,last_known,origins_count=16):
    dataset=samples(returns,last_known)
    evaluation=dataset[-origins_count:]
    targets=[r.target for r in evaluation]
    scales=[r.scale for r in evaluation]
    dates=[r.origin for r in evaluation]
    preds={name:[predict(name,purged(dataset,r.origin),r) for r in evaluation] for name in MODELS}
    result={name:metrics(preds[name],preds["zero"],targets,scales,dates) for name in MODELS}
    result["ridge_interactions_huber"]["clark_west"]=metrics(
        preds["ridge_interactions_huber"],preds["ridge"],targets,scales,dates,nested=True)["clark_west"]
    return result

