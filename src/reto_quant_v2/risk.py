"""Conditional covariance, explicit tail scenarios and a certified defensive QP."""
import numpy as np
from scipy.optimize import linprog, minimize
from sklearn.covariance import LedoitWolf

METHODS = ("sample_ddof1","lw_identity","lw_constant_correlation","shrunk_ewma",
           "d_ewma_r_shrunk","d_har_r_shrunk")


def history(values, minimum=2):
    x = np.asarray(values, dtype=float)
    if x.ndim!=2 or x.shape[0]<minimum or x.shape[1]<1 or not np.isfinite(x).all():
        raise ValueError("INSUFFICIENT_RETURN_SUPPORT")
    return x


def psd(sigma):
    s = np.asarray(sigma, dtype=float)
    if s.ndim!=2 or s.shape[0]!=s.shape[1] or not np.isfinite(s).all() or not np.allclose(s,s.T,atol=1e-12,rtol=0):
        raise ValueError("NON_SYMMETRIC_COVARIANCE")
    if np.linalg.eigvalsh(s)[0] < -1e-12:
        raise ValueError("NON_PSD_COVARIANCE")
    return s


def har_variance(x):
    x = np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)<21 or np.isinf(x).any():
        raise ValueError("INSUFFICIENT_RETURN_SUPPORT")
    forecasts = []
    for series in (x*x).T:
        observed = series[np.isfinite(series)]
        if not len(observed):
            raise ValueError("INSUFFICIENT_RETURN_SUPPORT")
        unconditional = max(1e-12,float(observed.mean()))
        windows = np.lib.stride_tricks.sliding_window_view(series,21)
        pairs = windows[np.isfinite(windows).all(axis=1)]
        if len(pairs)<2 or not np.isfinite(series[-20:]).all():
            forecasts.append(unconditional)
            continue
        regressors = np.column_stack([pairs[:,-1-k:-1].mean(axis=1) for k in (1,5,20)])
        components = np.array([series[-k:].mean() for k in (1,5,20)])
        scale = np.maximum(regressors.std(axis=0), 1e-12)
        center = regressors.mean(axis=0)
        design = (regressors-center)/scale
        y = pairs[:,-1]
        beta = np.linalg.solve(design.T@design+.01*np.eye(3),design.T@(y-y.mean()))
        pred = y.mean()+((components-center)/scale)@beta
        forecasts.append(max(pred,.01*unconditional,1e-12))
    return np.array(forecasts)


def covariance(values, method="d_har_r_shrunk", decay=.94, shrink=.2):
    sample = np.asarray(values,dtype=float)
    if sample.ndim!=2 or np.isinf(sample).any():
        raise ValueError("INSUFFICIENT_RETURN_SUPPORT")
    valid = np.isfinite(sample).all(axis=1)
    x = history(sample[valid])
    if method not in METHODS or not 0<decay<1 or not 0<=shrink<=1:
        raise ValueError("INVALID_COVARIANCE_SPEC")
    s = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    if method == "sample_ddof1":
        return psd(s)
    if method == "lw_identity":
        return psd(LedoitWolf().fit(x).covariance_)
    sd = np.sqrt(np.maximum(np.diag(s),1e-12))
    scale = np.outer(sd,sd)
    corr = s/scale
    np.fill_diagonal(corr,1)
    n = x.shape[1]
    rho = (corr.sum()-n)/(n*(n-1)) if n>1 else 0
    target = (1-rho)*np.eye(n)+rho*np.ones_like(s)
    if method == "lw_constant_correlation":
        centered = x-x.mean(axis=0)
        products = centered[:,:,None]*centered[:,None,:]/scale
        discrepancy = np.sum((corr-target)**2)
        lam = min(1,float(np.var(products,axis=0,ddof=1).sum()/len(x)/discrepancy)) if discrepancy>0 else 1
        return psd(((1-lam)*corr+lam*target)*scale)
    weights = decay**np.arange(len(sample)-1,-1,-1,dtype=float)[valid]
    weights /= weights.sum()
    centered = x-weights@x
    ewma = (centered*weights[:,None]).T@centered
    if method == "shrunk_ewma":
        return psd((1-shrink)*ewma+shrink*np.diag(np.diag(ewma)))
    d = np.sqrt(har_variance(sample) if method=="d_har_r_shrunk" else np.maximum(np.diag(ewma),1e-12))
    return psd(((1-shrink)*corr+shrink*target)*np.outer(d,d))


def qlike(variance, realized):
    v, r = np.asarray(variance),np.asarray(realized)
    if not np.isfinite(v).all() or not np.isfinite(r).all() or np.any(v<=0) or np.any(r<0):
        raise ValueError("INVALID_QLIKE_INPUT")
    return np.log(v)+r/v


def min_variance(sigma, upper=.5, groups=(), group_caps=()):
    s=psd(sigma)
    n=len(s)
    cap=np.broadcast_to(np.asarray(upper,dtype=float),(n,))
    if not np.isfinite(cap).all() or np.any(cap<0) or len(groups)!=len(group_caps):
        raise ValueError("INVALID_BOUNDS")
    eye=np.eye(n)
    g=np.asarray([eye[list(group)].sum(axis=0) for group in groups]).reshape((-1,n))
    inequalities=np.vstack((-eye,eye,g))
    bound=np.r_[np.zeros(n),cap,np.asarray(group_caps,dtype=float)]
    if not np.isfinite(bound).all() or np.any(bound<0):
        raise ValueError("INVALID_BOUNDS")
    eq=np.ones((1,n))
    start=linprog(np.zeros(n),A_ub=inequalities,b_ub=bound,A_eq=eq,b_eq=[1],bounds=(None,None),method="highs")
    if not start.success:
        raise ValueError("INFEASIBLE_DOMAIN")
    h=s/max(np.max(np.abs(s)),1e-12)
    constraints=({"type":"eq","fun":lambda w:eq@w-1,"jac":lambda w:eq},
                 {"type":"ineq","fun":lambda w:bound-inequalities@w,"jac":lambda w:-inequalities})
    opt=minimize(lambda w:.5*w@h@w,start.x,jac=lambda w:h@w,
                 constraints=constraints,method="SLSQP",options={"ftol":1e-14,"maxiter":2000})
    w=opt.x
    active=np.flatnonzero(bound-inequalities@w<=1e-7)
    # Polish the active face via the equality-constrained normal system.
    A=np.vstack((eq,inequalities[active]))
    kkt=np.block([[h,A.T],[A,np.zeros((len(A),len(A)))]])
    proposed=np.linalg.lstsq(kkt,np.r_[np.zeros(n),1,bound[active]],rcond=None)[0][:n]
    def residual(w):
        return max(abs(w.sum()-1),np.max(np.maximum(inequalities@w-bound,0)))
    if residual(proposed)<=1e-10 and proposed@h@proposed<=w@h@w+1e-12:
        w=proposed
    # Projection of w-gradient onto the same feasible domain gives the KKT map.
    v=w-h@w
    projection=minimize(lambda u:.5*np.sum((u-v)**2),w,jac=lambda u:u-v,
                        constraints=constraints,method="SLSQP",options={"ftol":1e-15,"maxiter":2000})
    from scipy.optimize import nnls
    active=np.flatnonzero(bound-inequalities@w<=1e-9)
    gradient=h@w
    normals=inequalities[active].T
    if len(active):
        centered=normals-normals.mean(axis=0)
        dual=nnls(centered,-gradient+gradient.mean())[0]
    else:
        dual=np.zeros(0)
    total=gradient+normals@dual
    stationarity=float(np.max(np.abs(total-total.mean())))
    complementarity=float(np.max(np.abs(dual*(bound-inequalities@w)[active]),initial=0))
    primal=residual(w)
    mapping=float(np.max(np.abs(projection.x-w)))
    if residual(projection.x)>1e-10 or primal>1e-10 or max(mapping,stationarity,complementarity)>1e-8:
        raise ValueError("CONVERGENCE_FAILURE")
    return w, {"primal":float(primal),"kkt_map":mapping,"stationarity":stationarity,
               "complementarity":complementarity,"variance":float(w@s@w)}


def cvar95(net,axis=0):
    losses=np.sort(-np.asarray(net),axis=axis)
    if losses.shape[axis]<1 or not np.isfinite(losses).all():
        raise ValueError("INVALID_SCENARIO_RETURNS")
    upper=np.moveaxis(losses,axis,0)[::-1]
    k=len(upper)/20
    i=int(k)
    return (upper[:i].sum(axis=0)+(k-i)*upper[i])/k


def fit_future(values,horizon,count,seed,mode="multivariate_t_har",nu=4,block=5):
    if not 1<=horizon<=30 or count<1:
        raise ValueError("INVALID_SCENARIO_DIMENSIONS")
    rng=np.random.default_rng(seed)
    if mode=="block_bootstrap":
        x=np.asarray(values,dtype=float)
        if x.ndim!=2 or x.shape[1]<1 or not 1<=block<=len(x):
            raise ValueError("INVALID_BLOCK_LENGTH")
        starts=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.isfinite(x).all(axis=1),block).all(axis=1))
        if not len(starts):
            raise ValueError("INSUFFICIENT_CONTIGUOUS_BOOTSTRAP_SUPPORT")
        selected=rng.choice(starts,size=(count,(horizon+block-1)//block))
        return x[(selected[:,:,None]+np.arange(block)).reshape(count,-1)[:,:horizon]]
    sample = np.asarray(values,dtype=float)
    if sample.ndim!=2 or np.isinf(sample).any():
        raise ValueError("INSUFFICIENT_RETURN_SUPPORT")
    x = history(sample[np.isfinite(sample).all(axis=1)],21)
    if mode not in {"multivariate_t_har","multivariate_normal"} or nu<=2:
        raise ValueError("INVALID_FUTURE_MODEL")
    sigma=covariance(sample)
    ev,U=np.linalg.eigh(sigma)
    innovation=rng.normal(size=(count,horizon,x.shape[1]))@(U*np.sqrt(np.maximum(ev,0))).T
    if mode=="multivariate_t_har":
        innovation *= np.sqrt((nu-2)/rng.chisquare(nu,size=(count,horizon,1)))
    daily_mean=x.mean(axis=0)
    shrink=min(1., x.var(axis=0,ddof=1).mean()/len(x)/max(daily_mean.var(),1e-12))
    daily_mean=(1-shrink)*daily_mean+shrink*daily_mean.mean()
    standardized=np.ones((count,horizon))
    for day in range(horizon):
        trailing=[(standardized[:,max(0,day-k):day].sum(axis=1)+max(0,k-day))/k for k in (1,5,20)]
        factor=np.sqrt(np.clip(.55+.25*trailing[0]+.13*trailing[1]+.07*trailing[2],.65,1.65))
        innovation[:,day]*=factor[:,None]
        standardized[:,day]=np.mean(innovation[:,day]**2/np.maximum(np.diag(sigma),1e-12),axis=1)
    return np.clip(innovation+daily_mean,-.95,.95)
