"""Conditioned approximate Bayesian update of family masses only."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RivalPosterior:
    mixes: np.ndarray
    distances: np.ndarray
    simulated_count: int
    observed_fields: int

    @property
    def mean(self):
        return self.mixes.mean(axis=0)


def summary(returns):
    return np.quantile(returns,[.50,.90,.99],axis=-1).T


def abc_update(fields, families, alpha, seed, draws=500, keep=50, nu=4):
    """Each field is an anonymous vector and contemporaneous market factor.

    Rows can have different N. The fallible ABC protocol is frozen at the input
    quantiles, conditioning factors, distance and number of draws/retentions.
    """
    factors = np.array([float(f["market_factor"]) for f in fields])
    values = [np.asarray(f["returns"],dtype=float) for f in fields]
    prior = np.asarray(alpha,dtype=float)
    if (len(fields)<3 or len(np.unique(factors))<3 or not np.isfinite(factors).all() or
            any(v.ndim!=1 or len(v)<5 or not np.isfinite(v).all() for v in values)):
        raise ValueError("INSUFFICIENT_CONDITIONED_RIVAL_FIELDS")
    if prior.shape!=(len(families),) or not np.isfinite(prior).all() or np.any(prior<=0) or not 1<=keep<=draws or nu<=2:
        raise ValueError("INVALID_DIRICHLET_PRIOR")
    rng = np.random.default_rng(seed)
    mixtures = rng.dirichlet(prior,size=draws)
    observed = np.array([summary(v) for v in values])
    # Fixed robust per-regime scale, derived only from the calibration fields.
    scale = np.maximum(np.array([np.subtract(*np.quantile(v,[.75,.25])) for v in values]),.005)
    distances = np.empty(draws)
    for i, mix in enumerate(mixtures):
        err = []
        for market, row, target, spread in zip(factors,values,observed,scale,strict=True):
            assigned = rng.choice(len(families),len(row),p=mix)
            noise = rng.standard_t(nu,len(row))*np.sqrt((nu-2)/nu)
            event = rng.random(len(row))
            generated = np.empty(len(row))
            for k,fam in enumerate(families):
                loc = assigned==k
                generated[loc] = (fam["mean"]+fam["beta"]*market+fam["dispersion"]*noise[loc]
                                  -fam.get("jump_loss",0)*(event[loc]<fam.get("jump_probability",0))
                                  +fam.get("positive_jump_gain",0)*(event[loc]>1-fam.get("positive_jump_probability",0)))
            err.extend(((summary(generated)-target)/spread)**2)
        distances[i] = np.sqrt(np.mean(err))
    closest = np.argsort(distances,kind="stable")[:keep]
    return RivalPosterior(mixtures[closest],distances[closest],draws,len(fields))


def posterior_q3(market, entrants, families, posterior, seed, nu):
    from .rivals import q3
    if posterior is None:
        return q3(market,entrants,families,seed,nu)[None,:]
    return np.array([q3(market,entrants,[dict(f,mass=float(m)) for f,m in zip(families,mix,strict=True)],seed,nu)
                     for mix in posterior.mixes])
