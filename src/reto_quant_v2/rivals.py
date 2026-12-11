"""Rival priors and local-only anonymous calibration intake."""
import numpy as np

from .rivals_posterior import RivalPosterior, abc_update
import pandas as pd


def q3(market, entrants, families, seed, nu=4):
    if entrants<5 or nu<=2 or not families:
        raise ValueError("INVALID_RIVAL_FIELD")
    mass=np.array([f["mass"] for f in families],dtype=float)
    if np.any(mass<0) or not np.isfinite(mass).all() or not mass.sum()>0:
        raise ValueError("INVALID_RIVAL_MIXTURE")
    n=entrants-1
    ideal=mass/mass.sum()*n
    counts=np.floor(ideal).astype(int)
    counts[np.argsort(-(ideal-counts),kind="stable")[:n-counts.sum()]]+=1
    rng=np.random.default_rng(seed)
    market=np.asarray(market)
    parts=[]
    for fam,num in zip(families,counts,strict=True):
        noise=rng.standard_t(nu,(len(market),num))*np.sqrt((nu-2)/nu)
        jumps=rng.uniform(size=noise.shape)
        parts.append(fam["mean"]+fam["beta"]*market[:,None]+fam["dispersion"]*noise
            -fam.get("jump_loss",0)*(jumps<fam.get("jump_probability",0))
            +fam.get("positive_jump_gain",0)*(jumps>1-fam.get("positive_jump_probability",0)))
    field=np.concatenate(parts,axis=1)
    return np.partition(field,n-3,axis=1)[:,n-3]


def anonymous_vector(path, expected_n):
    frame=pd.read_csv(path,comment="#")
    if list(frame)!=["gain_mxn"] or len(frame)!=expected_n or expected_n<5:
        raise ValueError("ANONYMOUS_VECTOR_SCHEMA_OR_N")
    values=frame.gain_mxn.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("INVALID_RIVAL_GAIN")
    return values
