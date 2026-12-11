"""The fundamental mean rule uses only matured predictions on purged past origins."""
from functools import lru_cache
import numpy as np
from scipy.stats import spearmanr

from . import ml


def shrink_ic(values, strength=20):
    x = np.asarray(values, dtype=float)
    if strength <= 0 or not np.isfinite(x).all() or np.any(np.abs(x)>1):
        raise ValueError("INVALID_IC_EVIDENCE")
    return max(0., float(x.sum()/(len(x)+strength)))


def fundamental_mean(coefficient, sigma, z):
    sigma, z = np.asarray(sigma), np.asarray(z)
    if sigma.shape != z.shape or not np.isfinite(coefficient) or not 0 <= coefficient <= 1:
        raise ValueError("INVALID_FUNDAMENTAL_RULE")
    return coefficient*sigma*z


class FundamentalSignal:
    """Feature vintages and outcome maturities are distinct reads from the panel."""
    horizon = 5
    embargo = 20
    prior_strength = 20
    min_oos = 5

    def __init__(self, panel, min_window, first=0):
        self.panel = panel
        self.min_window = min_window
        self.first = first

    @lru_cache(maxsize=2048)
    def origin(self, i):
        if i-self.first < 19:
            return None
        history = self.panel.history(i, i-19).returns
        x, sigma = ml.features_at(history, len(history)-1)
        if x is None:
            return None
        return ml.Sample(i,i+self.horizon,x,np.full(len(sigma),np.nan),sigma*np.sqrt(self.horizon))

    @lru_cache(maxsize=2048)
    def matured(self, i):
        row = self.origin(i)
        if row is None:
            return None
        path = self.panel.history(row.maturity,i+1).returns
        target = np.prod(1+path,axis=0)-1
        return ml.Sample(row.origin,row.maturity,row.features,target,row.scale)

    @lru_cache(maxsize=1024)
    def prediction(self, i):
        if i-self.first < 19:
            return None
        row = self.origin(i)
        if row is None:
            return None
        stop = i-self.embargo-self.horizon
        if stop+1-self.first < self.min_window:
            return None
        training = [s for t in range(self.first+19,stop+1) if (s := self.matured(t)) is not None]
        if not training:
            return None
        try:
            return ml.predict("ridge_interactions_huber",training,row)
        except ValueError as error:
            if str(error) not in {"NO_MATURE_TRAINING_TARGETS","HUBER_FIT_FAILED"}:
                raise
            return None

    @lru_cache(maxsize=256)
    def calibrated(self, i):
        n = len(self.panel.tickers)
        if i+1-self.first < self.min_window:
            return np.zeros(n), {"code":"INSUFFICIENT_ML_HISTORY","oos_origins":[],"ic_shrunk":0.,
                                 "ml_min_window":self.min_window,"available_sessions":i+1-self.first}
        # Non-overlapping OOS labels are all known by the decision origin.
        ic, used = [], []
        for t in range(max(self.first+44,i-100),i-self.horizon+1,self.horizon):
            prediction = self.prediction(t)
            row = self.matured(t)
            if prediction is None or row is None:
                continue
            keep = np.isfinite(prediction)&np.isfinite(row.target)
            if keep.sum()<ml.MIN_CROSS_SECTION or np.std(prediction[keep])==0 or np.std(row.target[keep])==0:
                continue
            ic.append(float(spearmanr(prediction[keep],row.target[keep]).statistic))
            used.append(t)
        coefficient = shrink_ic(ic,self.prior_strength) if len(ic)>=self.min_oos else 0.
        info = {"oos_origins":used,"ic_raw":float(np.mean(ic)) if ic else None,"ic_shrunk":coefficient,
                "prior_strength":self.prior_strength,"ml_min_window":self.min_window,
                "embargo_sessions":self.embargo,"label_horizon":self.horizon}
        if len(ic)<self.min_oos:
            return np.zeros(n), info | {"code":"INSUFFICIENT_PURGED_OOS_IC"}
        if coefficient==0:
            return np.zeros(n), info | {"code":"IC_SHRUNK_TO_ZERO"}
        prediction = self.prediction(i)
        if prediction is None:
            return np.zeros(n), info | {"code":"INSUFFICIENT_ML_PREDICTIONS"}
        valid = np.isfinite(prediction)
        sigma = self.origin(i).scale/np.sqrt(self.horizon)
        standardized = prediction[valid]/self.origin(i).scale[valid]
        if valid.sum()<ml.MIN_CROSS_SECTION or standardized.std()==0:
            return np.zeros(n), info | {"code":"INSUFFICIENT_ML_PREDICTIONS"}
        z = np.clip((standardized-standardized.mean())/standardized.std(),-3,3)
        result = np.zeros(n)
        result[valid] = fundamental_mean(coefficient,sigma[valid],z)
        return result, info | {"code":"RULE_ESTIMATED"}
