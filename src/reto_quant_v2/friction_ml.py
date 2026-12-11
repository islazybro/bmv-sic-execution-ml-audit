"""Lag-only forecast of a wide spread or a missing execution side."""
from functools import lru_cache
from .friction_stats import rate_summary
from .spreads import usable_bar
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class FrictionModel:
    def __init__(self, panel, threshold_bps=25, lookback=5, train_window=120, min_samples=60, first=0, *, mode="empirical"):
        if mode not in {"empirical", "logistic_l2"}:
            raise ValueError("UNKNOWN_FRICTION_MODE")
        self.mode = mode
        self.panel = panel
        self.threshold = threshold_bps
        self.lookback = lookback
        self.train_window = train_window
        self.min_samples = min_samples
        self.first = first

    @lru_cache(maxsize=512)
    def features(self, origin):
        if origin-self.first < self.lookback:
            return {}
        past = [self.panel.friction_at(i) for i in range(origin-self.lookback, origin)]
        names = set.intersection(*(set(x) for x in past))
        result = {}
        for ticker in sorted(names):
            op, high, low, close, volume = np.array([s[ticker][:5] for s in past], dtype=float).T
            if not usable_bar(high, low, volume).all():
                continue
            log_return = np.diff(np.log(close))
            row = np.array([np.log(high/low).mean(), np.mean(np.abs(np.log(close/op))),
                            np.log1p(volume).mean(), np.log1p(volume[-1])-np.log1p(volume).mean(),
                            log_return.std(), np.abs(log_return).mean()])
            if np.isfinite(row).all():
                result[ticker] = row
        return result

    def labels(self, origin):
        return {name: int(v[5] == "MISSING_SIDE_NO_FILL" or v[6] >= self.threshold)
                for name,v in self.panel.friction_at(origin).items()}

    def predict(self, origin, tickers=None):
        if self.mode == "empirical":
            return self._empirical(origin, tickers)
        features = self.features(origin)
        requested = tuple(sorted(features)) if tickers is None else tuple(tickers)
        x, y = [], []
        for i in range(max(self.first+self.lookback, origin-self.train_window), origin):
            known = self.labels(i)
            for ticker, row in self.features(i).items():
                if ticker in known:
                    x.append(row)
                    y.append(known[ticker])
        support = len(y)
        status = {"train_samples":support, "last_train_origin":origin-1, "probabilities":{}}
        if support < self.min_samples or len(set(y)) != 2:
            return status | {"state":"INSUFFICIENT_FRICTION_SUPPORT"}
        row_keys = [t for t in requested if t in features]
        if not row_keys:
            return status | {"state":"NO_LAGGED_FEATURES"}
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=0, max_iter=500))
        model.fit(np.array(x), np.array(y))
        probability = model.predict_proba(np.array([features[t] for t in row_keys]))[:,1]
        return status | {"state":"PREDICTED", "probabilities":dict(zip(row_keys, map(float,probability), strict=True))}

    def _empirical(self, origin, tickers):
        # A quote with no side remains an observation even on a flat bar.
        groups = {bucket: {"missing":0, "wide":0, "spread":[], "bars_excluded":0}
                  for bucket in ("Local","SIC")}
        last_class = {}
        for day in range(max(self.first, origin-self.train_window), origin):
            for ticker, observation in self.panel.friction_at(day).items():
                op, high, low, close, volume, state, spread, bucket = observation
                group = groups[bucket]
                last_class[ticker] = bucket
                group["bars_excluded"] += int(not usable_bar(high, low, volume))
                if state == "MISSING_SIDE_NO_FILL":
                    group["missing"] += 1
                elif state == "ADMITTED" and spread is not None and np.isfinite(spread) and spread >= 0:
                    group["spread"].append(spread)
                    group["wide"] += int(spread >= self.threshold)
                else:
                    raise ValueError("INCONSISTENT_QUOTE_STATE")
        summaries = {}
        for bucket, group in groups.items():
            spreads = group["spread"]
            n = len(spreads) + group["missing"]
            summaries[bucket] = {
                "missing_side":rate_summary(group["missing"], n),
                "wide_given_bilateral":rate_summary(group["wide"], len(spreads)),
                "missing_or_wide":rate_summary(group["wide"] + group["missing"], n),
                "conditional_spread_quantiles_bps":dict(zip(("p50","p75","p90"),
                    map(float,np.quantile(spreads,[.5,.75,.9])),strict=True)) if spreads else {},
                "bars_excluded_from_ohlc":group["bars_excluded"],
            }
        requested = sorted(last_class) if tickers is None else tickers
        probabilities = {}
        for ticker in requested:
            if ticker in last_class:
                rate = summaries[last_class[ticker]]["missing_or_wide"]
                if rate["total"] >= self.min_samples:
                    probabilities[ticker] = rate["rate"]
        return {"method":"EMPIRICAL_BY_CLASS", "by_bucket":summaries, "probabilities":probabilities,
                "last_train_origin":origin-1, "train_samples":sum(s["missing_or_wide"]["total"] for s in summaries.values()),
                "state":"PREDICTED" if probabilities else "INSUFFICIENT_FRICTION_SUPPORT"}

    def evaluate(self, origins):
        forecasts, actual = [], []
        for origin in origins:
            predictions = self.predict(origin)["probabilities"]
            # Outcomes are only read for evaluation once the origin forecast is computed.
            labels = self.labels(origin)
            for ticker,value in predictions.items():
                if ticker in labels:
                    forecasts.append(value)
                    actual.append(labels[ticker])
        if not actual:
            return {"matches":0, "brier":None, "log_loss":None}
        return {"matches":len(actual), "brier":float(brier_score_loss(actual,forecasts)),
                "log_loss":float(log_loss(actual,forecasts,labels=[0,1]))}
