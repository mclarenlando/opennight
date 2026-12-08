import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from .data import EMB_DIM

FEATURES = ["log_listeners", "log_local", "years_active", "capacity", "bar_pull",
            "weekend", "fit"]


def make_features(df):
    X = pd.DataFrame({
        "log_listeners": np.log1p(df.monthly_listeners),
        "log_local": np.log1p(df.monthly_listeners * df.local_share),
        "years_active": df.years_active,
        "capacity": df.capacity,
        "bar_pull": df.bar_pull,
        "weekend": df.dow.isin([4, 5]).astype(int),
        "fit": df.fit,
    })
    return X[FEATURES]


class VenueMeanBaseline:
    """The dumb model every real model must beat."""
    def fit(self, ev):
        self.means = ev.groupby("venue_id").attendance.mean()
        self.global_mean = ev.attendance.mean()
        return self

    def predict(self, df):
        return df.venue_id.map(self.means).fillna(self.global_mean).to_numpy()


class DrawModel:
    """Predicts an attendance RANGE using quantile gradient boosting (q10/q50/q90)."""
    QUANTILES = (0.1, 0.5, 0.9)

    def fit(self, ev):
        X, y = make_features(ev), ev.attendance
        self.models = {
            q: GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=200,
                                         max_depth=3, learning_rate=0.05,
                                         subsample=0.8, random_state=0).fit(X, y)
            for q in self.QUANTILES}
        return self

    def predict_range(self, df):
        X = make_features(df)
        lo, mid, hi = (self.models[q].predict(X) for q in self.QUANTILES)
        cap = df.capacity.to_numpy()
        lo, mid, hi = (np.clip(a, 0, cap) for a in (lo, mid, hi))
        return np.minimum(lo, mid), mid, np.maximum(hi, mid)

    def explain(self):
        """Global feature importance of the median model (swap in SHAP for per-row reasons)."""
        imp = self.models[0.5].feature_importances_
        return dict(sorted(zip(FEATURES, imp.round(3)), key=lambda t: -t[1]))


class Matcher:
    """Scores artists for a venue: audio similarity to the venue's booking history
    blended with predicted draw as a share of capacity."""
    def __init__(self, draw_model, artists, venues, ev, w_sim=0.5):
        self.dm, self.artists, self.venues, self.w = draw_model, artists, venues.set_index("venue_id"), w_sim
        self.E = artists[[f"e{i}" for i in range(EMB_DIM)]].to_numpy()
        self.centroid = {}
        for v, g in ev.groupby("venue_id"):
            c = self.E[g.artist_id.to_numpy()].mean(axis=0)
            self.centroid[v] = c / np.linalg.norm(c)

    def score(self, venue_id, dow=5, candidates=None):
        a = self.artists if candidates is None else self.artists.loc[self.artists.artist_id.isin(candidates)]
        v = self.venues.loc[venue_id]
        sim = self.E[a.artist_id.to_numpy()] @ self.centroid[venue_id]
        df = a[["artist_id", "monthly_listeners", "local_share", "years_active"]].copy()
        df["venue_id"], df["capacity"], df["bar_pull"] = venue_id, v.capacity, v.bar_pull
        df["dow"], df["fit"] = dow, sim
        lo, mid, hi = self.dm.predict_range(df)
        out = pd.DataFrame({"artist_id": df.artist_id.to_numpy(), "audio_sim": sim,
                            "draw_lo": lo, "draw_mid": mid, "draw_hi": hi})
        out["fill"] = out.draw_mid / v.capacity
        out["score"] = self.w * (out.audio_sim + 1) / 2 + (1 - self.w) * out.fill
        return out.sort_values("score", ascending=False).reset_index(drop=True)
