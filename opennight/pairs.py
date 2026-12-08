"""Score any artist/venue pair, including profiles a user types in (not in the training data).

A typed-in artist or venue has no booking history, so its "sound" is built from the
genres the person picked: the average of the demo artists in those genres.
"""
import numpy as np
import pandas as pd
from .data import EMB_DIM, N_GENRES

BAR_LEVELS = {"quiet": 0.18, "steady": 0.30, "busy": 0.42}   # share of the room that walks in off the street


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _num(x, lo, hi, default):
    try:
        return float(min(hi, max(lo, float(x))))
    except (TypeError, ValueError):
        return default


class PairScorer:
    def __init__(self, matcher, artists, venues):
        self.m = matcher
        self.cols = [f"e{i}" for i in range(EMB_DIM)]
        self.artists = artists.set_index("artist_id")
        self.venues = venues.set_index("venue_id")
        gc = artists.groupby("genre")[self.cols].mean().reindex(range(N_GENRES)).to_numpy()
        self.gc = gc / np.linalg.norm(gc, axis=1, keepdims=True)
        self.neutral = _unit(self.gc.mean(axis=0))
        self.all_artists = [self.artist({"id": int(i)}) for i in self.artists.index]
        self.all_venues = [self.venue({"id": int(i)}) for i in self.venues.index]

    def blend(self, genres):
        g = sorted({int(x) for x in (genres or []) if str(x).lstrip("-").isdigit() and 0 <= int(x) < N_GENRES})
        return _unit(self.gc[g].mean(axis=0)) if g else self.neutral

    def artist(self, s):
        if "id" in s:
            r = self.artists.loc[int(s["id"])]
            return dict(emb=r[self.cols].to_numpy(dtype=float), listeners=float(r.monthly_listeners),
                        local=float(r.local_share), years=float(r.years_active))
        return dict(emb=self.blend(s.get("genres")),
                    listeners=_num(s.get("listeners"), 50, 2_000_000, 1500),
                    local=_num(s.get("local_pct", 25), 1, 95, 25) / 100,
                    years=_num(s.get("years"), 0, 15, 2))

    def venue(self, s):
        if "id" in s:
            i = int(s["id"])
            r = self.venues.loc[i]
            return dict(cap=float(r.capacity), bar=float(r.bar_pull), cent=self.m.centroid[i])
        return dict(cap=_num(s.get("capacity"), 20, 2000, 100),
                    bar=BAR_LEVELS.get(s.get("bar"), 0.30), cent=self.blend(s.get("genres")))

    def score(self, A, V, dow, w=0.5):
        """A and V are equal-length lists of artist()/venue() dicts. dow: int or list of ints."""
        n = len(A)
        sim = np.array([a["emb"] @ v["cent"] for a, v in zip(A, V)])
        df = pd.DataFrame(dict(
            monthly_listeners=[a["listeners"] for a in A], local_share=[a["local"] for a in A],
            years_active=[a["years"] for a in A], capacity=[v["cap"] for v in V],
            bar_pull=[v["bar"] for v in V], dow=np.broadcast_to(np.asarray(dow), (n,)).astype(int), fit=sim))
        lo, mid, hi = self.m.dm.predict_range(df)
        fill = mid / df.capacity.to_numpy()
        return pd.DataFrame(dict(sim=sim, lo=lo, mid=mid, hi=hi,
                                 score=w * (sim + 1) / 2 + (1 - w) * fill))

    def artists_for_venue(self, venue, dow):
        V = [venue] * len(self.all_artists)
        return self.score(self.all_artists, V, dow)

    def venues_for_artist(self, artist, dow):
        A = [artist] * len(self.all_venues)
        return self.score(A, self.all_venues, dow)

    def week(self, artist, venue):
        return self.score([artist] * 7, [venue] * 7, list(range(7)))
