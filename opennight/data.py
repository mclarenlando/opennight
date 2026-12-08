"""Synthetic data generator.

IMPORTANT: this data is SIMULATED. It exists so the pipeline runs end to end
before you have real event history. Replace `generate()` with your own loader
(see README, "Swapping in real data") and re-report all metrics on real data.
"""
import numpy as np
import pandas as pd

EMB_DIM = 16
N_GENRES = 6


def generate(n_artists=300, n_venues=12, n_events=2500, seed=7):
    rng = np.random.default_rng(seed)

    # Genre centers in embedding space; artists sit near one center.
    centers = rng.normal(0, 1, (N_GENRES, EMB_DIM))
    genre = rng.integers(0, N_GENRES, n_artists)
    emb = centers[genre] + rng.normal(0, 0.5, (n_artists, EMB_DIM))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    artists = pd.DataFrame({
        "artist_id": np.arange(n_artists),
        "genre": genre,
        "monthly_listeners": rng.lognormal(7.0, 1.3, n_artists).astype(int),
        "local_share": rng.beta(2, 8, n_artists),   # share of listeners in the metro
        "years_active": rng.integers(0, 12, n_artists),
    })
    artists[[f"e{i}" for i in range(EMB_DIM)]] = emb

    taste_genre = rng.integers(0, N_GENRES, n_venues)
    taste = centers[taste_genre] + rng.normal(0, 0.3, (n_venues, EMB_DIM))
    taste /= np.linalg.norm(taste, axis=1, keepdims=True)
    venues = pd.DataFrame({
        "venue_id": np.arange(n_venues),
        "capacity": rng.choice([60, 90, 120, 180, 250, 400], n_venues),
        "bar_pull": rng.uniform(0.15, 0.45, n_venues),  # walk-in crowd share
    })
    venues[[f"t{i}" for i in range(EMB_DIM)]] = taste

    # Venues book artists they sonically fit (this is the signal a matcher can learn).
    sim = emb @ taste.T                       # (artists, venues)
    rows = []
    for k in range(n_events):
        v = rng.integers(0, n_venues)
        p = np.exp(4 * sim[:, v]); p /= p.sum()
        a = rng.choice(n_artists, p=p)
        dow = rng.integers(0, 7)
        rows.append((k, a, v, dow))
    ev = pd.DataFrame(rows, columns=["event_id", "artist_id", "venue_id", "dow"])
    ev = ev.merge(artists[["artist_id", "monthly_listeners", "local_share", "years_active"]], on="artist_id")
    ev = ev.merge(venues[["venue_id", "capacity", "bar_pull"]], on="venue_id")
    ev["fit"] = [sim[a, v] for a, v in zip(ev.artist_id, ev.venue_id)]

    weekend = ev.dow.isin([4, 5]).astype(float)
    mean = (ev.monthly_listeners * ev.local_share * 0.012
            + ev.capacity * ev.bar_pull * (0.6 + 0.6 * weekend)
            + 25 * ev.fit.clip(0))
    noise = rng.lognormal(0, 0.25, len(ev))
    ev["attendance"] = np.minimum(ev.capacity, (mean * noise)).round().astype(int)
    ev = ev.sort_values("event_id").reset_index(drop=True)   # event_id acts as time order
    return artists, venues, ev
