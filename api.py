"""FastAPI service. Run: python train.py && uvicorn api:app --reload   (docs at /docs)"""
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from opennight.payout import simulate

art = joblib.load("model.joblib")
dm, matcher, artists, venues = art["dm"], art["matcher"], art["artists"], art["venues"]
app = FastAPI(title="OpenNight Engine")


class DrawReq(BaseModel):
    artist_id: int
    venue_id: int
    dow: int = 5            # 0=Mon ... 6=Sun


class PayoutReq(DrawReq):
    ticket_price: float = 12.0
    venue_cost: float = 200.0
    bar_per_head: float = 9.0


def _predict(artist_id, venue_id, dow):
    if artist_id not in set(artists.artist_id) or venue_id not in set(venues.venue_id):
        raise HTTPException(404, "unknown artist_id or venue_id")
    s = matcher.score(venue_id, dow, candidates=[artist_id]).iloc[0]
    return s


@app.get("/match")
def match(venue_id: int, dow: int = 5, k: int = 10):
    if venue_id not in set(venues.venue_id):
        raise HTTPException(404, "unknown venue_id")
    return matcher.score(venue_id, dow).head(k).round(3).to_dict("records")


@app.post("/predict-draw")
def predict_draw(r: DrawReq):
    s = _predict(r.artist_id, r.venue_id, r.dow)
    return dict(low=round(s.draw_lo), median=round(s.draw_mid), high=round(s.draw_hi),
                note="80% interval", top_drivers=dm.explain())


@app.post("/simulate-payout")
def simulate_payout(r: PayoutReq):
    s = _predict(r.artist_id, r.venue_id, r.dow)
    return simulate(s.draw_lo, s.draw_mid, s.draw_hi, r.ticket_price, r.venue_cost, r.bar_per_head)
