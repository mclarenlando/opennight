import numpy as np
from opennight.data import generate
from opennight.models import DrawModel, VenueMeanBaseline, Matcher
from opennight.payout import simulate

A, V, EV = generate(n_events=800)


def test_draw_range_ordered_and_capped():
    dm = DrawModel().fit(EV)
    lo, mid, hi = dm.predict_range(EV.head(100))
    assert (lo <= mid).all() and (mid <= hi).all()
    assert (hi <= EV.head(100).capacity.to_numpy()).all()


def test_model_beats_baseline():
    tr, te = EV.iloc[:600], EV.iloc[600:]
    b = np.abs(VenueMeanBaseline().fit(tr).predict(te) - te.attendance).mean()
    m = np.abs(DrawModel().fit(tr).predict_range(te)[1] - te.attendance).mean()
    assert m < b


def test_matcher_returns_sorted_scores():
    s = Matcher(DrawModel().fit(EV), A, V, EV).score(0)
    assert s.score.is_monotonic_decreasing and len(s) == len(A)


def test_payout_recommendation_is_valid():
    r = simulate(20, 60, 100)
    assert r["recommended"] in r["deals"]
    assert all(r["deals"][d]["lo"]["artist_pay"] >= 0 for d in r["deals"])
