"""Train, backtest, and write reports/evaluation.md. Run: python train.py"""
import json, pathlib
import numpy as np, pandas as pd, joblib
from opennight.data import generate
from opennight.models import VenueMeanBaseline, DrawModel, Matcher

OUT = pathlib.Path("reports"); OUT.mkdir(exist_ok=True)
artists, venues, ev = generate()

# Time-based split: train on the first 80% of events, test on the most recent 20%.
cut = int(len(ev) * 0.8)
train, test = ev.iloc[:cut], ev.iloc[cut:]

# The generator's `fit` uses hidden venue taste. In real use you only know booking history, so
# recompute fit as similarity to the centroid of artists the venue booked in the TRAINING period.
from opennight.data import EMB_DIM
E = artists[[f"e{i}" for i in range(EMB_DIM)]].to_numpy()
cent = {v: (lambda c: c / np.linalg.norm(c))(E[g.artist_id.to_numpy()].mean(axis=0)) for v, g in train.groupby("venue_id")}
train = train.copy(); test = test.copy()
for d in (train, test):
    d["fit"] = [float(E[a] @ cent[v]) for a, v in zip(d.artist_id, d.venue_id)]

base = VenueMeanBaseline().fit(train)
dm = DrawModel().fit(train)
lo, mid, hi = dm.predict_range(test)
y = test.attendance.to_numpy()

mae_base = np.abs(base.predict(test) - y).mean()
mae_model = np.abs(mid - y).mean()
coverage = float(((y >= lo) & (y <= hi)).mean())
width = float((hi - lo).mean())

# Fairness check: error and interval coverage by artist size tercile.
tier = pd.qcut(test.monthly_listeners, 3, labels=["small", "mid", "large"])
fair = pd.DataFrame({"tier": tier, "abs_err": np.abs(mid - y),
                     "base_err": np.abs(base.predict(test) - y),
                     "covered": (y >= lo) & (y <= hi), "bias": mid - y}).groupby("tier", observed=True).agg(
    n=("abs_err", "size"), model_MAE=("abs_err", "mean"), baseline_MAE=("base_err", "mean"),
    coverage=("covered", "mean"), mean_bias=("bias", "mean")).round(2)

# Ranking: for each test event, hide the real artist among 49 random others and see where the matcher ranks them.
matcher = Matcher(dm, artists, venues, train)
rng = np.random.default_rng(1)
ranks = []
for _, r in test.sample(min(200, len(test)), random_state=1).iterrows():
    others = rng.choice(artists.artist_id.drop(r.artist_id), 49, replace=False)
    s = matcher.score(r.venue_id, dow=r.dow, candidates=np.append(others, r.artist_id))
    ranks.append(int(s.index[s.artist_id == r.artist_id][0]) + 1)
ranks = np.array(ranks)
hit10, mrr = float((ranks <= 10).mean()), float((1 / ranks).mean())
random_hit10 = 10 / 50

joblib.dump(dict(dm=dm, matcher=matcher, artists=artists, venues=venues), "model.joblib")
metrics = dict(mae_baseline=round(mae_base, 2), mae_model=round(mae_model, 2),
               interval_coverage_target=0.8, interval_coverage=round(coverage, 3),
               mean_interval_width=round(width, 1), hit_at_10_of_50=round(hit10, 3),
               random_hit_at_10=random_hit10, mrr=round(mrr, 3),
               importances=dm.explain(), n_train=len(train), n_test=len(test))
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)

report = f"""# OpenNight evaluation (SYNTHETIC data)

All numbers below come from simulated events. They show the pipeline works, not how it performs in your city.

## Draw prediction (time-split backtest, {len(test)} test events)
| | MAE (people) |
|---|---|
| Venue-average baseline | {mae_base:.2f} |
| Quantile GBM (median) | {mae_model:.2f} |

80% prediction interval: actual attendance fell inside it **{coverage:.1%}** of the time (target 80%), mean width {width:.0f} people.

## Matching (real artist hidden among 49 random artists)
- Hit@10: **{hit10:.1%}** (random = {random_hit10:.0%}), MRR: **{mrr:.3f}**

## Fairness check by artist size
{fair.to_string()}

Positive mean_bias = the model over-predicts that group. Watch whether small artists get systematically
lower or less reliable predictions, since that would reproduce the gatekeeping this project aims to reduce.

## Top feature importances
{json.dumps(dm.explain(), indent=2)}
"""

open(OUT / "evaluation.md", "w").write(report)
print(json.dumps(metrics, indent=2)); print(fair)
