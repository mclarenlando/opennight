# OpenNight Engine

ML system that predicts live attendance (as a range), matches artists to venues, and simulates payouts for different deal structures.

## Easiest way to run it
```
pip3 install numpy pandas scikit-learn joblib
python3 app.py      # opens the OpenNight page in your browser
```

## Developer route (API + tests)
```
pip install -r requirements.txt
python train.py                 # trains, backtests, writes reports/evaluation.md + model.joblib
python -c "import tests.test_core as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]"   # or: pytest
uvicorn api:app --reload        # http://127.0.0.1:8000/docs
```
Endpoints: `GET /match?venue_id=0&dow=5`, `POST /predict-draw`, `POST /simulate-payout`.

## Profiles
On first open the page asks whether you are an artist or a venue, then collects a short profile (saved in your browser only). Artists see ranked venues, their best night at each, and whether a deal meets their minimum pay. Venues see ranked artists for their open nights, using their own capacity, genres, ticket price and costs.

## What's here
- `opennight/pairs.py` scores any artist/venue pair, including profiles typed in by a user
- `opennight/data.py` synthetic data generator (SIMULATED, replace with real events)
- `opennight/models.py` venue-average baseline, quantile gradient-boosting draw model (q10/q50/q90), matcher (audio similarity + predicted fill)
- `opennight/payout.py` compares flat, door-split, and guarantee+split deals across low/mid/high attendance
- `opennight/audio.py` optional librosa clip-to-embedding (untested, librosa wasn't installable where this was built)
- `train.py` time-split backtest, ranking eval, fairness check by artist size
- `api.py` FastAPI service (written but not run, FastAPI wasn't installable where this was built)

## Swapping in real data
Provide two tables and an events table matching the columns in `data.generate()`: artists (listeners, local_share, years_active, embedding), venues (capacity, bar_pull), events (artist_id, venue_id, dow, attendance). Collect from Bandsintown, Songkick, venue pages, or manual entry. Then re-run `train.py` and report only real-data numbers.

## Known limits
- Current metrics are on synthetic data and prove the pipeline, not real-world accuracy.
- `fit` uses a venue's past booking history, which makes new venues a cold-start case.
- Next steps: SHAP for per-prediction explanations, a learned ranker (LightGBM / two-tower), a model card, Docker.
