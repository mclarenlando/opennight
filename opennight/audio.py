"""Optional: turn a real audio clip into the embedding the matcher uses (needs `librosa`).
Hand-built timbre/rhythm vector projected to EMB_DIM; swap in a pretrained model (e.g. CLAP) for better results.
Untested here: librosa was not installable in the build environment."""
import numpy as np
from .data import EMB_DIM


def clip_to_embedding(path, seed=0):
    import librosa  # lazy import so the rest of the project runs without it
    y, sr = librosa.load(path, sr=22050, duration=60)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    rms = float(librosa.feature.rms(y=y).mean())
    cent = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    f = np.concatenate([mfcc, [tempo / 200, rms * 10, cent / 4000]])
    f = (f - f.mean()) / (f.std() + 1e-9)
    proj = np.random.default_rng(seed).normal(0, 1, (len(f), EMB_DIM))
    e = f @ proj
    return e / np.linalg.norm(e)
