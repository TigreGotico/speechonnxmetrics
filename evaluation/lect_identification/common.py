"""Shared parts of the Arabic identification scripts: the groups, the fit of the
weights, and the AUC with a bootstrap over speakers."""
import collections
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from speechonnxmetrics.lect_fidelity.arabic import SITE_CLASSES
from speechonnxmetrics.lect_fidelity.identification import IdentificationTable

SEED = 20261217
N_BOOT = 2000
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
#: Standard Arabic is in no group; its readings take part in every site.
REFERENCE_LECTS = ["ar"]
GROUPS = {
    "Egyptian": ["ar-EG"],
    "Levantine": ["apc-JO", "apc-PS", "apc-SY", "apc-LB"],
    "Gulf": ["ar-SA-x-najd", "ar-SA-x-hejaz", "ar-SA-x-qassim", "ar-x-gulf", "afb-AE"],
    "Maghrebi": ["ar-MA", "arq-DZ", "aeb-TN", "mey-MR"],
}
LECTS = REFERENCE_LECTS + [lect for lects in GROUPS.values() for lect in lects]
#: the short names of the groups in the clip lists of the measurement
GROUP_CODES = {"EGY": "Egyptian", "LEV": "Levantine", "GLF": "Gulf", "MAG": "Maghrebi"}
NAMES = list(GROUPS)
PAIRS = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def emissions(directory, clip):
    """The saved log-probabilities of a clip: ``<directory>/<clip id>.npy``, with ``:``
    and ``#`` of the id written as ``_``."""
    return np.load(Path(directory) / (clip.replace(":", "_").replace("#", "_") + ".npy")).astype(np.float64)


def provisional_table():
    """A table with the groups and no weights, to read the evidence before the fit."""
    return IdentificationTable(
        provider="arbtok", backend="arabic_aligner", lects=tuple(LECTS),
        groups={g: tuple(v) for g, v in GROUPS.items()}, weights=dict.fromkeys(SITE_CLASSES, 0.0),
        biases=dict.fromkeys(GROUPS, 0.0), pair_auc={}, min_auc_lower_bound=0.6,
    )


def features(row):
    """``(groups, classes)``: for each class, the sum over the clip's sites of that class
    of the group evidence."""
    x = np.zeros((len(NAMES), len(SITE_CLASSES)))
    for site in row["sites"]:
        c = SITE_CLASSES.index(site["class"])
        for g, name in enumerate(NAMES):
            x[g, c] += site["evidence"][name]
    return x


# ---- conditional logit: score_g = x_g . w + b_g, with b of the first group 0 ----
def fit_clogit(X, y, lam, sample_weight):
    n, _, C = X.shape

    def loss(p):
        w, b = p[:C], np.concatenate([[0.0], p[C:]])
        s = X @ w + b
        m = s.max(1, keepdims=True)
        lse = np.log(np.exp(s - m).sum(1)) + m[:, 0]
        P = np.exp(s - lse[:, None])
        R = P.copy()
        R[np.arange(n), y] -= 1.0
        R *= sample_weight[:, None]
        grad_w = np.einsum("ng,ngc->c", R, X) + 2 * lam * w
        value = -(sample_weight * (s[np.arange(n), y] - lse)).sum() + lam * (w**2).sum()
        return value, np.concatenate([grad_w, R.sum(0)[1:]])

    r = minimize(loss, np.zeros(C + X.shape[1] - 1), jac=True, method="L-BFGS-B")
    return r.x[:C], np.concatenate([[0.0], r.x[C:]])


def balanced_weights(y):
    w = 1.0 / np.bincount(y, minlength=len(NAMES)).astype(float)[y]
    return w * len(y) / w.sum()


def standardiser(X):
    flat = X.reshape(-1, X.shape[2])
    sd = flat.std(0)
    sd[sd == 0] = 1.0
    return flat.mean(0), sd


def folds_by_speaker(speakers, y, k, rng):
    """Speakers dealt to ``k`` folds within each group, in seeded order."""
    fold = {}
    for g in range(len(NAMES)):
        ss = sorted({s for s, yy in zip(speakers, y) if yy == g})
        rng.shuffle(ss)
        for i, s in enumerate(ss):
            fold[s] = i % k
    return np.array([fold[s] for s in speakers])


def cv_loss(X, y, speakers, lam, k=5):
    """Weighted log loss of a 5-fold cross-validation with folds by speaker."""
    fold = folds_by_speaker(speakers, y, k, np.random.default_rng(SEED))
    total = 0.0
    for f in range(k):
        tr, te = fold != f, fold == f
        mu, sd = standardiser(X[tr])
        w, b = fit_clogit((X[tr] - mu) / sd, y[tr], lam, balanced_weights(y[tr]))
        s = ((X[te] - mu) / sd) @ w + b
        m = s.max(1, keepdims=True)
        lse = np.log(np.exp(s - m).sum(1)) + m[:, 0]
        sw = balanced_weights(y[te]) if len(set(y[te])) == len(NAMES) else np.ones(te.sum())
        total += -(sw * (s[np.arange(te.sum()), y[te]] - lse)).sum()
    return total


# ---- measures ----
def boot_weights(speakers, y, n, rng):
    """Speaker bootstrap within each group: clip weight = times its speaker was drawn."""
    clips = collections.defaultdict(list)
    for i, (s, g) in enumerate(zip(speakers, y)):
        clips[g, s].append(i)
    by_group = collections.defaultdict(list)
    for g, s in clips:
        by_group[g].append(s)
    W = np.zeros((n, len(speakers)))
    for g, ss in by_group.items():
        ss = sorted(ss)
        draws = rng.integers(0, len(ss), size=(n, len(ss)))
        for j, s in enumerate(ss):
            count = (draws == j).sum(1)
            for i in clips[g, s]:
                W[:, i] = count
    return W


def weighted_auc(pos, neg, wp, wn):
    """AUC of ``pos`` against ``neg`` with clip weights; ties count half."""
    M = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return float(wp @ M @ wn / (wp.sum() * wn.sum()))


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
