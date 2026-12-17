#!/usr/bin/env python
"""Write ``speechonnxmetrics/data/lect_identification.json`` from the output of ``evidence.py``.

Usage, from this directory::

    python build_table.py evidence.jsonl provenance.json

The fit uses the clips of the fit part only. For each class of site, the feature of a
group is the sum over the clip's sites of that class of the group's evidence. A
conditional logit with one weight for each class, shared by the groups, and one bias
for each group gives the scores. The features are standardised on the fit part, the L2
penalty of the weights comes from a 5-fold cross-validation by speaker, and the classes
are balanced. The standardisation is then folded into the weights and the biases, so the
library applies the weights to the raw features.

The clip threshold of a group that all its pairs separate is chosen on the fit part: it
gives the best balanced accuracy of the group against all the others. The test part
gives the AUC of each pair and of each such group against the others, with 95%
intervals from 2000 bootstrap draws of speakers within each group.
"""
import importlib.metadata as md
import json
import sys
from pathlib import Path

import numpy as np
from common import (
    GROUPS,
    LAMBDAS,
    LECTS,
    N_BOOT,
    NAMES,
    PAIRS,
    SEED,
    balanced_weights,
    boot_weights,
    cv_loss,
    features,
    fit_clogit,
    interval,
    read_jsonl,
    standardiser,
    weighted_auc,
)

from speechonnxmetrics.lect_fidelity.arabic import SITE_CLASSES
from speechonnxmetrics.lect_fidelity.backends import ArabicAlignerBackend

TABLE = Path(__file__).resolve().parents[2] / "speechonnxmetrics" / "data" / "lect_identification.json"
MIN_AUC_LOWER_BOUND = 0.60


def one_vs_rest(S, g):
    """The score of group ``g`` minus the best score of the other groups."""
    return S[:, g] - np.delete(S, g, axis=1).max(axis=1)


def best_threshold(o, positive):
    """The threshold on ``o`` with the best balanced accuracy: a midpoint between two
    sorted values. The first of equal thresholds wins."""
    v = np.unique(o)
    cuts = (v[:-1] + v[1:]) / 2
    accuracy = [((o[positive] > t).mean() + (o[~positive] <= t).mean()) / 2 for t in cuts]
    return float(cuts[int(np.argmax(accuracy))])


def counts(rows):
    out = {}
    for part in ("fit", "test"):
        out[part] = {}
        for g in NAMES:
            r = [x for x in rows if x["part"] == part and x["group"] == g]
            out[part][g] = {
                "clips": len(r),
                "speakers": len({x["speaker"] for x in r}),
                "scored": sum(x["status"] == "scored" for x in r),
                "refused": sum(x["status"] == "refused" for x in r),
            }
    return out


def main(evidence_path, provenance_path):
    rows = read_jsonl(evidence_path)
    scored = [r for r in rows if r["status"] == "scored"]
    fit = [r for r in scored if r["part"] == "fit"]
    test = [r for r in scored if r["part"] == "test"]
    Xf, Xt = np.stack([features(r) for r in fit]), np.stack([features(r) for r in test])
    yf = np.array([NAMES.index(r["group"]) for r in fit])
    yt = np.array([NAMES.index(r["group"]) for r in test])
    speakers_fit = [r["speaker"] for r in fit]

    lam = min(LAMBDAS, key=lambda lam: cv_loss(Xf, yf, speakers_fit, lam))
    mu, sd = standardiser(Xf)
    w, b = fit_clogit((Xf - mu) / sd, yf, lam, balanced_weights(yf))
    weights = w / sd
    biases = b - float(w @ (mu / sd))
    Sf, St = Xf @ weights + biases, Xt @ weights + biases

    W = boot_weights([r["speaker"] for r in test], yt, N_BOOT, np.random.default_rng(SEED))
    ones = np.ones(len(yt))
    pairs, pair_draws = [], []
    for a, c in PAIRS:
        ia, ic = NAMES.index(a), NAMES.index(c)
        d = St[:, ia] - St[:, ic]
        P, N = yt == ia, yt == ic
        auc = weighted_auc(d[P], d[N], ones[P], ones[N])
        draws = [weighted_auc(d[P], d[N], wt[P], wt[N]) for wt in W]
        pairs.append({"groups": [a, c], "auc": auc, "auc_95ci": interval(draws)})
        pair_draws.append(draws)
    mean_pair_auc = {"auc": float(np.mean([p["auc"] for p in pairs])), "auc_95ci": interval(np.mean(pair_draws, axis=0))}
    separable = {(p["groups"][0], p["groups"][1]) for p in pairs if p["auc_95ci"][0] > MIN_AUC_LOWER_BOUND}

    verdicts = {}
    for g, name in enumerate(NAMES):
        if not all((name, h) in separable or (h, name) in separable for h in NAMES if h != name):
            continue
        t = best_threshold(one_vs_rest(Sf, g), yf == g)
        o, P = one_vs_rest(St, g), yt == g
        sens = [float((wt[P] * (o[P] > t)).sum() / wt[P].sum()) for wt in W]
        spec = [float((wt[~P] * (o[~P] <= t)).sum() / wt[~P].sum()) for wt in W]
        verdicts[name] = {
            "threshold": t,
            "score": f"the score of {name} minus the best score of the other groups",
            "fit": {"sensitivity": float((one_vs_rest(Sf, g)[yf == g] > t).mean()),
                    "specificity": float((one_vs_rest(Sf, g)[yf != g] <= t).mean())},
            "test": {
                "clips": int(P.sum()), "other_clips": int((~P).sum()),
                "auc": weighted_auc(o[P], o[~P], ones[P], ones[~P]),
                "auc_95ci": interval([weighted_auc(o[P], o[~P], wt[P], wt[~P]) for wt in W]),
                "sensitivity": float((o[P] > t).mean()), "sensitivity_95ci": interval(sens),
                "specificity": float((o[~P] <= t).mean()), "specificity_95ci": interval(spec),
            },
        }

    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    provenance["model"]["revision"] = ArabicAlignerBackend().model.revision
    provenance["counts"] = counts(rows)
    provenance["fit"] = {
        "method": "conditional logit, one weight for each site class shared by the groups, one bias for each "
        "group, balanced classes, L2 penalty on the weights chosen by 5-fold cross-validation by speaker",
        "l2": lam, "standardised_weights": w.tolist(), "standardised_biases": b.tolist(),
        "feature_mean": mu.tolist(), "feature_std": sd.tolist(),
    }
    provenance["measured_with"] = {p: md.version(p) for p in ("speechonnxmetrics", "numpy", "scipy")}
    entry = {
        "provider": "arbtok",
        "backend": "arabic_aligner",
        "lects": LECTS,
        "groups": GROUPS,
        "weights": dict(zip(SITE_CLASSES, weights.tolist())),
        "biases": dict(zip(NAMES, biases.tolist())),
        "release_rule": {
            "min_auc_lower_bound": MIN_AUC_LOWER_BOUND,
            "rule": "a pair of groups gets a verdict only when the lower bound of its held-out AUC for one clip "
            "is above this value",
        },
        "pairs": pairs,
        "mean_pair_auc": mean_pair_auc,
        "verdicts": verdicts,
        "provenance": provenance,
    }
    TABLE.write_text(json.dumps({"tables": [entry]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"clips in {len(rows)}, fit {len(fit)}, test {len(test)}; l2 {lam}; separable {sorted(separable)}; "
          f"mean pair AUC {json.dumps(mean_pair_auc)}")
    for name, v in verdicts.items():
        print(name, json.dumps(v["test"]))
    print(f"written {TABLE}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
