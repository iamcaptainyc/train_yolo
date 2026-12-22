"""Paired changes on the same car crops. Only validation labels enter fitting."""

import numpy as np

from decision import folded, classify
from five import fuse_five
from realcar_parts import NAMES

EYE = np.eye(3)
GRILLE = NAMES.index("Grille")
ARMS = ("grille", "without_grille", "all_parts")
RIDGE = (0.01, 0.1, 1.0, 10.0, 100.0)


def direction_features(raw, cal, short):
    """Return the unmodified published audit result and a full-coverage feature vector."""
    prior = classify(folded(raw["cfv"][0], 0))
    legacy = fuse_five(prior, raw, cal["fit"], cal["settings"], short)[0]
    return legacy, angular_features(raw, cal)


def angular_features(raw, cal):
    """The deployed model has no prior label or nearest-neighbor fallback."""
    feats = [1.0]
    for model in ("cfv", "kitti", "orient"):
        views = raw[model] if model != "orient" else raw[model]["angles"]
        rad = np.deg2rad([folded(v, cal["fit"][model]["zero"]) for v in views])
        feats.extend([np.cos(rad).mean(), np.sin(rad).mean(), np.ptp(rad) / np.pi])
    feats.append(np.mean(raw["orient"]["strength"]))
    dino = raw["dinov3"]
    probs = np.mean(dino["probabilities"], axis=0)
    directions = np.asarray(dino["directions"])
    feats.extend(probs[directions == a].sum() for a in range(0, 181, 45))
    kp = raw["keypoints"]
    feats.extend(EYE[kp["cls"] - 1] if kp["valid"] else np.zeros(3))
    return feats


def part_features(records):
    """Each part contributes its top two confidences, relative size and lateral offset."""
    result = np.zeros((len(records), len(NAMES), 4))
    for j, items in enumerate(records):
        for item in sorted(items, key=lambda v: v[1], reverse=True):
            idx, conf, area, x, y, w, h = item
            if (
                not np.isfinite(item).all()
                or int(idx) != idx
                or not 0 <= idx < len(NAMES)
                or not 0 < conf <= 1
                or not 0 <= area <= 1
            ):
                raise ValueError("Invalid part detection")
            f = result[j, int(idx)]
            if f[0] == 0:
                f[:] = conf, 0.0, np.sqrt(area), conf * abs(2 * x - 1)
            elif f[1] == 0:
                f[1] = conf
    return result


def folds_for_images(ids):
    unique, inverse = np.unique(ids, return_inverse=True)
    if len(unique) < 5:
        raise ValueError("Need at least five calibration images")
    return (np.random.default_rng(42).permutation(len(unique)) % 5)[inverse]


def ridge(x, y, alpha):
    gram = x.T @ x
    return np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), x.T @ y)


def tune(x, y, fold):
    """Choose regularization by out-of-fold squared score error on validation images."""
    best = None
    for alpha in RIDGE:
        pred = np.empty_like(y)
        for f in range(5):
            train = fold != f
            pred[~train] = x[~train] @ ridge(x[train], y[train], alpha)
        mse = float(np.mean((y - pred) ** 2))
        if best is None or mse < best[0]:
            best = (mse, alpha, pred)
    mse, alpha, pred = best
    return ridge(x, y, alpha), pred, dict(alpha=alpha, validation_mse=mse)


def correction(parts, scores, arm):
    """Zero evidence gives a zero correction. The baseline is frozen in all arms."""
    if arm not in ARMS:
        raise ValueError(arm)
    take = np.ones(len(NAMES), dtype=bool)
    if arm == "grille":
        take[:] = False
    take[GRILLE] = arm != "without_grille"
    p = parts[:, take].reshape(len(scores), -1)
    return np.hstack([p] + [p * s[:, None] for s in scores.T])


def experiment(cal, tests):
    """Test inputs never supply labels. No manual probabilities or angle thresholds are fitted on test."""
    y = EYE[np.asarray(cal["truth"]) - 1]
    folds = folds_for_images(cal["image"])
    coef, oof, settings = tune(cal["features"], y, folds)
    model = {"angular": dict(weights=coef.tolist(), **settings)}
    results = {k: {} for k in tests}
    for method, base in (("legacy", EYE[cal["legacy"] - 1]), ("angular", oof)):
        baselines = {
            k: (EYE[t["legacy"] - 1] if method == "legacy" else t["features"] @ coef)
            for k, t in tests.items()
        }
        for k, v in baselines.items():
            results[k][method] = {"before": np.argmax(v, axis=1) + 1}
        for arm in ARMS:
            data = correction(cal["parts"], base, arm)
            delta, _, info = tune(data, y - base, folds)
            model[f"{method}_{arm}"] = dict(weights=delta.tolist(), **info)
            for k, s in baselines.items():
                extra = correction(tests[k]["parts"], s, arm) @ delta
                new = np.argmax(s + extra, axis=1) + 1
                results[k][method][arm] = new
    return results, model
