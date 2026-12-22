"""One independent vote per model, calibrated on held-out images of the validation split."""

import numpy as np

from realcar_parts import NAMES
from part_fusion import angular_features, part_features, folds_for_images, EYE, tune

VOTERS = ("cfv", "kitti", "orient", "dinov3", "keypoints", "realcars")
DIRECTIONS = ("head", "tail", "side")


REAR = ("Trunk", "Back-bumper", "Back-windshield")
SIDE = ("Front-door", "Back-door", "Front-window", "Back-window", "Rocker-panel")


def structural_features(parts):
    """Structural cues only. Headlights and tail lights are not direction labels."""
    x = part_features(parts)

    def visible(names):
        return np.any(x[:, [NAMES.index(n) for n in names], 0] > 0, axis=1)

    g = visible(("Grille",))
    rear = visible(REAR)
    side = visible(SIDE) | (visible(("Front-wheel",)) & visible(("Back-wheel",)))
    other = (
        REAR
        + SIDE
        + ("Front-wheel", "Back-wheel", "Hood", "Front-bumper", "Windshield")
    )
    z = x[:, [NAMES.index(n) for n in other]].reshape(len(x), -1)
    return np.column_stack((g, rear, side, z))


def direction(name, x, scores):
    idx = scores.argmax(axis=1) + 1
    if name == "realcars":
        # An unobserved grille never implies a rear view. A lamp alone cannot vote.
        return np.where(
            x[:, 1] > 0,
            1,
            np.where(
                ((idx == 2) & (x[:, 2] > 0)) | ((idx == 3) & (x[:, 3] > 0)), idx, 0
            ),
        )
    return idx


def features(raw, cal, parts):
    """Split inputs by network. CFV nearest views are features of the same single voter."""
    x = np.asarray([angular_features(r, cal) for r in raw])
    nearest = [r["cfv_reference"] for r in raw]
    refs = EYE[[n["cls"] - 1 for n in nearest]]
    count = np.asarray([n["count"] / 13 for n in nearest])[:, None]
    sim = np.asarray([n["score"] for n in nearest])[:, None]
    data = (
        np.hstack([x[:, 1:4], refs, refs * count, refs * sim]),
        x[:, 4:7],
        x[:, 7:11],
        x[:, 11:16],
        x[:, 16:19],
        structural_features(parts),
    )
    if not all(np.isfinite(z).all() for z in data):
        raise ValueError("Non-finite vote features")
    return dict(zip(VOTERS, data, strict=True))


def select(votes, weights):
    """Require independent support. Neutral voters give zero weight to all classes."""
    votes = np.asarray(votes)
    weights = np.asarray(weights)
    if (
        votes.shape != weights.shape
        or votes.ndim != 2
        or not np.isin(votes, (0, 1, 2, 3)).all()
        or np.any(votes[:, :4] == 0)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid or missing direction vote")
    weight = np.where(votes == 0, 0.0, weights)
    weight = np.minimum(weight, np.maximum(0, weight.sum(1, keepdims=True) - weight))
    support = votes[:, :, None] == np.arange(1, 4)
    counts = support.sum(axis=1)
    scores = (support * weight[:, :, None]).sum(axis=1)
    valid = np.where(counts >= 2, scores, -np.inf)
    ties = valid == valid.max(1, keepdims=True)
    choice = np.argmax(np.where(ties, counts, -1), axis=1)
    if (counts[np.arange(len(choice)), choice] < 2).any():
        raise ValueError("No direction with at least two votes")
    return choice + 1, scores, weight


def design(name, values):
    active = (
        np.any(values != 0, axis=1)
        if name in ("realcars", "keypoints")
        else np.ones(len(values), dtype=bool)
    )
    if name == "realcars":
        active = values[:, :3].any(axis=1)
    return active, np.column_stack((np.ones(active.sum()), values[active]))


def fit_votes(inputs, truth, images):
    """Weight each direction by its out-of-fold precision. Test labels are never inputs."""
    folds = folds_for_images(images)
    result = {}
    for name in VOTERS:
        active, x = design(name, inputs[name])
        y = np.asarray(truth)[active]
        if not len(y):
            raise ValueError(f"No validation examples for {name}")
        if name == "keypoints":
            held_out = x[:, 1:]
            fit = dict(coef=None)
        else:
            if set(folds[active]) != set(range(5)):
                raise ValueError(f"Too few calibration images for {name}")
            coef, held_out, info = tune(x, EYE[y - 1], folds[active])
            fit = dict(coef=coef.tolist(), **info)
        p = direction(name, x, held_out)
        predicted = [int((p == k).sum()) for k in (1, 2, 3)]
        correct = [int(((p == k) & (y == k)).sum()) for k in (1, 2, 3)]
        precision = [
            c / n if n else float((p == y).mean()) for c, n in zip(correct, predicted)
        ]
        result[name] = dict(**fit, counts=predicted, correct=correct, weights=precision)
    return result


def ballots(inputs, fit):
    votes = np.zeros((len(inputs[VOTERS[0]]), len(VOTERS)), dtype=int)
    weights = np.zeros(votes.shape)
    for j, name in enumerate(VOTERS):
        active, x = design(name, inputs[name])
        model = fit[name]
        z = x[:, 1:] if name == "keypoints" else x @ np.asarray(model["coef"])
        if not np.isfinite(z).all():
            raise ValueError(f"Invalid {name} scores")
        choices = direction(name, x, z)
        votes[active, j] = choices
        weights[active, j] = np.asarray([0.0, *model["weights"]])[choices]
    return votes, weights
