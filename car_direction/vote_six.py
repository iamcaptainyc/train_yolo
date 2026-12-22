"""One independent vote per model, calibrated on held-out images of the validation split."""

import numpy as np

from realcar_parts import NAMES


VOTERS = ("cfv", "kitti", "orient", "dinov3", "keypoints", "realcars")
EYE = np.eye(3)


REAR = ("Trunk", "Back-bumper", "Back-windshield")
SIDE = ("Front-door", "Back-door", "Front-window", "Back-window", "Rocker-panel")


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


def features(data, zero):
    """Batch the views. Nearest examples contribute to the CFV ballot only."""

    def angles(name):
        views = data[name]
        if name == "orient":
            views = [v["angles"] for v in views]
        rad = np.deg2rad(np.abs((np.asarray(views) - zero[name] + 180) % 360 - 180))
        return np.column_stack(
            (np.cos(rad).mean(1), np.sin(rad).mean(1), np.ptp(rad, axis=1) / np.pi)
        )

    nearest = data["cfv_reference"]
    refs = EYE[[n["cls"] - 1 for n in nearest]]
    count = np.asarray([n["count"] / 13 for n in nearest])[:, None]
    sim = np.asarray([n["score"] for n in nearest])[:, None]
    strength = np.mean([v["strength"] for v in data["orient"]], axis=1)
    dino = data["dinov3"]
    directions = np.asarray([d["directions"] for d in dino])
    probs = np.mean([d["probabilities"] for d in dino], axis=1)
    if not np.all(directions == [0, 45, 90, 135, 180, 135, 90, 45]):
        raise ValueError("Unexpected DINOv3 direction order")
    kp = [r["cls"] if r["valid"] else 0 for r in data["keypoints"]]
    inputs = {
        "cfv": np.hstack([angles("cfv"), refs, refs * count, refs * sim]),
        "kitti": angles("kitti"),
        "orient": np.column_stack((angles("orient"), strength)),
        "dinov3": np.column_stack(
            (probs[:, 0], probs[:, 1:4] + probs[:, 7:4:-1], probs[:, 4])
        ),
        "keypoints": np.eye(4)[kp, 1:],
        "realcars": structural_features(data["realcars800"]),
    }
    if not all(np.isfinite(z).all() for z in inputs.values()):
        raise ValueError("Non-finite vote features")
    return inputs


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
