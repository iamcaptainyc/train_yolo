"""Infer a coarse viewing direction from observable Apollo-24 landmarks."""

import ast
import math

import numpy as np


def read_template(path):
    # Parse just the 24x3 numeric template. Never execute the upstream file.
    statements = ast.parse(path.read_text(encoding="utf8")).body
    values = {}

    def number(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (float, int)):
            return n.value
        if isinstance(n, ast.Name):
            return values[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -number(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            return number(n.left) * number(n.right)
        raise ValueError("Unexpected nonnumeric pose entry")

    for item in statements:
        if not isinstance(item, ast.Assign) or not isinstance(item.targets[0], ast.Name):
            continue
        name = item.targets[0].id
        if name in ("FRONT", "BACK"):
            values[name] = number(item.value)
        if name == "CAR_POSE_24":
            table = np.array([[number(v) for v in row.elts] for row in item.value.args[0].elts])
            if table.shape != (24, 3) or values["FRONT"] >= 0 or values["BACK"] <= 0:
                raise ValueError("Unexpected Apollo reference system")
            return table
    raise ValueError("No Apollo-24 pose template")


def geometry(xys, template, threshold=0.25):
    """Reject ambiguous landmarks rather than interpreting a missing lamp as other-end evidence."""
    u, v, score = np.asarray(xys, dtype=np.float64).T
    mask = (score >= threshold) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    active = np.flatnonzero(mask)
    result = dict(cls=0, valid=False, visible=len(active))
    if len(active) < 4 or np.ptp(u[active]) < 0.19:
        return result

    # Confirm bilateral head/tail evidence or a corresponding pair of wheels.
    def paired(a, b, span):
        return bool(mask[a] and mask[b] and abs(u[a] - u[b]) >= span and abs(v[a] - v[b]) < 0.22)

    front = any(paired(a, b, 0.15) and u[a] < u[b] for a, b in [(0, 1), (2, 3), (4, 5)])
    rear = any(paired(a, b, 0.15) and u[a] < u[b] for a, b in [(10, 11), (12, 13), (14, 15), (20, 21)])
    lateral = any(paired(a, b, 0.31) for a, b in [(7, 8), (18, 19)])
    # A weak-perspective horizontal projection u = offset + a*width + b*length.
    x, _, z = template[active].T
    design = np.column_stack((x, z, np.ones_like(x)))
    weights = score[active] ** 2
    coeff = None
    if np.linalg.matrix_rank(design) == 3:
        for _ in range(3):
            w = np.sqrt(weights)
            coeff = np.linalg.lstsq(design * w[:, None], u[active] * w, rcond=None)[0]
            residuals = np.abs(design @ coeff - u[active])
            weights = score[active] ** 2 * np.minimum(1.0, 0.06 / np.maximum(residuals, 1e-8))
        error = float(np.sqrt(np.average(residuals**2, weights=weights)))
        angle = math.degrees(math.atan2(abs(float(coeff[1])), float(coeff[0])))
        result.update(angle=round(angle, 2), error=round(error, 4))
        if error > 0.095:
            return result
        if angle < 39 and front and not rear and not lateral:
            result.update(cls=1, valid=True)
        elif angle > 141 and rear and not front and not lateral:
            result.update(cls=2, valid=True)
        elif 53 < angle < 127 and lateral and not (front or rear):
            result.update(cls=3, valid=True)
    return result
