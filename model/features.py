# features.py
# Turn 21×3 landmarks into normalized, rotation/scale-robust features
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import math
import numpy as np

# MediaPipe/Hands indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

@dataclass
class FeatureResult:
    vec: np.ndarray                      # (D,)
    tip_xy: Tuple[float, float]          # index tip in hand frame
    aperture: float                      # ||thumb_tip - index_tip|| (norm)
    palm_angle_deg: float                # palm normal vs camera +Z (deg)

def _as_np(landmarks) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected (21,3) landmarks, got {arr.shape}")
    return arr

def _hand_basis(L: np.ndarray):
    origin = L[WRIST]
    v_x = L[INDEX_MCP] - origin
    v_y_raw = L[PINKY_MCP] - origin

    scale = np.linalg.norm(L[MIDDLE_MCP] - origin) + 1e-6
    x_hat = v_x / (np.linalg.norm(v_x) + 1e-6)
    v_y = v_y_raw - np.dot(v_y_raw, x_hat) * x_hat
    y_hat = v_y / (np.linalg.norm(v_y) + 1e-6)
    z_hat = np.cross(x_hat, y_hat)
    z_hat /= (np.linalg.norm(z_hat) + 1e-6)
    y_hat = np.cross(z_hat, x_hat)
    y_hat /= (np.linalg.norm(y_hat) + 1e-6)

    R = np.stack([x_hat, y_hat, z_hat], axis=1)  # world→hand
    return origin, R, float(scale)

def _to_hand_frame(L: np.ndarray, origin: np.ndarray, R: np.ndarray, scale: float):
    return (L - origin[None, :]) @ R / (scale + 1e-6)

def _pairwise_dists(points: np.ndarray, idxs: List[int]) -> List[float]:
    d = []
    for i in range(len(idxs)):
        for j in range(i + 1, len(idxs)):
            d.append(float(np.linalg.norm(points[idxs[i]] - points[idxs[j]])))
    return d

def _angle(u: np.ndarray, v: np.ndarray) -> float:
    du = np.linalg.norm(u) + 1e-6
    dv = np.linalg.norm(v) + 1e-6
    c = float(np.dot(u, v) / (du * dv))
    c = max(-1.0, min(1.0, c))
    return math.acos(c)

def _finger_angles(X: np.ndarray) -> List[float]:
    fingers = [
        (INDEX_MCP, 6, 7, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    ]
    angs = []
    for mcp, pip, dip, tip in fingers:
        v_m = X[pip] - X[mcp]
        v_p = X[dip] - X[pip]
        v_d = X[tip] - X[dip]
        angs += [_angle(v_m, v_p), _angle(v_p, v_d)]
    return angs

def extract_features(landmarks: List[Tuple[float, float, float]]) -> FeatureResult:
    L = _as_np(landmarks)
    origin, R, scale = _hand_basis(L)
    X = _to_hand_frame(L, origin, R, scale)

    tip_pair_dists = _pairwise_dists(X, FINGERTIPS)           # 10
    bend_angles = [a / math.pi for a in _finger_angles(X)]    # 8 in [0,1]
    z_depths = [float(X[i, 2]) for i in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]]  # 4

    vec = np.array(tip_pair_dists + bend_angles + z_depths, dtype=np.float32)

    tip_xy = (float(X[INDEX_TIP, 0]), float(X[INDEX_TIP, 1]))
    aperture = float(np.linalg.norm(X[THUMB_TIP] - X[INDEX_TIP]))

    z_hat_world = R[:, 2]
    cosang = float(np.dot(z_hat_world, np.array([0.0, 0.0, 1.0])))
    cosang = max(-1.0, min(1.0, cosang))
    palm_angle_deg = math.degrees(math.acos(cosang))

    return FeatureResult(vec=vec, tip_xy=tip_xy, aperture=aperture, palm_angle_deg=palm_angle_deg)
