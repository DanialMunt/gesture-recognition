# user_gestures.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import deque
import numpy as np
import json
import math

@dataclass
class GestureConfig:
    threshold: float = 0.35   # max L2 distance to accept
    min_frames: int = 3       # consecutive frames required

@dataclass
class GestureTemplates:
    vectors: List[np.ndarray] = field(default_factory=list)
    centroid: Optional[np.ndarray] = None
    cfg: GestureConfig = field(default_factory=GestureConfig)
    def recompute_centroid(self):
        if self.vectors:
            self.centroid = np.mean(np.stack(self.vectors, 0), 0).astype(np.float32)
        else:
            self.centroid = None

class UserGestureStore:
    """
    Disk layout:
      ./user_gestures/{user_id}/templates.npz
      ./user_gestures/{user_id}/config.json
    """
    def __init__(self, user_id: str, root: str = "./user_gestures"):
        self.user_id = user_id
        self.root = Path(root) / user_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.templates: Dict[str, GestureTemplates] = {}
        self._load()

    def _cfg_path(self) -> Path: return self.root / "config.json"
    def _npz_path(self) -> Path: return self.root / "templates.npz"

    def _load(self):
        cfg = {}
        if self._cfg_path().exists():
            cfg = json.loads(self._cfg_path().read_text(encoding="utf-8"))
        arrays = {}
        if self._npz_path().exists():
            with np.load(self._npz_path(), allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}

        self.templates.clear()
        for key, arr in arrays.items():
            if not key.startswith("gesture~"):
                continue
            name = key.split("~", 1)[1]
            vecs = [arr[i].astype(np.float32) for i in range(arr.shape[0])]
            g = GestureTemplates(vectors=vecs)
            if name in cfg:
                g.cfg = GestureConfig(**cfg[name])
            g.recompute_centroid()
            self.templates[name] = g

    def _save(self):
        arrays = {}
        for name, g in self.templates.items():
            if g.vectors:
                arrays[f"gesture~{name}"] = np.stack(g.vectors, 0)
        if arrays:
            np.savez_compressed(self._npz_path(), **arrays)
        else:
            if self._npz_path().exists():
                self._npz_path().unlink(missing_ok=True)
        cfg = {name: {"threshold": gt.cfg.threshold, "min_frames": gt.cfg.min_frames}
               for name, gt in self.templates.items()}
        self._cfg_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # ---- authoring ----
    def begin_gesture(self, name: str, threshold: Optional[float] = None, min_frames: Optional[int] = None):
        g = self.templates.get(name) or GestureTemplates()
        if threshold is not None: g.cfg.threshold = float(threshold)
        if min_frames is not None: g.cfg.min_frames = int(min_frames)
        self.templates[name] = g

    def add_example(self, name: str, vec: np.ndarray):
        g = self.templates.get(name) or GestureTemplates()
        g.vectors.append(vec.astype(np.float32))
        g.recompute_centroid()
        self.templates[name] = g

    def end_gesture(self, name: str):
        self._save()

    def add_examples_and_save(self, name: str, vectors: List[np.ndarray],
                              threshold: Optional[float] = None, min_frames: Optional[int] = None):
        self.begin_gesture(name, threshold, min_frames)
        for v in vectors: self.add_example(name, v)
        self.end_gesture(name)

    # ---- inference ----
    @staticmethod
    def _l2(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _knn_distance(self, vec: np.ndarray, name: str, k: int = 3) -> float:
        g = self.templates.get(name)
        if not g or not g.vectors: return float("inf")
        d = sorted(self._l2(vec, v) for v in g.vectors)
        k = min(k, len(d))
        return float(sum(d[:k]) / k)

    def _centroid_distance(self, vec: np.ndarray, name: str) -> float:
        g = self.templates.get(name)
        if not g or g.centroid is None: return float("inf")
        return self._l2(vec, g.centroid)

    def predict(self, vec: np.ndarray):
        if not self.templates:
            return None, 0.0, {"distance": float("inf"), "using": "none"}
        best_name, best_d, best_using = None, float("inf"), "centroid"
        for name in self.templates.keys():
            d_c = self._centroid_distance(vec, name)
            d_k = self._knn_distance(vec, name, k=3)
            d = min(d_c, d_k)
            using = "centroid" if d_c <= d_k else "knn"
            if d < best_d:
                best_name, best_d, best_using = name, d, using
        conf = 1.0 / (1.0 + best_d) if math.isfinite(best_d) else 0.0
        return best_name, conf, {"distance": best_d, "using": best_using}

    def should_accept(self, label: str, distance: float, history: deque) -> bool:
        g = self.templates.get(label)
        if not g: return False
        if distance > g.cfg.threshold: return False
        need = g.cfg.min_frames
        if need <= 1: return True
        if len(history) < need: return False
        for i in range(1, need + 1):
            if history[-i] != label:
                return False
        return True
