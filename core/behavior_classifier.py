"""
BehaviorClassifier — EXPERIMENTAL ResNet18 video-frame classifier.

Checkpoint:  models/resnet18_behavior_classifier.pth
Contents:    model_state_dict, class_mapping, model_name, num_classes
Classes:     aggressive = 0, non_aggressive = 1

Status: EXPERIMENTAL — RESEARCH / EVALUATION ONLY.
The model was trained on only 11 videos, so its predictions are NOT
reliable and MUST NOT be treated as confirmed aggression.  It never
triggers alerts, recordings, events or any other security action on its
own; results are displayed with an explicit EXPERIMENTAL label so a human
operator can review them.

Implementation notes
--------------------
- The architecture is torchvision's resnet18 with the final fully
  connected layer replaced by nn.Linear(512, 2) (num_classes from the
  checkpoint).  The state_dict keys (conv1.weight … fc.weight) match
  torchvision's naming, so load_state_dict(strict=True) validates the
  reconstruction.
- Preprocessing: BGR frame → RGB → resize 224x224 → tensor/255 →
  ImageNet normalization (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- The model is loaded once (lazily, under a lock) and kept in eval mode;
  inference runs under torch.no_grad().  classify() is throttled by an
  interval counter and returns the cached result in between, so the
  classifier never runs on every frame.
- All failures (missing file, corrupted checkpoint, inference error)
  degrade to {'available': False} payloads, never exceptions.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ImageNet normalization used during training.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXPERIMENTAL_LABEL = "EXPERIMENTAL"


def _resolve_device() -> str:
    forced = os.environ.get("YOLO_DEVICE", "").strip().lower()
    if forced and forced != "auto":
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


class BehaviorClassifier:
    """EXPERIMENTAL frame-level aggressive/non-aggressive classifier."""

    def __init__(
        self,
        model_path: str = "models/resnet18_behavior_classifier.pth",
        enabled: bool = True,
        interval: int = 25,
    ) -> None:
        self.model_path = model_path
        self.enabled = bool(enabled)
        self.interval = max(1, int(interval))

        self._model = None
        self._class_mapping: Dict[str, int] = {}
        self._idx_to_label: Dict[int, str] = {}
        self._loaded = False
        self._failed = False
        self._device = "cpu"
        self._load_lock = threading.Lock()

        self._tick = 0
        self._cache: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Status / tuning
    # ------------------------------------------------------------------

    @property
    def model_info(self) -> dict:
        return {
            "enabled": self.enabled,
            "loaded": self._loaded and self._model is not None,
            "available": not self._failed,
            "path": self.model_path,
            "classes": dict(self._class_mapping),
            "num_classes": len(self._class_mapping),
            "interval": self.interval,
            "device": self._device,
            "experimental": True,
        }

    def set_tuning(self, enabled=None, interval=None) -> None:
        if enabled is not None:
            self.enabled = bool(enabled)
        if interval is not None:
            self.interval = max(1, int(interval))

    def unload(self) -> None:
        with self._load_lock:
            self._model = None
            self._loaded = False
            self._cache = None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def classify(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Classify one BGR frame.  Returns a dict (never raises):

            {
              "available": bool,
              "label": str,            # 'aggressive' | 'non_aggressive'
              "confidence": float,     # softmax probability of the label
              "probabilities": {name: float},
              "experimental": True,   # ALWAYS True — see module docstring
            }

        Returns None when disabled or when no result is available yet.
        """
        if not self.enabled:
            return None
        self._tick += 1
        # Run real inference on ticks 1, 1+interval, 1+2*interval, … and
        # serve the cached result in between.  interval == 1 therefore
        # classifies EVERY frame (used by the test-suite).
        if (self._tick - 1) % self.interval != 0:
            return self._cache
        result = self._run_inference(frame)
        self._cache = result
        return result

    def _run_inference(self, frame: np.ndarray) -> Optional[Dict]:
        self._ensure_model()
        model = self._model
        if model is None:
            return None
        try:
            import torch

            tensor = self._preprocess(frame)
            dev = self._device
            tensor = tensor.to(dev)
            model_dev = model.to(dev)
            with torch.no_grad():
                logits = model_dev(tensor)
                probs = torch.softmax(logits, dim=1)[0]
            values = probs.detach().cpu().tolist()
            best = int(max(range(len(values)), key=lambda i: values[i]))
            label = self._idx_to_label.get(best, str(best))
            return {
                "available": True,
                "label": label,
                "confidence": round(float(values[best]), 4),
                "probabilities": {
                    self._idx_to_label.get(i, str(i)): round(float(v), 4)
                    for i, v in enumerate(values)
                },
                "experimental": True,
            }
        except Exception as exc:
            logger.warning("Behavior classifier inference failed: %s", exc)
            return self._cache

    def _preprocess(self, frame: np.ndarray):
        import torch

        if frame is None or frame.size == 0:
            raise ValueError("empty frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - _MEAN) / _STD
        # HWC (RGB) -> CHW tensor with batch dimension.
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0)
        return tensor

    # ------------------------------------------------------------------
    # Model loading (exactly once)
    # ------------------------------------------------------------------

    def _resolve_path(self) -> Path:
        p = Path(self.model_path)
        if p.is_absolute():
            return p
        return _PROJECT_ROOT / p

    def _ensure_model(self) -> None:
        # Never load weights (or even import torch/torchvision) while the
        # classifier is disabled. This keeps the optional component's
        # full memory cost off hosts that run with BEHAVIOR_ENABLED=false
        # (e.g. Render's 512 MB free instances). Enabling it from the
        # Settings page or environment makes the next classify() call
        # load the checkpoint lazily.
        if not self.enabled:
            return
        if self._loaded or self._failed:
            return
        with self._load_lock:
            if self._loaded or self._failed:
                return
            path = self._resolve_path()
            try:
                if not path.exists():
                    raise FileNotFoundError(str(path))
                import torch
                import torch.nn as nn
                from torchvision.models import resnet18  # type: ignore

                checkpoint = torch.load(
                    str(path), map_location="cpu", weights_only=False
                )
                if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                    raise ValueError("checkpoint is missing 'model_state_dict'")

                class_mapping = checkpoint.get("class_mapping") or {}
                num_classes = int(
                    checkpoint.get(
                        "num_classes",
                        len(class_mapping) or 2,
                    )
                )
                state_dict = checkpoint["model_state_dict"]

                model = resnet18(weights=None)
                model.fc = nn.Linear(model.fc.in_features, num_classes)
                model.load_state_dict(state_dict, strict=True)
                model.eval()

                # Release the unpickled checkpoint container promptly. The
                # raw file bytes and the dict scaffolding are only needed
                # during load; dropping them early keeps peak memory lower
                # on RAM-capped hosts (Render free tier is 512 MB).
                self._model = model
                self._class_mapping = {
                    str(k): int(v) for k, v in class_mapping.items()
                }
                self._idx_to_label = {v: k for k, v in self._class_mapping.items()}
                del checkpoint, state_dict, class_mapping
                import gc

                gc.collect()

                self._device = _resolve_device()
                self._loaded = True
                logger.info(
                    "Behavior classifier (EXPERIMENTAL) loaded: %s — classes=%s "
                    "device=%s interval=%d",
                    path, self._class_mapping, self._device, self.interval,
                )
            except FileNotFoundError:
                self._failed = True
                logger.error(
                    "Behavior classifier checkpoint not found: '%s' — "
                    "experimental classification disabled.",
                    path,
                )
            except Exception as exc:
                self._failed = True
                logger.error(
                    "Failed to load behavior classifier '%s': %s — "
                    "experimental classification disabled.", path, exc,
                )
