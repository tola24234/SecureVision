"""Disabled optional models must not allocate weights or import backends.

On Render's 512 MB free tier the blueprint ships BEHAVIOR_ENABLED=false
(and can ship STUDY_MODEL_ENABLED=false). Those components must then cost
no memory at all: eager loading is skipped and even the heavy imports
(torch / torchvision) are deferred until the component is enabled.
"""

import numpy as np


def test_disabled_behavior_classifier_never_loads_weights(tmp_path, monkeypatch):
    from core.behavior_classifier import BehaviorClassifier

    clf = BehaviorClassifier(
        model_path=str(tmp_path / "missing.pth"), enabled=False, interval=5
    )
    clf._ensure_model()  # what app.py calls eagerly at startup
    assert clf._loaded is False
    assert clf._model is None
    assert clf._failed is False  # not even marked failed: merely disabled
    assert clf.classify(np.zeros((240, 320, 3), dtype=np.uint8)) is None


def test_disabled_behavior_classifier_loads_after_being_enabled(tmp_path):
    """Toggling the model on from Settings must revive lazy loading."""
    import shutil
    from pathlib import Path

    from core.behavior_classifier import BehaviorClassifier

    real = Path("models") / "resnet18_behavior_classifier.pth"
    if not real.exists():  # pragma: no cover - weights present in dev/CI clones
        return
    clf = BehaviorClassifier(model_path=str(real), enabled=False, interval=1)
    clf._ensure_model()
    assert clf._loaded is False
    clf.set_tuning(enabled=True)
    result = clf.classify(np.zeros((240, 320, 3), dtype=np.uint8))
    assert clf._loaded is True
    assert result is not None and result["experimental"] is True


def test_disabled_study_detector_never_loads_weights(tmp_path):
    from core.study_detector import StudyObjectDetector

    det = StudyObjectDetector(
        model_path=str(tmp_path / "missing.pt"), enabled=False, interval=5
    )
    det._ensure_model()
    assert det._loaded is False
    assert det._model is None
    assert det._failed is False
    assert det.detect(np.zeros((240, 320, 3), dtype=np.uint8)) == []
