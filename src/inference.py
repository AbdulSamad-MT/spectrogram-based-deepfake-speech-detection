"""Load a saved model and classify a recording.

Every model file is accompanied by a JSON sidecar (<name>.json) holding the
audio, spectrogram and processing configuration it was trained with, so the
app can list models without importing PyTorch and inference reproduces the
training representation exactly.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np

from config import CLASS_NAMES, FAKE, MODELS_DIR, AudioConfig, ProcessingConfig, SpectrogramConfig, from_dict
from src.audio_processing import preprocess_bytes, preprocess_file
from src.features import extract_features_batch
from src.image_processing import apply_chain_batch
from src.pipeline import segments_to_images


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class ModelInfo:
    path: Path
    name: str
    model_type: str
    representation: str
    chain: str
    arch: str = "-"
    dev_eer: float | None = None
    trained_on: str = ""
    available: bool = True
    note: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        eer = f", dev EER {self.dev_eer:.2%}" if self.dev_eer is not None else ""
        return f"{self.name} [{self.model_type.upper()}, {self.representation}, {self.chain}{eer}]"


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def write_metadata(model_path, model_type, audio_cfg, spec_cfg, proc_cfg, **extra):
    meta = {"model_type": model_type, "audio_cfg": asdict(audio_cfg), "spec_cfg": asdict(spec_cfg),
            "proc_cfg": asdict(proc_cfg), **extra}
    Path(model_path).with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def list_models(models_dir: str | Path = MODELS_DIR) -> list[ModelInfo]:
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    has_torch = torch_available()
    out = []
    for path in sorted(list(models_dir.glob("*.pt")) + list(models_dir.glob("*.joblib"))):
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        mtype = meta.get("model_type", "cnn" if path.suffix == ".pt" else "svm")
        info = ModelInfo(
            path=path, name=path.stem, model_type=mtype,
            representation=meta["spec_cfg"]["representation"], chain=meta["proc_cfg"]["chain"],
            arch=meta.get("arch", "svm" if mtype == "svm" else "cnn"), dev_eer=meta.get("dev_eer"),
            trained_on=meta.get("trained_on", ""), meta=meta)
        if mtype == "cnn" and not has_torch:
            info.available, info.note = False, "PyTorch is not installed"
        out.append(info)
    return out


class Detector:
    def __init__(self, model_type, model, audio_cfg, spec_cfg, proc_cfg, name="model", device="cpu"):
        self.model_type = model_type
        self.model = model
        self.audio_cfg, self.spec_cfg, self.proc_cfg = audio_cfg, spec_cfg, proc_cfg
        self.name = name
        self.device = device

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        path = Path(path)
        if not path.exists():
            raise ModelUnavailable(f"Model file not found: {path}")
        if path.suffix == ".joblib":
            bundle = joblib.load(path)
            return cls("svm", bundle["model"], from_dict(AudioConfig, bundle["audio_cfg"]),
                       from_dict(SpectrogramConfig, bundle["spec_cfg"]),
                       from_dict(ProcessingConfig, bundle["proc_cfg"]), path.stem)
        if path.suffix == ".pt":
            if not torch_available():
                raise ModelUnavailable("PyTorch is not installed, so CNN models cannot be loaded.")
            from src.cnn_model import build_model
            from src.cnn_training import load_checkpoint, pick_device
            device = pick_device()
            ckpt = load_checkpoint(path, device)
            train_cfg = ckpt.get("train_cfg", {})
            model = build_model(ckpt.get("arch", "cnn"), train_cfg.get("dropout", 0.3), pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()
            return cls("cnn", model, from_dict(AudioConfig, ckpt["audio_cfg"]),
                       from_dict(SpectrogramConfig, ckpt["spec_cfg"]),
                       from_dict(ProcessingConfig, ckpt["proc_cfg"]), path.stem, device)
        raise ModelUnavailable(f"Unrecognised model file: {path.name}")

    def predict_images(self, images: np.ndarray) -> np.ndarray:
        """P(fake) for each processed spectrogram image, shape (n_segments,)."""
        if self.model_type == "svm":
            return self.model.predict_proba(extract_features_batch(images, self.proc_cfg.glcm_levels))
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).unsqueeze(1).to(self.device)
            return torch.sigmoid(self.model(x)).cpu().numpy()

    def _run(self, segments, info, t_start):
        raw = segments_to_images(segments, self.audio_cfg, self.spec_cfg)
        processed = apply_chain_batch(raw, self.proc_cfg)
        t_model = time.perf_counter()
        seg_probs = np.asarray(self.predict_images(processed), dtype=np.float64)
        p_fake = float(seg_probs.mean())
        label = FAKE if p_fake >= 0.5 else 1 - FAKE
        return {
            "label": label,
            "label_name": CLASS_NAMES[label],
            "p_fake": p_fake,
            "p_real": 1.0 - p_fake,
            "confidence": p_fake if label == FAKE else 1.0 - p_fake,
            "segment_probs": seg_probs.tolist(),
            "info": info,
            "raw_images": raw,
            "processed_images": processed,
            "model_seconds": time.perf_counter() - t_model,
            "total_seconds": time.perf_counter() - t_start,
        }

    def predict_file(self, path) -> dict:
        t0 = time.perf_counter()
        segments, info = preprocess_file(path, self.audio_cfg)
        return self._run(segments, info, t0)

    def predict_bytes(self, data: bytes, filename: str) -> dict:
        t0 = time.perf_counter()
        segments, info, _, _ = preprocess_bytes(data, filename, self.audio_cfg)
        return self._run(segments, info, t0)
