"""Training and batch prediction for the CNN (PyTorch).

Each training item is one randomly chosen 4 s segment of a recording with
SpecAugment masking. Validation and evaluation score every segment and average
the segment probabilities per recording.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# The default "file_descriptor" strategy keeps one open file per shared tensor, which runs into
# macOS's low open-file limit after a few epochs with several DataLoader workers.
torch.multiprocessing.set_sharing_strategy("file_system")

from config import AudioConfig, ProcessingConfig, SpectrogramConfig, TrainConfig
from src.audio_processing import AudioError
from src.cnn_model import build_model, count_parameters
from src.dataset import Utterance, class_weights
from src.evaluation import compute_eer
from src.image_processing import spec_augment
from src.pipeline import SpectrogramCache, file_to_images


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SpectrogramDataset(Dataset):
    def __init__(self, utts: list[Utterance], audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig,
                 proc_cfg: ProcessingConfig, train: bool, train_cfg: TrainConfig | None = None, cache_root=None):
        self.utts = utts
        self.audio_cfg, self.spec_cfg, self.proc_cfg = audio_cfg, spec_cfg, proc_cfg
        self.train = train
        self.train_cfg = train_cfg or TrainConfig()
        self.cache_root = cache_root
        self._cache = None
        self.epoch = 0

    def __len__(self):
        return len(self.utts)

    def _images(self, utt):
        # Created lazily so each DataLoader worker builds its own cache handle.
        if self._cache is None and self.cache_root is not None:
            self._cache = SpectrogramCache(self.cache_root, self.audio_cfg, self.spec_cfg)
        return file_to_images(utt.path, self.audio_cfg, self.spec_cfg, self.proc_cfg, self._cache, utt.utt_id)

    def __getitem__(self, idx):
        utt = self.utts[idx]
        try:
            images = self._images(utt)
        except AudioError:
            return None
        if not self.train:
            return torch.from_numpy(images).unsqueeze(1), utt.label, idx
        # Seeded per worker, epoch and item so masks differ between epochs but runs are repeatable.
        rng = np.random.default_rng([torch.initial_seed() % 2**32, self.epoch, idx])
        img = images[rng.integers(len(images))]
        c = self.train_cfg
        img = spec_augment(img, rng, c.time_mask, c.freq_mask, c.num_masks)
        return torch.from_numpy(img).unsqueeze(0), utt.label


def collate_train(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    x = torch.stack([b[0] for b in batch])
    y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
    return x, y


def collate_eval(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    x = torch.cat([b[0] for b in batch])
    counts = torch.tensor([b[0].shape[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    idx = torch.tensor([b[2] for b in batch])
    return x, counts, labels, idx


def make_eval_loader(utts, audio_cfg, spec_cfg, proc_cfg, batch_size=32, num_workers=0, cache_root=None):
    ds = SpectrogramDataset(utts, audio_cfg, spec_cfg, proc_cfg, train=False, cache_root=cache_root)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_eval)


@torch.no_grad()
def predict_loader(model: nn.Module, loader, device, utts: list[Utterance], loss_weights=None) -> dict:
    """Segment and recording scores (P(fake)) for every readable recording in the loader.

    `loss_weights` ({0: w_real, 1: w_fake}) makes the reported segment loss use the same
    class weighting as the training loss, so the two curves are comparable.
    """
    model.eval()
    loss_weights = loss_weights or {0: 1.0, 1: 1.0}
    seg_scores, seg_groups, seg_labels, rec_idx, rec_scores = [], [], [], [], []
    seg_loss_sum, weight_sum = 0.0, 0.0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for batch in loader:
        if batch is None:
            continue
        x, counts, labels, idx = batch
        logits = model(x.to(device)).float().cpu()
        seg_y = torch.repeat_interleave(labels, counts).float()
        w = torch.where(seg_y > 0.5, torch.tensor(loss_weights[1]), torch.tensor(loss_weights[0]))
        seg_loss_sum += float((bce(logits, seg_y) * w).sum())
        weight_sum += float(w.sum())
        probs = torch.sigmoid(logits).numpy()
        start = 0
        for c, i in zip(counts.tolist(), idx.tolist()):
            p = probs[start:start + c]
            start += c
            seg_scores.extend(p.tolist())
            seg_groups.extend([utts[i].utt_id] * c)
            seg_labels.extend([utts[i].label] * c)
            rec_idx.append(i)
            rec_scores.append(float(p.mean()))
    if not rec_idx:
        raise RuntimeError("No readable recordings to predict.")
    used = {i for i in rec_idx}
    return {
        "segment_scores": np.asarray(seg_scores),
        "segment_groups": np.asarray(seg_groups),
        "segment_labels": np.asarray(seg_labels),
        "recording_ids": np.asarray([utts[i].utt_id for i in rec_idx]),
        "recording_scores": np.asarray(rec_scores),
        "recording_labels": np.asarray([utts[i].label for i in rec_idx]),
        "recording_attacks": np.asarray([utts[i].attack for i in rec_idx]),
        "segment_loss": seg_loss_sum / max(weight_sum, 1e-12),
        "skipped": [utts[i].utt_id for i in range(len(utts)) if i not in used],
    }


def save_checkpoint(path, model, arch, audio_cfg, spec_cfg, proc_cfg, train_cfg, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_type": "cnn",
        "arch": arch,
        "state_dict": model.state_dict(),
        "audio_cfg": asdict(audio_cfg),
        "spec_cfg": asdict(spec_cfg),
        "proc_cfg": asdict(proc_cfg),
        "train_cfg": asdict(train_cfg),
        "extra": extra or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(path, map_location=device)


def train_cnn(train_utts, dev_utts, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig, proc_cfg: ProcessingConfig,
              train_cfg: TrainConfig, checkpoint_path, cache_root=None, log=print) -> dict:
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    device = pick_device()
    model = build_model(train_cfg.arch, train_cfg.dropout, train_cfg.pretrained).to(device)
    log(f"Device: {device}; {train_cfg.arch} with {count_parameters(model):,} trainable parameters")

    train_labels = np.array([u.label for u in train_utts])
    weights = class_weights(train_labels)
    log(f"Training recordings: {len(train_utts)} (real {int((train_labels == 0).sum())}, "
        f"fake {int((train_labels == 1).sum())}); class weights {weights}")

    train_ds = SpectrogramDataset(train_utts, audio_cfg, spec_cfg, proc_cfg, True, train_cfg, cache_root)
    if train_cfg.balance == "sampler":
        sample_w = np.where(train_labels == 0, weights[0], weights[1])
        sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double), len(train_utts),
                                        replacement=True, generator=torch.Generator().manual_seed(train_cfg.seed))
        loss_weights = {0: 1.0, 1: 1.0}
    else:
        sampler = None
        loss_weights = weights
    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=train_cfg.num_workers, collate_fn=collate_train)
    dev_loader = make_eval_loader(dev_utts, audio_cfg, spec_cfg, proc_cfg, train_cfg.batch_size,
                                  train_cfg.num_workers, cache_root)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    w_real, w_fake = loss_weights[0], loss_weights[1]

    history, best_eer, best_state, stale = [], float("inf"), None, 0
    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()
        train_ds.epoch = epoch
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for batch in train_loader:
            if batch is None:
                continue
            x, y = batch[0].to(device), batch[1].to(device)
            logits = model(x)
            w = torch.where(y > 0.5, torch.full_like(y, w_fake), torch.full_like(y, w_real))
            loss = (bce(logits, y) * w).sum() / w.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += int(((logits > 0).float() == y).sum())
            seen += len(y)

        # Class-weighted dev loss estimates the balanced loss the training batches optimise in both modes.
        dev = predict_loader(model, dev_loader, device, dev_utts, weights)
        val_eer, _ = compute_eer(dev["recording_labels"], dev["recording_scores"])
        val_acc = float(((dev["recording_scores"] >= 0.5) == dev["recording_labels"]).mean())
        scheduler.step(val_eer)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            "train_acc": correct / max(seen, 1),
            "val_loss": dev["segment_loss"],
            "val_acc": val_acc,
            "val_eer": val_eer,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        log(f"Epoch {epoch:2d}: train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | "
            f"dev loss {row['val_loss']:.4f} acc {val_acc:.3f} EER {val_eer:.2%} | {row['seconds']:.0f}s")

        if val_eer < best_eer - 1e-6:
            best_eer, stale = val_eer, 0
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(checkpoint_path, model, train_cfg.arch, audio_cfg, spec_cfg, proc_cfg, train_cfg,
                            {"best_epoch": epoch, "dev_eer": val_eer, "history": history})
        else:
            stale += 1
            if stale >= train_cfg.patience:
                log(f"Early stopping: no dev EER improvement for {train_cfg.patience} epochs.")
                break

    model.load_state_dict(best_state)
    best_epoch = min(history, key=lambda h: h["val_eer"])["epoch"]
    save_checkpoint(checkpoint_path, model, train_cfg.arch, audio_cfg, spec_cfg, proc_cfg, train_cfg,
                    {"best_epoch": best_epoch, "dev_eer": best_eer, "history": history})
    return {"history": history, "best_epoch": best_epoch, "dev_eer": best_eer, "model": model, "device": device}
