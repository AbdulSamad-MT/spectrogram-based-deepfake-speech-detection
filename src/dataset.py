"""ASVspoof 2019 LA protocol reader, plus a generic real/fake folder source (e.g. for WaveFake).

Expected layout (as extracted from LA.zip):

    <root>/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt
    <root>/LA/ASVspoof2019_LA_{train,dev,eval}/flac/<utterance>.flac

`root` may point either at the folder containing LA/ or at LA/ itself.
Protocol lines look like: "LA_0079 LA_T_1138215 - - bonafide"
(speaker, utterance, unused, attack system or "-", key).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import FAKE, REAL, SEED
from src.audio_processing import SUPPORTED_EXTENSIONS

SPLITS = {
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}
KEY_TO_LABEL = {"bonafide": REAL, "spoof": FAKE}


class DatasetError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    path: Path
    label: int
    speaker: str = "-"
    attack: str = "-"
    split: str = "-"


def find_la_root(root: str | Path) -> Path:
    root = Path(root).expanduser()
    for candidate in (root / "LA", root):
        if (candidate / "ASVspoof2019_LA_cm_protocols").is_dir():
            return candidate
    raise DatasetError(
        f"ASVspoof 2019 LA not found under '{root}'. Expected '{root}/LA/ASVspoof2019_LA_cm_protocols/'. "
        "Download LA.zip from https://datashare.ed.ac.uk/handle/10283/3336 and pass its extraction "
        "folder with --data-root or the ASVSPOOF_ROOT environment variable."
    )


def _audio_path(audio_dir: Path, utt_id: str) -> Path:
    flac = audio_dir / f"{utt_id}.flac"
    if flac.exists():
        return flac
    wav = audio_dir / f"{utt_id}.wav"
    return wav if wav.exists() else flac


def load_protocol(root: str | Path, split: str, check_files: bool = True) -> list[Utterance]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    la = find_la_root(root)
    audio_folder, protocol_name = SPLITS[split]
    protocol = la / "ASVspoof2019_LA_cm_protocols" / protocol_name
    audio_dir = la / audio_folder / "flac"
    if not protocol.exists():
        raise DatasetError(f"Protocol file missing: {protocol}")
    if check_files and not audio_dir.is_dir():
        raise DatasetError(f"Audio folder missing: {audio_dir}")

    utts = []
    for line_no, line in enumerate(protocol.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5 or parts[4] not in KEY_TO_LABEL:
            raise DatasetError(f"{protocol.name}:{line_no}: unexpected line '{line}'")
        speaker, utt_id, _, attack, key = parts
        utts.append(Utterance(utt_id, _audio_path(audio_dir, utt_id), KEY_TO_LABEL[key], speaker, attack, split))

    if check_files:
        missing = [u.path for u in utts if not u.path.exists()]
        if missing:
            raise DatasetError(f"{len(missing)} audio files listed in {protocol.name} are missing, e.g. {missing[0]}")
    return utts


def load_folder_pair(real_dir: str | Path, fake_dir: str | Path, split: str = "external") -> list[Utterance]:
    """Real and fake recordings from two folders (searched recursively). Used for WaveFake/LJSpeech."""
    utts = []
    for folder, label in ((real_dir, REAL), (fake_dir, FAKE)):
        folder = Path(folder)
        if not folder.is_dir():
            raise DatasetError(f"Folder not found: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if not files:
            raise DatasetError(f"No audio files in {folder}")
        for p in files:
            rel = p.relative_to(folder).with_suffix("")
            attack = rel.parts[0] if label == FAKE and len(rel.parts) > 1 else "-"
            utts.append(Utterance(f"{'real' if label == REAL else 'fake'}/{rel.as_posix()}", p, label,
                                  attack=attack, split=split))
    return utts


def subsample(utts: list[Utterance], max_per_class: int | None, seed: int = SEED) -> list[Utterance]:
    """Random per-class subset; the same seed always gives the same subset."""
    if not max_per_class:
        return list(utts)
    rng = np.random.default_rng(seed)
    out = []
    for label in (REAL, FAKE):
        idx = [i for i, u in enumerate(utts) if u.label == label]
        if len(idx) > max_per_class:
            idx = sorted(rng.choice(idx, size=max_per_class, replace=False).tolist())
        out.extend(utts[i] for i in idx)
    return out


def summarize(utts: list[Utterance]) -> dict:
    labels = Counter(u.label for u in utts)
    return {
        "recordings": len(utts),
        "real": labels.get(REAL, 0),
        "fake": labels.get(FAKE, 0),
        "speakers": len({u.speaker for u in utts}),
        "attacks": dict(sorted(Counter(u.attack for u in utts if u.label == FAKE).items())),
    }


def speaker_overlap(a: list[Utterance], b: list[Utterance]) -> set[str]:
    """Speakers present in both lists. Empty for the official ASVspoof splits."""
    return ({u.speaker for u in a} & {u.speaker for u in b}) - {"-"}


def class_weights(labels) -> dict[int, float]:
    """Inverse-frequency weights, n / (2 * n_class), so both classes contribute equally to the loss."""
    labels = np.asarray(labels)
    n = len(labels)
    return {c: float(n / (2 * max((labels == c).sum(), 1))) for c in (REAL, FAKE)}
