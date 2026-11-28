import pytest

from src.dataset import (DatasetError, class_weights, find_la_root, load_folder_pair, load_protocol,
                         speaker_overlap, subsample, summarize)


def test_protocol_loading(synthetic_root):
    train = load_protocol(synthetic_root, "train")
    s = summarize(train)
    assert s["real"] == 16 and s["fake"] == 32
    assert all(u.path.exists() for u in train)
    assert {u.attack for u in train if u.label == 0} == {"-"}
    assert load_protocol(synthetic_root / "LA", "dev")[0].split == "dev"
    assert {u.attack for u in load_protocol(synthetic_root, "eval") if u.label == 1} <= {f"A{i:02d}" for i in range(7, 20)}


def test_splits_are_speaker_disjoint(synthetic_root):
    train, dev, ev = (load_protocol(synthetic_root, s) for s in ("train", "dev", "eval"))
    assert not speaker_overlap(train, dev) and not speaker_overlap(train, ev)


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(DatasetError, match="datashare"):
        find_la_root(tmp_path)


def test_malformed_protocol(synthetic_root, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(synthetic_root, copy)
    proto = copy / "LA" / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"
    proto.write_text("LA_0001 LA_D_1 - - unknown\n")
    with pytest.raises(DatasetError, match="unexpected line"):
        load_protocol(copy, "dev")


def test_subsample_is_deterministic(synthetic_root):
    train = load_protocol(synthetic_root, "train")
    a, b = subsample(train, 5, seed=3), subsample(train, 5, seed=3)
    assert [u.utt_id for u in a] == [u.utt_id for u in b]
    assert summarize(a)["real"] == 5 and summarize(a)["fake"] == 5
    assert len(subsample(train, None)) == len(train)


def test_class_weights_balance_classes():
    w = class_weights([0] * 10 + [1] * 90)
    assert w[0] * 10 == pytest.approx(w[1] * 90)


def test_folder_pair(synthetic_root, tmp_path):
    import shutil
    real, fake = tmp_path / "real", tmp_path / "fake" / "melgan"
    real.mkdir()
    fake.mkdir(parents=True)
    files = sorted((synthetic_root / "LA" / "ASVspoof2019_LA_eval" / "flac").iterdir())
    shutil.copy(files[0], real)
    shutil.copy(files[-1], fake)
    utts = load_folder_pair(real, tmp_path / "fake")
    assert [u.label for u in utts] == [0, 1]
    assert utts[1].attack == "melgan"
