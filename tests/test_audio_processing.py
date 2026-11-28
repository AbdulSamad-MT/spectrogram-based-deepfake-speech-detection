import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from config import AudioConfig
from src.audio_processing import (AudioError, normalize, preprocess_file, preprocess_signal, read_audio,
                                  read_audio_bytes, resample, segment, to_mono, trim_silence)

SR = 16000


def tone(seconds, sr=SR, freq=440.0, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_reads_stereo_int16_wav_and_converts_to_mono(tmp_path):
    left, right = tone(1.0, 44100), tone(1.0, 44100, freq=880)
    stereo = (np.stack([left, right], axis=1) * 32767).astype(np.int16)
    wavfile.write(tmp_path / "s.wav", 44100, stereo)
    y, sr = read_audio(tmp_path / "s.wav")
    assert sr == 44100 and y.shape == (44100, 2) and y.dtype == np.float32
    assert np.abs(y).max() <= 1.0
    mono = to_mono(y)
    assert mono.shape == (44100,)
    np.testing.assert_allclose(mono, y.mean(axis=1), atol=1e-6)


def test_resample_changes_length_and_keeps_frequency():
    y = tone(1.0, 44100, freq=1000)
    out = resample(y, 44100, SR)
    assert abs(out.size - SR) <= 1
    spectrum = np.abs(np.fft.rfft(out))
    assert abs(np.argmax(spectrum) * SR / out.size - 1000) < 2


def test_resample_rejects_invalid_rate():
    with pytest.raises(AudioError):
        resample(np.zeros(100, np.float32), 0, SR)
    with pytest.raises(AudioError):
        resample(np.zeros(100, np.float32), 2000, SR)


def test_normalize_peak_and_silence():
    out = normalize(tone(0.5, amp=0.1))
    assert np.isclose(np.abs(out).max(), 0.95, atol=1e-4)
    with pytest.raises(AudioError):
        normalize(np.zeros(1000, np.float32))


def test_trim_silence_removes_leading_and_trailing_silence():
    y = np.concatenate([np.zeros(SR), tone(1.0), np.zeros(SR // 2)]).astype(np.float32)
    trimmed = trim_silence(y, 40, 400, 160)
    assert abs(trimmed.size - SR) < 600
    assert np.abs(trimmed[:400]).max() > 0.1  # frame-level trimming keeps up to one frame of silence


def test_trim_silence_on_silence_returns_empty():
    assert trim_silence(np.zeros(SR, np.float32), 40, 400, 160).size == 0


def test_segmentation_lengths():
    cfg = AudioConfig()
    seg_len = cfg.segment_samples
    segs = segment(tone(10.5), cfg)  # 4 + 4 + 2.5 (kept, >= 1 s)
    assert segs.shape == (3, seg_len)
    segs = segment(tone(8.5), cfg)  # 4 + 4 + 0.5 (dropped)
    assert segs.shape == (2, seg_len)


def test_short_recording_is_repeat_padded():
    cfg = AudioConfig()
    y = tone(1.5, freq=300)
    segs = segment(y, cfg)
    assert segs.shape == (1, cfg.segment_samples)
    np.testing.assert_array_equal(segs[0, :y.size], y)
    np.testing.assert_array_equal(segs[0, y.size:2 * y.size], y)


def test_max_segments_cap():
    cfg = AudioConfig(max_segments=2)
    assert segment(tone(20), cfg).shape[0] == 2


def test_preprocess_signal_full_pipeline():
    y = np.concatenate([np.zeros(8000), tone(5.0, 22050)[: int(5 * 22050)], np.zeros(8000)])
    stereo = np.stack([y, y], axis=1).astype(np.float32)
    segs, info = preprocess_signal(stereo, 22050, AudioConfig())
    assert segs.shape == (2, 64000)
    assert info["channels"] == 2 and info["original_sample_rate"] == 22050
    assert 4.8 < info["trimmed_duration_s"] < 5.2
    assert np.isclose(np.abs(segs).max(), 0.95, atol=0.01)


@pytest.mark.parametrize("signal,message", [
    (np.zeros(0, np.float32), "no samples"),
    (np.zeros(SR, np.float32), "silent"),
    (np.full(SR, np.nan, np.float32), "invalid"),
])
def test_preprocess_rejects_unusable_signals(signal, message):
    with pytest.raises(AudioError, match=message):
        preprocess_signal(signal, SR, AudioConfig())


def test_preprocess_rejects_too_short_after_trimming():
    y = np.concatenate([np.zeros(SR), tone(0.1), np.zeros(SR)]).astype(np.float32)
    with pytest.raises(AudioError, match="non-silent"):
        preprocess_signal(y, SR, AudioConfig())


def test_unsupported_empty_and_corrupted_files(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    with pytest.raises(AudioError, match="Unsupported"):
        read_audio(tmp_path / "a.txt")
    (tmp_path / "empty.wav").write_bytes(b"")
    with pytest.raises(AudioError, match="empty"):
        read_audio(tmp_path / "empty.wav")
    (tmp_path / "bad.wav").write_bytes(b"RIFF" + np.random.default_rng(0).bytes(500))
    with pytest.raises(AudioError):
        read_audio(tmp_path / "bad.wav")
    with pytest.raises(AudioError, match="not found"):
        read_audio(tmp_path / "missing.wav")


def test_read_audio_bytes(speech_wav):
    y, sr = read_audio_bytes(speech_wav.read_bytes(), "upload.wav")
    assert sr == SR and y.ndim == 1
    with pytest.raises(AudioError):
        read_audio_bytes(b"", "x.wav")
    with pytest.raises(AudioError):
        read_audio_bytes(b"abc", "x.pdf")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_flac_and_mp3_decoding(speech_wav, tmp_path):
    for ext in ("flac", "mp3"):
        out = tmp_path / f"speech.{ext}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(speech_wav), str(out)], check=True)
        segs, info = preprocess_file(out, AudioConfig())
        assert segs.shape[1] == 64000
        assert info["original_sample_rate"] == SR
