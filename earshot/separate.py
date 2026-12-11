"""Split a song into instrument stems with Demucs (htdemucs_6s).

Runs the neural network on the graphics card through DirectML (works with AMD,
NVIDIA and Intel cards on Windows). DirectML cannot do complex-number math, which
the model needs when converting audio to and from frequencies, so those two small
steps are routed through the processor while everything else stays on the card.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from demucs.apply import apply_model  # noqa: E402
from demucs.htdemucs import HTDemucs  # noqa: E402
from demucs.pretrained import get_model  # noqa: E402

MODEL_NAME = "htdemucs_6s"  # stems: drums, bass, other, vocals, guitar, piano


def _patch_for_directml() -> None:
    """Make HTDemucs do its complex-number steps on the processor."""
    if getattr(HTDemucs, "_earshot_patched", False):
        return
    orig_spec, orig_mask, orig_ispec = HTDemucs._spec, HTDemucs._mask, HTDemucs._ispec

    def _spec(self, x):
        self._earshot_device = x.device
        return orig_spec(self, x.cpu())

    def _mask(self, z, m):
        return orig_mask(self, z, m.cpu())

    def _ispec(self, z, length=None, scale=0):
        return orig_ispec(self, z, length, scale).to(self._earshot_device)

    HTDemucs._spec, HTDemucs._mask, HTDemucs._ispec = _spec, _mask, _ispec
    HTDemucs._earshot_patched = True


def pick_device():
    """Graphics card through DirectML if available, otherwise the processor."""
    try:
        import torch_directml

        if torch_directml.device_count() > 0:
            _patch_for_directml()
            return torch_directml.device()
    except ImportError:
        pass
    return torch.device("cpu")


def separate(wav_path: Path, out_dir: Path, device=None) -> dict[str, Path]:
    """Split `wav_path` into stems; returns {stem name: wav path}."""
    device = device if device is not None else pick_device()
    model = get_model(MODEL_NAME)
    model.eval()

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    mix = torch.from_numpy(audio.T.copy())
    if sr != model.samplerate:
        mix = torchaudio.functional.resample(mix, sr, model.samplerate)
        sr = model.samplerate
    # Normalise like the Demucs command line does.
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    mix = (mix - mean) / std

    start = time.time()
    with torch.no_grad():
        stems = apply_model(model, mix[None], device=device, split=True, shifts=0,
                            overlap=0.25, progress=False)[0]
    stems = stems * std + mean
    print(f"Separated in {time.time() - start:.1f} s on {device}")

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, stem in zip(model.sources, stems):
        p = out_dir / f"{name}.wav"
        sf.write(str(p), stem.cpu().numpy().T, sr)
        paths[name] = p
    return paths


if __name__ == "__main__":
    import sys

    wav = Path(sys.argv[1])
    print(separate(wav, Path("work") / wav.stem))
