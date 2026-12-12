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
VOCAL_MODEL_NAME = "htdemucs_ft"  # bag of 4 specialists; we use the vocal one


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


def _run(model, mix: torch.Tensor, device) -> torch.Tensor:
    """Apply a Demucs model to a (channels, samples) mix; returns (stems, ch, samples)."""
    ref = mix.mean(0)  # normalise like the Demucs command line does
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((mix - mean) / std)[None], device=device,
                          split=True, shifts=0, overlap=0.25, progress=False)[0]
    return (out * std + mean).cpu()


def separate(wav_path: Path, out_dir: Path, device=None) -> dict[str, Path]:
    """Split `wav_path` into stems; returns {stem name: wav path}.

    Two steps, because the 6-instrument model lets a lot of singing leak into
    the piano (and guitar) stems:
    1. Remove the vocals with the vocal specialist from the fine-tuned Demucs
       bag (htdemucs_ft), which is much cleaner (about 20 dB less leakage).
    2. Split the remaining instrumental into instruments with htdemucs_6s.
    """
    device = device if device is not None else pick_device()
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    mix = torch.from_numpy(audio.T.copy())
    if sr != 44100:
        mix = torchaudio.functional.resample(mix, sr, 44100)
        sr = 44100

    start = time.time()
    bag = get_model(VOCAL_MODEL_NAME)
    vocal_model = bag.models[bag.sources.index("vocals")].eval()
    vocals = _run(vocal_model, mix, device)[vocal_model.sources.index("vocals")]
    instrumental = mix - vocals

    model = get_model(MODEL_NAME).eval()
    stems = dict(zip(model.sources, _run(model, instrumental, device)))
    stems["vocals"] = vocals
    stems["instrumental"] = instrumental
    print(f"Separated in {time.time() - start:.1f} s on {device}")

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, stem in stems.items():
        p = out_dir / f"{name}.wav"
        sf.write(str(p), stem.numpy().T, sr)
        paths[name] = p
    return paths


if __name__ == "__main__":
    import sys

    wav = Path(sys.argv[1])
    print(separate(wav, Path("work") / wav.stem))
