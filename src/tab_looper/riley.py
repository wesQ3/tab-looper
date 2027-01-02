"""Find notes with a neural network trained on real guitar recordings. Needs the optional `riley` extra.

The weights are by Xavier Riley and others: "High Resolution Guitar Transcription via Domain Adaptation" (2024,
arXiv:2402.15258) and "GAPS" (2024, arXiv:2408.08653), published as MIT at huggingface.co/xavriley. The network is the
one by Kong et al. (2020, arXiv:2010.01815). This is our own version of the half that finds where notes start.

The weights are published as a pickle, a format that can run code when it is opened. So the first run checks the
download against a known checksum, opens it with PyTorch's restricted loader, keeps the numbers as safetensors and
deletes the pickle. Later runs only read the safetensors file. Recordings never leave this computer.
"""
import hashlib
import os
import sys
import tempfile
import urllib.request
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from scipy.signal import resample_poly
from torch import nn

SR = 16000
FPS = 100
LOW = 21                                                      # MIDI number of the first of the network's 88 notes
FLOOR = .1                                                    # the faintest peak worth passing on, from 0 to 1
EPS = .01                                                     # unusually large, but what the weights were trained with
LOOK = 10 * SR                                                # the network hears ten seconds at a time
URL = "https://huggingface.co/xavriley/midi-transcription-models/resolve/b7bec65a2b860aca72856b0feef58b5df407b777/guitar-gaps.pth"
SHA256 = "65483e7c0e340a90415b15b520687587698c8c728f5fa470a205f13ee45c6513"
FILE = "riley-guitar-gaps-onsets.safetensors"


# ---------------------------------------------------------------- the network. Names match the published weights
class _Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b, EPS)
        self.conv2, self.bn2 = nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b, EPS)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        return nn.functional.avg_pool2d(torch.relu(self.bn2(self.conv2(x))), (1, 2))


class _Part(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1, self.conv_block2 = _Block(1, 48), _Block(48, 64)
        self.conv_block3, self.conv_block4 = _Block(64, 96), _Block(96, 128)
        self.fc5, self.bn5 = nn.Linear(1792, 768, bias=False), nn.BatchNorm1d(768)
        self.gru = nn.GRU(768, 256, 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, 88)

    def forward(self, x):
        x = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(x))))
        x = self.fc5(x.transpose(1, 2).flatten(2))
        x = torch.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))
        return torch.sigmoid(self.fc(self.gru(x)[0]))


class Net(nn.Module):
    """Sound at 16 kHz, as (pieces, samples), to how surely each note starts, as (pieces, frames, 88)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.zeros(1025, 229))
        self.register_buffer("window", torch.hann_window(2048), persistent=False)
        self.bn0 = nn.BatchNorm2d(229, EPS)
        self.reg_onset_model, self.velocity_model = _Part(), _Part()
        self.reg_onset_gru = nn.GRU(176, 256, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, 88)

    def forward(self, x):
        s = torch.stft(x, 2048, SR // FPS, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        x = 10 * torch.log10(torch.clamp(s.abs().square().transpose(1, 2) @ self.mel, min=1e-10))[:, None]
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        on, loud = self.reg_onset_model(x), self.velocity_model(x)
        return torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(torch.cat((on, on.sqrt() * loud), 2))[0]))


# ---------------------------------------------------------------- the weights
def folder():
    """Where the weights are kept. TAB_LOOPER_CACHE changes it."""
    if os.environ.get("TAB_LOOPER_CACHE"):
        return Path(os.environ["TAB_LOOPER_CACHE"])
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "tab-looper"


def convert(pickle, out):
    """Turn the published pickle into safetensors, without letting it run anything."""
    rebuild = np.empty(0).__reduce__()[0]                         # its home has moved between versions of NumPy
    # Everything the published file asks for beyond plain tensors. PyTorch refuses any other name, and so any other code.
    plain = [(rebuild, f"numpy.{c}.multiarray._reconstruct") for c in ("core", "_core")]
    plain += [np.ndarray, np.dtype] + [type(np.dtype(c)) for c in ("f4", "f8", "i4", "i8", "u4", "?")]
    with torch.serialization.safe_globals(plain):
        d = torch.load(pickle, map_location="cpu", weights_only=True)["model"]
    d["mel"] = d["logmel_extractor.melW"]
    net = Net()
    net.load_state_dict({k: d[k] for k in net.state_dict()})      # strict, so a wrong shape or a missing part is an error
    tmp = Path(f"{out}.{os.getpid()}.part")
    try:
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, tmp, dict(source=URL, sha256=SHA256, license="MIT"))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def _fetch(path):
    """Download the published weights to `path`, and make sure they are the ones this was written for."""
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(URL, timeout=60) as r, open(path, "wb") as f:
            while b := r.read(1 << 20):
                h.update(b)
                f.write(b)
    except OSError as e:
        raise RuntimeError(f"Could not download the Riley weights: {e}. Try again, or use --method built-in.") from e
    if h.hexdigest() != SHA256:
        raise RuntimeError("The downloaded Riley weights are not the expected file, so they were deleted unopened.")


def weights():
    """The safetensors file, downloaded and converted the first time."""
    out = folder() / FILE
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading the Riley guitar weights, 99 MB, this once...", file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=out.parent) as d:    # the pickle goes when this ends, whatever happens
            _fetch(Path(d) / "guitar-gaps.pth")
            convert(Path(d) / "guitar-gaps.pth", out)
        print("Kept as", out, file=sys.stderr)
    return out


def load(path=None):
    path = path or weights()
    net = Net()
    try:
        net.load_state_dict(load_file(path))
    except (SafetensorError, RuntimeError) as e:
        raise RuntimeError(f"{path} is damaged. Delete it and run this again to download it afresh.") from e
    return net.eval()


# ---------------------------------------------------------------- listening
def starts(x, net):
    """How surely each of 88 notes starts, for every hundredth of a second of `x`."""
    hop, n = LOOK // 2, -(-len(x) // LOOK) * LOOK
    x = torch.from_numpy(np.pad(x, (0, n - len(x))).astype("f4"))
    at, q, out = range(0, n - LOOK + 1, hop), LOOK * FPS // SR // 4, []
    with torch.inference_mode():
        for i in range(0, len(at), 2):
            out += list(net(torch.stack([x[a:a + LOOK] for a in at[i:i + 2]]))[:, :-1].numpy())
    return np.concatenate([p[0 if i == 0 else q:4 * q if i == len(out) - 1 else 3 * q] for i, p in enumerate(out)])


def peaks(P, floor=FLOOR):
    """[(seconds, midi, sureness)] for every peak, placed between frames by the slopes beside it."""
    a, b, c, d, e = P[:-4], P[1:-3], P[2:-2], P[3:-1], P[4:]
    t, k = np.nonzero((c > floor) & (c >= b) & (b >= a) & (c >= d) & (d >= e))
    l, m, r = b[t, k], c[t, k], d[t, k]
    shift = (r - l) / (2 * np.maximum(m - np.minimum(l, r), 1e-9))
    return [(float(i + 2 + s) / FPS, int(j) + LOW, float(v)) for i, s, j, v in zip(t, shift, k, m)]


def listen(x, cents=0., net=None):
    """Every note that starts in `x`, which is mono sound at 16 kHz, as [(seconds, midi, sureness)].

    `cents` is how sharp the recording is. The network only knows concert pitch, so a sharp one is slowed to match.
    """
    if not len(x):
        return []
    k = Fraction(2 ** (cents / 1200)).limit_denominator(400) if abs(cents) > 5 else Fraction(1)
    if k != 1:
        x = resample_poly(x, k.numerator, k.denominator)
    return [(t / float(k), m, v) for t, m, v in peaks(starts(x, net or load()))]
