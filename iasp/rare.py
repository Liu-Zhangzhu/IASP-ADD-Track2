import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34
import torchaudio

LENGTH = 64600

def window(x,offset=None):
    if len(x)<LENGTH:
        return np.tile(x,math.ceil(LENGTH/len(x)))[:LENGTH].copy()
    if offset is None:
        offset=(len(x)-LENGTH)//2
    return x[offset:offset+LENGTH].copy()

def split_halves(wave):
    assert len(wave) >= 2
    middle = len(wave)//2
    return wave[:middle], wave[middle:]

class HalfResNet34(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.mel=torchaudio.transforms.MelSpectrogram(sample_rate=16000,n_fft=512,
            win_length=400,hop_length=160,n_mels=80,power=2.)
        net=resnet34(weights=None)
        net.conv1=nn.Conv2d(2,64,7,stride=2,padding=3,bias=False)
        nn.init.kaiming_normal_(net.conv1.weight,mode='fan_out',nonlinearity='relu')
        self.encoder=nn.Sequential(*list(net.children())[:-2])
        self.classifier=nn.Linear(512,2)
    def forward(self,wave):
        with torch.autocast('cuda',enabled=False):
            features=self.features(wave)
        z=self.encoder(features).mean((2,3))
        return self.classifier(z),z

    def features(self, wave):
        assert wave.ndim == 2 and wave.shape[1] == 2*LENGTH
        batch = len(wave)
        # Each complete clip was split before cropping/padding. Never split a tiled clip.
        parts = wave.reshape(batch*2, LENGTH).float()
        parts = parts-parts.mean(1, keepdim=True)
        parts = (parts/parts.square().mean(1, keepdim=True).sqrt().clamp_min(1e-5)).clamp(-12, 12)
        mel = self.mel(parts).clamp_min(1e-6).log()
        envelope = F.avg_pool2d(F.pad(mel[:, None], (0, 0, 4, 4), mode='reflect'), (9, 1), stride=1)[:, 0]
        residual = mel-envelope
        residual = (residual-residual.mean((1, 2), keepdim=True))/residual.std((1, 2), keepdim=True).clamp_min(1e-4)
        return residual.reshape(batch, 2, *residual.shape[1:])


def flags(wave):
    """Unnormalized 16 kHz mono waveform. Return all matching heuristics."""
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 1 or len(x)<400 or not np.isfinite(x).all():
        raise ValueError("Expected at least 400 finite mono samples")
    trimmed = np.trim_zeros(x)
    frames = np.lib.stride_tricks.sliding_window_view
    internal = len(trimmed)>=400 and np.any((frames(trimmed,400)[::160]==0).all(1))
    level = 10*math.log10(max(1e-20, (frames(x,400)[::80]**2).mean(1).min()))
    duration = len(x)/16000
    return bool(internal), level<=-91 or duration>=14, level<=-76 and duration>=9


@torch.inference_mode()
def classify(model, wave):
    rules = flags(wave)
    halves = split_halves(np.asarray(wave, dtype=np.float32))
    views = [np.concatenate([window(x, int(max(0,len(x)-LENGTH)*p))
                             for x in halves]) for p in (0., .5, 1.)]
    logits, _ = model.eval()(torch.from_numpy(np.stack(views)))
    prob = logits.softmax(1)[:,1].mean().item()
    return {"p_real": prob, "rules": rules,
            "label": "real" if prob >= .5 and not any(rules) else "fake"}
