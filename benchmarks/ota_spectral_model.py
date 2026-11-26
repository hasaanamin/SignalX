"""A short-observation network using conjugate and nonconjugate correlations."""

import torch
from torch import nn

from benchmarks.train_ota_short_neural import CLASSES, ResidualBlock


class CorrelationModulationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("taper", torch.hann_window(128, periodic=False))
        bins = torch.fft.fftfreq(128)
        self.register_buffer("frequency", bins)
        self.register_buffer("phasor_real", torch.cos(2 * torch.pi * bins))
        self.register_buffer("phasor_imag", torch.sin(2 * torch.pi * bins))
        self.temporal = nn.Sequential(
            nn.Conv1d(22, 56, 9, stride=2, padding=4, bias=False), nn.BatchNorm1d(56), nn.SiLU(),
            ResidualBlock(56), ResidualBlock(56, 2), nn.AvgPool1d(2), ResidualBlock(56, 4),
        )
        self.spectral = nn.Sequential(
            nn.Conv1d(26, 64, 9, stride=2, padding=4, bias=False), nn.BatchNorm1d(64), nn.SiLU(),
            ResidualBlock(64), ResidualBlock(64, 2), nn.AvgPool1d(2), ResidualBlock(64, 4),
        )
        self.head = nn.Sequential(nn.Linear(240 + 52, 192, bias=False), nn.BatchNorm1d(192), nn.SiLU(),
                                  nn.Dropout(.22), nn.Linear(192, len(CLASSES)))

    @staticmethod
    def measure(z):
        magnitude = z.abs()
        power = magnitude.square()
        phase = z / magnitude.clamp_min(.30)
        phase2 = phase.square()
        phase4 = phase2.square()
        gradient = (z - torch.roll(z, 1, 1)).abs().square()
        times = [magnitude, power, gradient]
        lines = [z, phase2, phase4, phase4.square(),
                 power - power.mean(1, keepdim=True), gradient - gradient.mean(1, keepdim=True)]
        for lag in (1, 2, 4, 8):
            delayed = torch.roll(phase, lag, 1)
            product = phase * delayed.conj()
            times.extend((product.real, product.imag))
            lines.append(product - product.mean(1, keepdim=True))
            if lag != 8:
                lines.append(phase * delayed)
        return torch.stack(times, 1), torch.stack(lines, 1)

    def forward(self, x):
        x = x.float() - x.float().mean(2, keepdim=True)
        x = x * torch.rsqrt(x.square().sum(1).mean(1)[:, None, None] + 1e-8)
        raw = torch.complex(x[:, 0], x[:, 1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.fft(raw)
            power = torch.fft.fft(raw * self.taper).abs().square()
            excess = (power - 1.25 * power.median(dim=1, keepdim=True).values).clamp_min(0)
            power_mass = excess.sum(1, keepdim=True).clamp_min(1e-8)
            phasor_cos = (excess * self.phasor_real).sum(1, keepdim=True) / power_mass
            phasor_sin = (excess * self.phasor_imag).sum(1, keepdim=True) / power_mass
            center = torch.atan2(phasor_sin, phasor_cos) / (2 * torch.pi)
            distance = torch.remainder(self.frequency - center + .5, 1) - .5
            spread = torch.sqrt((distance.square() * excess).sum(1, keepdim=True) / power_mass)
            width = (.042 + 1.7 * spread).clamp(.055, .4)
            response = torch.exp(-.5 * (distance / width).pow(6))
            filtered = torch.fft.ifft(spectrum * response)
            filtered = filtered / (filtered.abs().square().mean(1, keepdim=True) + 1e-8).sqrt()
            raw_time, raw_lines = self.measure(raw)
            band_time, band_lines = self.measure(filtered)
            lines = torch.cat((raw_lines, band_lines), 1)
            freq = torch.fft.fft(lines * self.taper).abs()
            freq = (freq / (freq.square().mean(2, keepdim=True).sqrt() + 1e-5)).log1p()
            peaks = freq.topk(2, dim=2).values.flatten(1)
        temporal = self.temporal(torch.cat((raw_time, band_time), 1))
        spectral = self.spectral(freq)
        return self.head(torch.cat((temporal.mean(2), temporal.amax(2), spectral.mean(2), spectral.amax(2), peaks), 1))
