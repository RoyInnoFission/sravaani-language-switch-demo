"""CPU streaming adapter for pinned NVIDIA Real-time RE-USE, exit 3, ahead 0."""

import os, sys, json, types
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
rt = here.parent / "models/realtime"
import math
from prepare_tdt15 import ensure

ensure("realtime")
sys.path.insert(0, str(rt))
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
import numba as nb

torch.set_num_threads(int(os.getenv("RT_THREADS", "2")))
torch.set_flush_denormal(True)


@nb.njit(cache=True, fastmath=True, nogil=True)
def recur(x, dt, decay, B, C, state):
    n, l, d = x.shape
    out = np.empty_like(x)
    for b in range(n):
        for j in range(l):
            for k in range(d):
                v = x[b, j, k] * dt[b, j, k]
                y = np.float32(0)
                for a in range(16):
                    s = state[b, k, a] * decay[b, j, k, a] + v * B[b, j, a]
                    state[b, k, a] = s
                    y += s * C[b, j, a]
                out[b, j, k] = y
    return out


class Mamba(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        d = d_model * expand
        self.r = math.ceil(d_model / 16)
        self.n = d_state
        self.in_proj = nn.Linear(d_model, d * 2, bias=False)
        self.conv1d = nn.Conv1d(d, d, d_conv, padding=d_conv - 1, groups=d, bias=True)
        self.x_proj = nn.Linear(d, self.r + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.r, d)
        self.A_log = nn.Parameter(torch.empty(d, d_state))
        self.D = nn.Parameter(torch.empty(d))
        self.out_proj = nn.Linear(d, d_model, bias=False)

    temporal = False
    hist = None
    state = None
    A = None

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, -1)
        x = x.transpose(1, 2)
        if self.temporal:
            if self.hist is None:
                self.hist = x.new_zeros(x.shape[0], x.shape[1], 3)
            x = torch.cat((self.hist, x), 2)
            self.hist = x[:, :, -3:].contiguous()
            x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, groups=x.size(1))
        else:
            x = self.conv1d(x)[:, :, : u.size(1)]
        x = F.silu(x.transpose(1, 2).contiguous())
        dt, B, C = self.x_proj(x).split([self.r, self.n, self.n], -1)
        dt = F.softplus(self.dt_proj(dt))
        if self.A is None:
            self.A = -self.A_log.exp()
        state = self.state
        if state is None:
            state = np.zeros((x.shape[0], x.shape[2], 16), np.float32)
        decay = (dt.unsqueeze(-1) * self.A).exp_()
        y = torch.from_numpy(
            recur(x.numpy(), dt.numpy(), decay.numpy(), B.numpy(), C.numpy(), state)
        )
        if self.temporal:
            self.state = state
        return self.out_proj((y + self.D * x) * F.silu(z))


shim = types.ModuleType("mamba_ssm")
shim.Mamba = Mamba
prior = sys.modules.get("mamba_ssm")
sys.modules["mamba_ssm"] = shim
from models.streaming_generator_SEMamba_time_d1_random_layer_ahead_sep_conv import (
    SEMamba_decoder_list,
)

# Only the streaming convolution wrappers are needed from NVIDIA's pinned script.
# Keep its CUDA CLI, remote downloads and file I/O out of the microphone process.
import ast

source = ast.parse((rt / "online_inference.py").read_text("utf8"))
names = {
    "get_causal_padding_2d",
    "StreamingCausalConv2d",
    "StreamingCausalConv2d_FT",
    "StreamingDenseBlock",
    "StreamingDenseEncoder",
    "StreamingMagDecoder",
    "StreamingPhaseDecoder",
}
source.body = [
    node
    for node in source.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
]
layers = dict(torch=torch, nn=nn, F=F)
exec(compile(source, "NVIDIA/online_inference.py", "exec"), layers)
StreamingDenseEncoder = layers["StreamingDenseEncoder"]
StreamingMagDecoder = layers["StreamingMagDecoder"]
StreamingPhaseDecoder = layers["StreamingPhaseDecoder"]
if prior is None:
    del sys.modules["mamba_ssm"]
else:
    sys.modules["mamba_ssm"] = prior
sys.path.remove(str(rt))


class Online:
    def __init__(self):
        net = SEMamba_decoder_list(json.loads((rt / "config.json").read_text()))
        net.load_state_dict(load_file(str(rt / "model.safetensors")), strict=True)
        net.eval().to(memory_format=torch.channels_last)
        self.enc = StreamingDenseEncoder(net.dense_encoder)
        self.blocks = net.TSMamba[:3]
        for b in self.blocks:
            b.time_mamba.forward_blocks.temporal = True
        self.mag = StreamingMagDecoder(net.mask_decoder_list[2])
        self.pha = StreamingPhaseDecoder(net.phase_decoder_list[2])
        self.reset()

    def reset(self):
        for m in [self.enc, self.mag, self.pha]:
            m.reset()
        for b in self.blocks:
            f = b.time_mamba.forward_blocks
            f.hist = f.state = None

    @torch.inference_mode()
    def frames(self, mag, pha):
        x = self.enc(F.pad(torch.stack([mag, pha], 0)[None], (0, 2)), 0)
        for b in self.blocks:
            x = b(x)
        m = self.mag(x)[0, 0, :, : mag.size(1)]
        p = self.pha(x)[0, 0, :, : mag.size(1)]
        return m, p


from scipy.signal import firwin, lfilter


class Audio:
    def __init__(self, model):
        self.model = model
        self.model.reset()
        self.fir = firwin(49, 0.475, window=("kaiser", 7)).astype("float32")
        self.down = np.zeros(48, np.float32)
        self.up = self.down.copy()
        self.win = torch.hann_window(320)
        self.norm = self.win[:160] ** 2 + self.win[160:] ** 2
        self.tail = None
        self.prev = None
        self.skip = 48
        self.count = self.sent = 0
        self.carry = b""

    @torch.inference_mode()
    def push(self, data, end=False):
        self.count += len(data) // 2
        data = self.carry + data
        if end:
            data += bytes((-len(data)) % 640 + 1280)
        k = len(data) // 640 * 640
        self.carry = data[k:]
        if not k:
            return b""
        x = np.frombuffer(data[:k], "<i2").astype("float32") / 32768
        x, self.down = lfilter(self.fir, [np.float32(1)], x, zi=self.down)
        x = torch.from_numpy(x[::2].copy())
        if self.prev is None:
            self.prev = x[:160].flip(0)
        frames = torch.cat((self.prev, x)).unfold(0, 320, 160)
        self.prev = x[-160:].clone()
        z = torch.fft.rfft(frames * self.win)
        m, p = self.model.frames(torch.log1p(z.abs()), z.angle())
        m[(m <= 0).float().mean(1) > 0.5] = 0
        y = torch.fft.irfft(torch.polar(m.relu().expm1(), p)) * self.win
        left = y[:, :160]
        right = y[:, 160:]
        if self.tail is None:
            left = left[1:]
        else:
            right = torch.cat((self.tail, right))
        self.tail = right[-1:].clone()
        y = ((left + right[:-1]) / self.norm).reshape(-1).numpy()
        if not y.size:
            return b""
        high = np.zeros(len(y) * 2, np.float32)
        high[::2] = 2 * y
        out, self.up = lfilter(self.fir, [np.float32(1)], high, zi=self.up)
        out = out[self.skip : self.skip + self.count - self.sent]
        self.skip = 0
        if not np.isfinite(out).all():
            raise ArithmeticError("Invalid RE-USE output")
        self.sent += len(out)
        if end and self.sent != self.count:
            raise ArithmeticError("Enhancement sample mismatch")
        return np.clip(np.rint(out * 32768), -32768, 32767).astype("<i2").tobytes()
