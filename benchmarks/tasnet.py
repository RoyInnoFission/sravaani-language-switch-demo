"""Inference-only Asteroid ConvTasNet Libri3Mix sepclean 16k checkpoint."""
from pathlib import Path
import hashlib
import numpy as np


class TasNet:
    def __init__(self):
        import torch
        torch.set_num_threads(2)
        path = Path(".local-demo/tas.bin")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != "d6d512bf70fde36d2bcce4fc9873d823f4db278b95fee7107862141d9eaf75a9":
                raise ValueError("Unexpected checkpoint")
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.args = data["model_args"]
        self.weights = data["state_dict"]

    def split(self, audio):
        import torch
        from torch.nn import functional as fn
        w = self.weights
        stride = self.args["stride"]

        def norm(x, key):
            var, mean = torch.var_mean(x, (1, 2), unbiased=False, keepdim=True)
            return ((x-mean)/torch.sqrt(var+1e-8)*w[key+".gamma"].view(1,-1,1)
                    + w[key+".beta"].view(1,-1,1))

        def conv(x, key, **kw):
            return fn.conv1d(x, w[key+".weight"], w[key+".bias"], **kw)

        from scipy.signal import resample_poly
        n = len(audio)
        if self.args["sample_rate"] == 8000:
            audio = resample_poly(audio.astype(np.float32), 1, 2)
        x = torch.from_numpy(audio.astype(np.float32)/32768).view(1,1,-1)
        enc = fn.conv1d(fn.pad(x, (0, (-len(audio)) % stride)), w["encoder.filterbank._filters"], stride=stride)
        x = conv(norm(enc, "masker.bottleneck.0"), "masker.bottleneck.1")
        skip = 0
        for i in range(24):
            root = f"masker.TCN.{i}."
            k = root+"shared_block."
            z = norm(fn.prelu(conv(x,k+"0"), w[k+"1.weight"]), k+"2")
            dilation = 2**(i%8)
            z = conv(z,k+"3", padding=dilation, dilation=dilation, groups=z.shape[1])
            z = norm(fn.prelu(z,w[k+"4.weight"]), k+"5")
            x = x + conv(z,root+"res_conv")
            skip = skip + conv(z,root+"skip_conv")
        mask = conv(fn.prelu(skip,w["masker.mask_net.0.weight"]), "masker.mask_net.1").relu()
        out = fn.conv_transpose1d(mask.view(3,*enc.shape[1:])*enc, w["decoder.filterbank._filters"], stride=stride)
        y = out[:,0,:len(audio)].numpy()
        if self.args["sample_rate"] == 8000:
            y = resample_poly(y, 2, 1, axis=1)[:, :n]
        return np.clip(y*32768,-32768,32767).astype("<i2")
