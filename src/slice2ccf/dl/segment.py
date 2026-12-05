"""The DAPI segmentation model: a 2D U-Net (dl/unet.py) trained only on synthetic sections generated from the
Allen CCFv3, applied to slice2ccf's registration channel (~10 um/px).

predict and normalize are the training code's, unchanged: real and synthetic images are scaled the same way.
"""
import numpy as np
import torch

from .unet import UNet


def normalize(img, q=0.995, eps=1e-6):
    """Real and synthetic images get the same scaling: divide by the q-quantile of all pixels, clip to [0, 2].
    img: (H, W) or (B, 1, H, W) tensor."""
    if img.dim() == 2:
        s = torch.quantile(img.flatten()[:: max(1, img.numel() // 2_000_000)], q)
        return (img / (s + eps)).clamp(0, 2)
    flat = img.flatten(1)
    step = max(1, flat.shape[1] // 1_000_000)
    s = torch.quantile(flat[:, ::step], q, dim=1).view(-1, 1, 1, 1)
    return (img / (s + eps)).clamp(0, 2)


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)      # tensors and plain types only
    m = UNet(1, len(ck['classes']), feats=ck['feats']).to(device)
    m.load_state_dict(ck['model'])
    m.eval()
    return m, ck


@torch.no_grad()
def predict(model, img, device, win=512, overlap=0.5, tta=True, batch=4):
    """img: (H, W) float array (raw intensities). Returns softmax probabilities (C, H, W) float32 numpy and
    the normalised input."""
    x = normalize(torch.from_numpy(np.ascontiguousarray(img)).float().to(device))
    H, W = x.shape
    Hp, Wp = max(H, win), max(W, win)
    xp = torch.zeros((Hp, Wp), device=device)
    xp[:H, :W] = x
    step = int(win * (1 - overlap))
    ys = list(range(0, Hp - win + 1, step))
    xs = list(range(0, Wp - win + 1, step))
    if ys[-1] != Hp - win:
        ys.append(Hp - win)
    if xs[-1] != Wp - win:
        xs.append(Wp - win)
    t = torch.arange(win, device=device, dtype=torch.float32) - (win - 1) / 2
    g1 = torch.exp(-0.5 * (t / (win / 8)) ** 2)
    wmap = (g1[:, None] * g1[None]).clamp(min=1e-3)
    nC = model.head.out_channels
    acc = torch.zeros((nC, Hp, Wp), device=device)
    wsum = torch.zeros((Hp, Wp), device=device)
    pos = [(y0, x0) for y0 in ys for x0 in xs]
    flips = [(), (2,), (3,), (2, 3)] if tta else [()]
    for i in range(0, len(pos), batch):
        chunk = pos[i:i + batch]
        tiles = torch.stack([xp[y0:y0 + win, x0:x0 + win] for y0, x0 in chunk])[:, None]
        prob = torch.zeros((len(chunk), nC, win, win), device=device)
        for fl in flips:
            inp = torch.flip(tiles, fl) if fl else tiles
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                out = model(inp).float()
            out = torch.softmax(out, 1)
            prob += torch.flip(out, fl) if fl else out
        prob /= len(flips)
        for (y0, x0), p in zip(chunk, prob):
            acc[:, y0:y0 + win, x0:x0 + win] += p * wmap
            wsum[y0:y0 + win, x0:x0 + win] += wmap
    probs = (acc / wsum)[:, :H, :W]
    return probs.cpu().numpy(), x.cpu().numpy()
