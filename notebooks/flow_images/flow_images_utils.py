"""Helpers for the lab "Flow matching on images" (MNIST, Fashion-MNIST).
Data as a distribution you can sample from, a small U-Net (the one of the slides "Inside the U-Net" and "One U-Net
Level", scaled down), image grids, a digit classifier to measure the samples, and checkpoint downloads."""
import contextlib, inspect, io, math, os, sys, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

PUBLIC = "https://raw.githubusercontent.com/imatge-upc/arap/main/notebooks/flow_images/"
DATA_ROOT = os.environ.get("FLOW_DATA", "./data")
CLASSES = {"mnist": [str(k) for k in range(10)],
           "fashion": ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---- data -----------------------------------------------------------------------------------------------------------
class Images:
    """The data distribution: all training images in memory, 32 × 32 (28 × 28 padded with background), pixels in
    [-1, 1]. sample(n) draws n random images and their labels. Not a PyTorch Dataset: we sample, we don't iterate."""

    def __init__(self, name, device, train=True):
        import torchvision
        cls = {"mnist": torchvision.datasets.MNIST, "fashion": torchvision.datasets.FashionMNIST}[name]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):   # no download log
            ds = cls(DATA_ROOT, train=train, download=True)
        x = ds.data.float().div(255).mul(2).sub(1)                    # [N, 28, 28] in [-1, 1]
        self.x = F.pad(x, (2, 2, 2, 2), value=-1.0).unsqueeze(1).to(device)   # [N, 1, 32, 32]
        self.y = ds.targets.to(device)
        self.name, self.classes, self.device = name, CLASSES[name], device
        self.shape = tuple(self.x.shape[1:])

    def __len__(self):
        return len(self.x)

    def sample(self, n):
        i = torch.randint(len(self.x), (n,), device=self.device)
        return self.x[i], self.y[i]


def make_distribution(name="mnist", device=None, train=True):
    return Images(name, device or get_device(), train)


# ---- network ----------------------------------------------------------------------------------------------------------
def time_embedding(t, dim):
    "Sinusoids of t at geometric frequencies (as for positions in a Transformer). t: [B] in [0, 1] → [B, dim]."
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = 1000.0 * t[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    "GroupNorm, SiLU, conv 3×3; + Linear(emb → c); GroupNorm, SiLU, conv 3×3; + input. (Slide 'One U-Net Level'.)"

    def __init__(self, c_in, c_out, emb_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]                        # the same numbers for every pixel
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """A small U-Net for 1 × 32 × 32 images: 32 → 16 → 8 pixels with 32, 64, 128 channels, and back up with skip
    connections. Inputs: the image x_t, the time t and a class label y (0–9, or 10 = "no label").
    Output: a tensor of the same shape as x_t (here: the velocity)."""

    def __init__(self, n_classes=10, ch=(32, 64, 128), emb_dim=128):
        super().__init__()
        self.n_classes = n_classes
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.y_emb = nn.Embedding(n_classes + 1, emb_dim)             # last row: the "no label" token
        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock(c, co, emb_dim), ResBlock(co, co, emb_dim)]))
            self.pool.append(nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
            c = co
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim), ResBlock(c, c, emb_dim)])
        self.up = nn.ModuleList()
        self.unpool = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            self.up.append(nn.ModuleList([ResBlock(c + co, co, emb_dim), ResBlock(co, co, emb_dim)]))
            self.unpool.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        self.emb_dim = emb_dim

    def forward(self, x, t, y):
        t = t.reshape(-1).expand(x.shape[0])                          # t: a number, [B] or [B, 1, 1, 1]
        emb = self.t_mlp(time_embedding(t, self.emb_dim)) + self.y_emb(y)
        h = self.inp(x)
        skips = []
        for (r1, r2), pool in zip(self.down, self.pool):
            h = r2(r1(h, emb), emb)
            skips.append(h)
            h = pool(h)
        for r in self.mid:
            h = r(h, emb)
        for (r1, r2), unpool, s in zip(self.up, self.unpool, reversed(skips)):
            h = r2(r1(torch.cat([h, s], dim=1), emb), emb)
            h = unpool(h)
        return self.out(h)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


# ---- plots --------------------------------------------------------------------------------------------------------------
def to_img(x):
    "[-1, 1] → [0, 1], clipped, on the CPU."
    return x.detach().float().cpu().add(1).div(2).clamp(0, 1)


def show_grid(x, nrow=10, title=None, ax=None, size=0.9, labels=None):
    """Images [B, 1, H, W] in [-1, 1] as a grid with nrow images per row; size = inches per image (10 images of 0.9 in
    at 100 dpi = 900 pixels, the width Colab shows without shrinking). labels: one name per column, shown on top."""
    x = to_img(x)[:, 0]
    B, H, W = x.shape
    rows = math.ceil(B / nrow)
    grid = torch.ones(rows * (H + 2), nrow * (W + 2))
    for k in range(B):
        r, c = divmod(k, nrow)
        grid[r * (H + 2) + 1:r * (H + 2) + 1 + H, c * (W + 2) + 1:c * (W + 2) + 1 + W] = x[k]
    if ax is None:                                   # the grid fills the whole width; title and labels go above it
        top = (0.4 if title else 0) + (0.3 if labels else 0)
        fig = plt.figure(figsize=(size * nrow, size * rows + top))
        ax = fig.add_axes((0, 0, 1, size * rows / (size * rows + top)))
    ax.imshow(grid.numpy(), cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    if labels:
        for c, name in enumerate(labels):
            ax.text(c * (W + 2) + 1 + W / 2, -2, name, ha="center", va="bottom", fontsize=10)
    if title:
        ax.set_title(title, pad=18 if labels else 6)
    return ax


# ---- measuring samples -------------------------------------------------------------------------------------------------
class Classifier(nn.Module):
    "A small CNN that recognises the class of a 32 × 32 image (about 99 % on MNIST test). Used only to measure samples."

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(128 * 16, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)


def download(fname):
    "A file of the course repository (checkpoints), downloaded once."
    if not os.path.exists(fname):
        print("downloading", fname)
        urllib.request.urlretrieve(PUBLIC + fname, fname)
    return fname


def load_classifier(data, device):
    "The classifier for `data` ('mnist' or 'fashion'), with the spread of real test images (to normalise diversity)."
    ck = torch.load(download(f"classifier_{data}.pt"), map_location=device)
    clf = Classifier().to(device)
    clf.load_state_dict(ck["state"])
    clf.real_spread, clf.real_ink = ck["real_spread"], ck["real_ink"]
    return clf.eval()


def spread(x, y):
    "Mean distance between two images of the same class (pixels in [-1, 1]), averaged over the classes."
    d = []
    for c in y.unique():
        xc = x[y == c].flatten(1).float()
        if len(xc) > 1:
            d.append(torch.cdist(xc, xc).sum().item() / (len(xc) * (len(xc) - 1)))
    return float(np.mean(d))


@torch.no_grad()
def report(clf, x, y):
    """Measures generated images x that were asked to be of class y:
    accuracy  = fraction the classifier recognises as the requested class (does the label work?)
    diversity = mean distance between two images of the same class, relative to real test images
                (1 = as varied as the data; 0 = all copies of one image)
    ink       = fraction of bright pixels (> 0), relative to real test images (1 = as much ink as the data)."""
    acc = (clf(x).argmax(1) == y).float().mean().item()
    return {"accuracy": round(acc, 3), "diversity": round(spread(x, y) / clf.real_spread, 2),
            "ink": round(ink(x) / clf.real_ink, 2)}


def ink(x):
    return (x > 0).float().mean().item()


# ---- Part 4: a real text-to-image model ------------------------------------------------------------------------------
# A flow-matching text-to-image model seen in the lecture's notation: t = 0 noise, t = 1 data, velocity v = x1 - x0.
# It wraps a diffusers pipeline so that our own Euler loop can drive it. diffusers counts time the other way
# (sigma = 1 - t) and its networks predict eps - x1 = -v. Needs a CUDA GPU (Colab T4) and: pip install diffusers.
MODELS = {"sana": "Efficient-Large-Model/Sana_600M_512px_diffusers",       # open (Apache 2.0), 512 px
          "sd35": "stabilityai/stable-diffusion-3.5-medium"}               # gated: needs a Hugging Face token, 1024 px


class TextToImage:
    def __init__(self, name, device="cuda", dtype=torch.float16):
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message="IProgress not found")
        import diffusers, transformers
        for lib in (diffusers, transformers):                             # no progress bars, no info messages
            lib.utils.logging.disable_progress_bar()
            lib.utils.logging.set_verbosity_error()
        kw = dict(text_encoder_3=None, tokenizer_3=None) if name == "sd35" else {}    # SD3.5 without T5-XXL (9 GB)
        if name == "sd35" and "google.colab" in sys.modules:              # read the Colab secret HF_TOKEN explicitly:
            from google.colab import userdata                             # huggingface_hub checks it only once per
            from huggingface_hub import login                             # session (missed if SANA was loaded first)
            login(token=userdata.get("HF_TOKEN"))
        self.pipe = diffusers.DiffusionPipeline.from_pretrained(MODELS[name], torch_dtype=dtype, **kw).to(device)
        cfg = self.pipe.scheduler.config                                  # plain Euler, with the authors' time shift
        shift = cfg.get("shift") if "shift" in cfg else cfg.get("flow_shift", 1.0)   # SANA calls it flow_shift
        self.pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(cfg, shift=shift)
        self.shift = float(shift)
        self.pipe.set_progress_bar_config(disable=True)
        self.name, self.device, self.dtype = name, device, dtype
        self.size = 512 if name == "sana" else 1024
        f = 32 if name == "sana" else 8                                  # autoencoder: pixels per latent cell
        self.shape = (self.pipe.transformer.config.in_channels, self.size // f, self.size // f)

    @torch.no_grad()
    def embed(self, prompt):
        "The prompt (and the empty prompt, for guidance) as the network's conditioning."
        p = self.pipe
        if self.name == "sana":
            d = inspect.signature(p.__call__).parameters                 # same text processing as the pipeline
            pe, pm, ne, nm = p.encode_prompt(prompt, do_classifier_free_guidance=True, device=self.device,
                                             clean_caption=d["clean_caption"].default,
                                             complex_human_instruction=d["complex_human_instruction"].default)
            return {"encoder_hidden_states": torch.cat([ne, pe]), "encoder_attention_mask": torch.cat([nm, pm])}
        pe, ne, pp, npp = p.encode_prompt(prompt, prompt_2=None, prompt_3=None, do_classifier_free_guidance=True,
                                          device=self.device)
        return {"encoder_hidden_states": torch.cat([ne, pe]), "pooled_projections": torch.cat([npp, pp])}

    @torch.no_grad()
    def velocity(self, x, t, cond, s=4.5):
        "v = x1 - x0 at time t, guided with scale s: v_uncond + s (v_cond - v_uncond)."
        sigma = torch.full((2 * len(x),), 1000.0 * (1 - float(t)), device=self.device)
        out = self.pipe.transformer(torch.cat([x, x]).to(self.dtype), timestep=sigma, return_dict=False, **cond)[0]
        v_uncond, v_cond = (-out.float()).chunk(2)
        return v_uncond + s * (v_cond - v_uncond)

    def times(self, steps, t0=0.0):
        """The sampling times, from t0 to 1, with `steps` steps. Not equally spaced: the authors of both models 'shift'
        an equally spaced grid towards the noise (SD3 paper, section 5.3.2): with sigma = 1 - t equally spaced,
        sigma' = k sigma / (1 + (k - 1) sigma), k = 3. t0 > 0 starts later on the path (image-to-image)."""
        k = self.shift
        sig = torch.linspace(1 - t0, 0, steps + 1, dtype=torch.float64)
        if t0 > 0:                                     # equally spaced in the shifted time, starting at t0
            s0 = (1 - t0) / (k - (k - 1) * (1 - t0))   # unshifted sigma whose shifted value is 1 - t0
            sig = torch.linspace(s0, 0, steps + 1, dtype=torch.float64)
        sig = k * sig / (1 + (k - 1) * sig)
        return (1 - sig).tolist()

    def noise(self, seed=0, n=1):
        g = torch.Generator(self.device).manual_seed(seed)
        return torch.randn((n, *self.shape), generator=g, device=self.device, dtype=self.dtype).float()

    @torch.no_grad()
    def decode(self, lat):
        vae = self.pipe.vae
        lat = lat / vae.config.scaling_factor + (getattr(vae.config, "shift_factor", None) or 0.0)
        img = vae.decode(lat.to(self.dtype)).sample[0].float().clamp(-1, 1)
        return Image.fromarray(((img + 1) * 127.5).permute(1, 2, 0).round().byte().cpu().numpy())

    @torch.no_grad()
    def encode(self, im):
        vae = self.pipe.vae
        a = torch.tensor(np.asarray(im.convert("RGB").resize((self.size, self.size))), dtype=torch.float32)
        a = (a.permute(2, 0, 1)[None] / 127.5 - 1).to(self.device, self.dtype)
        enc = vae.encode(a)
        lat = enc.latent if hasattr(enc, "latent") else enc.latent_dist.mean
        return (lat.float() - (getattr(vae.config, "shift_factor", None) or 0.0)) * vae.config.scaling_factor


def show_images(images, titles=None, ncol=3, width=9.5):
    "PIL images in a grid, ncol per row, about 300 pixels each at ncol = 3."
    nrow = math.ceil(len(images) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, width / ncol * nrow * 1.1), squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k])
            if titles:
                ax.set_title(titles[k], fontsize=10)
    plt.tight_layout()
    plt.show()
