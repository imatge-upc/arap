"""Helpers for the lab "Flow matching and diffusion on 2-D toy data".
Based on Toni's toy.py (arap/toy-generative). Additions: two moons without scikit-learn; for the ring, the exact
marginal velocity and score of the straight path (only to CHECK what the network learns); a sample-quality report;
a trajectory plot. Time convention of the lecture: t = 0 noise, t = 1 data; x_t = t x1 + (1 - t) x0."""
import matplotlib.pyplot as plt
import numpy as np

# Optional dep: the density plot of the moons prefers a KDE (scipy) and degrades to a 2D histogram.
try:
    from scipy.stats import gaussian_kde
except ImportError:                       # pragma: no cover
    gaussian_kde = None

rng = np.random.default_rng(0)

# ---- Toy target p_data: equal-weight Gaussian mixture on a ring ----
def ring_means(k=8, radius=4.0):
    ang = np.linspace(0, 2*np.pi, k, endpoint=False)
    return np.stack([radius*np.cos(ang), radius*np.sin(ang)], axis=1)  # (k,2)

MEANS, STD = ring_means(8), 0.35

def sample_data(n, means=MEANS, std=STD, rng=rng):
    """Draw n samples from p_data: pick a mode, then add isotropic noise."""
    comp = rng.integers(0, len(means), size=n)          # which Gaussian
    return means[comp] + std * rng.standard_normal((n, 2))

def data_logpdf(x, means=MEANS, std=STD):
    """log p_data(x). A real model never has this — we keep it ONLY to score ourselves."""
    d = x[:, None, :] - means[None, :, :]               # (n,k,2)
    log_comp = -0.5*np.sum(d**2, -1)/std**2 - np.log(2*np.pi*std**2)
    return np.log(np.mean(np.exp(log_comp), axis=1) + 1e-12)

# ---- The prior we will learn to transport FROM ----
def sample_prior(n, rng=rng):
    return rng.standard_normal((n, 2))

# ---- Second p_data: two moons (samples only, NO closed-form density) ----
# Same recipe as sklearn.datasets.make_moons, written out so the lab needs no scikit-learn.
# Standardized once from a large reference draw so every batch shares a scale.
def _moons_raw(n, noise, rng):
    n_out = n // 2
    a_out = np.pi * rng.random(n_out)
    a_in = np.pi * rng.random(n - n_out)
    out = np.stack([np.cos(a_out), np.sin(a_out)], 1)
    inn = np.stack([1 - np.cos(a_in), 1 - np.sin(a_in) - 0.5], 1)
    x = np.concatenate([out, inn])[rng.permutation(n)]
    return x + noise * rng.standard_normal(x.shape)

_ref = _moons_raw(20000, 0.1, np.random.default_rng(1))
_MOONS_MEAN, _MOONS_STD = _ref.mean(0), _ref.std(0)

def sample_moons(n, rng=rng, noise=0.1):
    """Draw n samples from standardized two-moons. Has no closed-form density."""
    return (_moons_raw(n, noise, rng) - _MOONS_MEAN) / _MOONS_STD

# ---- Swappable data distribution (not a PyTorch Dataset: no fixed set of points, sample(n) draws new ones) ----
# Bundles (sample fn, logpdf-or-None, plot limit) so a notebook switches p_data
# in one line and the training loop never changes.
class Distribution:
    def __init__(self, name, sample_fn, logpdf_fn=None, lim=6.0):
        self.name = name
        self._sample = sample_fn
        self._logpdf = logpdf_fn
        self.lim = lim
        self.has_density = logpdf_fn is not None

    def sample(self, n):
        return self._sample(n)

    def logpdf(self, x):
        return None if self._logpdf is None else self._logpdf(x)


def make_distribution(name):
    """make_distribution('ring') or make_distribution('moons')."""
    name = name.lower()
    if name == "ring":
        return Distribution("ring", sample_data, data_logpdf, lim=6.0)
    if name == "moons":
        return Distribution("moons", sample_moons, None, lim=3.0)
    raise ValueError(f"unknown distribution {name!r} (use 'ring' or 'moons')")

# ---- Exact marginal fields of the ring, straight path x_t = t x1 + (1 - t) x0, x0 ~ N(0, I) ----
# Given component k, x_t ~ N(t mu_k, s_t^2 I) with s_t^2 = t^2 std^2 + (1 - t)^2, so p_t is again a mixture.
# Only used to CHECK the networks: a real model never has these.
def _ring_posterior(x, t, means=MEANS, std=STD):
    """Weights w_k(x) = P(component k | x_t = x), and s_t^2. x: (n,2), t: scalar or (n,) or (n,1)."""
    t = np.broadcast_to(np.asarray(t, dtype=float).reshape(-1, 1), (len(x), 1))
    s2 = t**2 * std**2 + (1 - t)**2                              # (n,1)
    d = x[:, None, :] - t[:, :, None] * means[None]              # (n,k,2): x - t mu_k
    logw = -0.5 * np.sum(d**2, -1) / s2                          # (n,k), same variance for every k
    w = np.exp(logw - logw.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True), d, s2, t

def exact_score(x, t):
    """grad log p_t(x) for the ring."""
    w, d, s2, _ = _ring_posterior(x, t)
    return -np.einsum("nk,nkd->nd", w, d) / s2

def exact_velocity(x, t):
    """Marginal velocity v_t(x) = E[x1 - x0 | x_t = x] for the ring (no division by t: fine at t = 0)."""
    w, d, s2, t = _ring_posterior(x, t)
    # per component: E[x1 - x0 | x_t = x, k] = mu_k + (t std^2 - (1 - t)) / s_t^2 (x - t mu_k)
    vk = MEANS[None] + ((t * STD**2 - (1 - t)) / s2)[:, :, None] * d
    return np.einsum("nk,nkd->nd", w, vk)

# ---- Sample quality for the ring (we know p_data, so we can count) ----
def ring_report(x, means=MEANS, std=STD):
    """Compare samples with p_data (run it on data samples too, as the reference):
    off_ring: fraction farther than 3 std from every mode (data: about 1%);
    modes_hit: modes with at least one sample (of 8); mode_balance: least / most visited mode (data: close to 1);
    spread: std of the on-ring samples around their mode, relative to the true std (data: 1)."""
    dist = np.linalg.norm(x[:, None, :] - means[None], axis=-1)  # (n,k)
    on = dist.min(1) < 3 * std
    near = dist.argmin(1)
    counts = np.bincount(near[on], minlength=len(means))
    frac = counts / max(on.sum(), 1)
    dev = x[on] - means[near[on]]
    return {"off_ring": round(float(1 - on.mean()), 3), "modes_hit": int((counts > 0).sum()),
            "mode_balance": round(float(frac.min() / frac.max()), 2) if frac.max() > 0 else 0.0,
            "spread": round(float(np.sqrt((dev**2).mean()) / std), 2) if on.any() else float("nan")}

# ---- Reusable plotting helpers ----
def scatter_2d(x, ax=None, title=None, lim=6, **kw):
    ax = ax or plt.gca()
    ax.scatter(x[:,0], x[:,1], s=4, alpha=0.4, **kw)
    ax.set_aspect('equal'); ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    if title: ax.set_title(title)
    return ax


def _density_grid(dist, grid, lim, n_kde):
    """Density image for a Distribution: closed-form logpdf if available, else KDE / histogram."""
    xs = np.linspace(-lim, lim, grid)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    lp = dist.logpdf(pts)
    if lp is not None:
        return np.exp(lp).reshape(grid, grid)
    s = dist.sample(n_kde)                                # no closed form -> estimate from samples
    if gaussian_kde is not None:
        return gaussian_kde(s.T)(pts.T).reshape(grid, grid)
    H, _, _ = np.histogram2d(s[:,0], s[:,1], bins=grid,
                             range=[[-lim,lim],[-lim,lim]], density=True)
    return H.T

def plot_density(source, ax=None, title=None, grid=200, lim=None, n_kde=5000):
    """Plot a density. `source` may be a logpdf function (legacy) or a Distribution.
    For a Distribution with no closed-form density (moons), falls back to a KDE of samples."""
    ax = ax or plt.gca()
    if callable(source):                                # legacy path: plot_density(data_logpdf, ...)
        lim = 6 if lim is None else lim
        xs = np.linspace(-lim, lim, grid)
        gx, gy = np.meshgrid(xs, xs)
        z = np.exp(source(np.stack([gx.ravel(), gy.ravel()], 1))).reshape(grid, grid)
    else:                                               # distribution path: plot_density(p_data, ...)
        lim = source.lim if lim is None else lim
        z = _density_grid(source, grid, lim, n_kde)
    ax.imshow(z, extent=[-lim,lim,-lim,lim], origin='lower', cmap='magma')
    ax.set_aspect('equal')
    if title: ax.set_title(title)
    return ax

def plot_vector_field(vf, ax=None, grid=20, lim=6, **kw):
    """vf: (m,2) points -> (m,2) vectors."""
    ax = ax or plt.gca()
    xs = np.linspace(-lim, lim, grid)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    v = vf(pts)
    ax.quiver(pts[:,0], pts[:,1], v[:,0], v[:,1], **kw)
    ax.set_aspect('equal'); ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    return ax

def plot_trajectories(traj, ax=None, title=None, lim=6, color='C0', alpha=0.25):
    """traj: (steps+1, n, 2). Gray = start (noise), red = end."""
    ax = ax or plt.gca()
    for j in range(traj.shape[1]):
        ax.plot(traj[:, j, 0], traj[:, j, 1], lw=0.6, alpha=alpha, color=color)
    ax.scatter(traj[0, :, 0], traj[0, :, 1], s=10, c='gray', zorder=3, label='start (noise)')
    ax.scatter(traj[-1, :, 0], traj[-1, :, 1], s=10, c='C3', zorder=3, label='end')
    ax.set_aspect('equal'); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    if title: ax.set_title(title)
    return ax
