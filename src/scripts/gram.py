"""Plot the two unitary identities and white and coloured noise correlations for the packed Meyer basis."""

from pathlib import Path
from subprocess import check_output

import matplotlib.pyplot as plt
import numpy as np
import wdm_transform as wdm
from likelihood_dense import packed_rows
from wdm_transform import TimeSeries

source = Path(wdm.__file__).resolve().parent
revision = check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
if check_output(["git", "status", "--porcelain", "--", "."], cwd=source):
    raise RuntimeError("Use a clean source tree to record the package revision.")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 10.5,
        "axes.titlesize": 12.6,
        "axes.labelsize": 10.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    }
)
# A batch of unit impulses gives the real analysis matrix.
q = np.asarray(TimeSeries(np.eye(64), dt=1).to_wdm(nt=8).coeffs).reshape(64, 64).T
ell, atoms = packed_rows(8, 8)
g = np.fft.fftshift(np.fft.ifft(q, norm="ortho"), axes=-1)
np.testing.assert_allclose(g, atoms, atol=1e-13)
gram, complete = g @ g.conj().T, g.conj().T @ g
for matrix in gram, complete:
    print("Max residual", np.max(np.abs(matrix - np.eye(64))))
    np.testing.assert_allclose(matrix, np.eye(64), atol=2e-14)


def correlation(d):
    cov = ((g * d) @ g.conj().T).real
    sigma = np.sqrt(cov.diagonal())
    return cov / sigma[:, None] / sigma[None, :]


white = correlation(np.ones_like(ell))
off_diagonal = ~np.eye(64, dtype=bool)
np.testing.assert_allclose(white, np.eye(64), atol=2e-14)
print("White max off-diagonal", np.max(np.abs(white[off_diagonal])))

rho = correlation(1 + 20 * np.exp(-0.5 * ((np.abs(ell) - 1) / 0.5) ** 2))
# Row-major W[j,m] gives packed index 8*j + m. The edges alternate at m=0.
dc = np.arange(0, 64, 16)
nyquist = dc + 8
np.testing.assert_allclose(rho[np.ix_(dc, nyquist)], 0, atol=2e-14)
np.testing.assert_allclose(rho[dc[0], dc[2]], -0.70, atol=5e-4)
print("Line spectrum Corr(DC0, DC4)", rho[dc[0], dc[2]])

# Use the same limits and lower-left origin for all four matrices.
fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.52))
fig.subplots_adjust(
    left=0.077, right=0.964, bottom=0.06, top=0.94, wspace=0.29, hspace=0.32
)
titles = [
    r"$(GG^\dagger)_{\alpha\beta}=\sum_\ell G_{\alpha\ell}G^*_{\beta\ell}$",
    r"$(G^\dagger G)_{\ell\ell'}=\sum_\alpha G^*_{\alpha\ell}G_{\alpha\ell'}$",
    r"White noise  $(D_\ell=1)$",
    "Coloured noise  (spectral line)",
]
for panel, ax, matrix, title in zip(
    "abcd", axes.flat, (gram, complete, white, rho), titles
):
    im = ax.imshow(
        np.abs(matrix),
        origin="lower",
        vmin=0,
        vmax=1,
        cmap="viridis",
        interpolation="none",
        rasterized=True,
    )
    ax.set_title(title, pad=13 if panel in "ab" else 8)
    ax.text(
        -0.175,
        1.045,
        f"({panel})",
        transform=ax.transAxes,
        weight="bold",
        fontsize=12.6,
        ha="left",
        va="center",
    )
    if panel == "b":
        ticks = np.arange(-30, 31, 10)
        ax.set_xticks(ticks + 32, ticks)
        ax.set_yticks(ticks + 32, ticks)
        ax.set_xlabel(r"Fourier bin $\ell'$")
        ax.set_ylabel(r"Fourier bin $\ell$")
    else:
        ticks = np.arange(0, 64, 8)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(r"packed index $\beta$")
        ax.set_ylabel(r"packed index $\alpha$")
        for boundary in ticks[1:] - 0.5:
            ax.axhline(boundary, color="white", lw=0.4, alpha=0.55)
            ax.axvline(boundary, color="white", lw=0.4, alpha=0.55)
    if panel in "ab":
        residual = np.max(np.abs(matrix - np.eye(64)))
        product = r"GG^\dagger" if panel == "a" else r"G^\dagger G"
        ax.text(
            0.98,
            0.03,
            rf"$\max|{product}-I|$ = {residual:.1e}",
            transform=ax.transAxes,
            fontsize=9.5,
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3},
        )
    fig.colorbar(
        im,
        ax=ax,
        fraction=0.05,
        pad=0.025,
        shrink=0.92,
        ticks=np.linspace(0, 1, 6),
        label="absolute inner product" if panel in "ab" else "absolute correlation",
    )
fig.savefig(
    Path(__file__).resolve().parents[2] / "figures/wdm_orthogonality_decorrelation.pdf",
    bbox_inches="tight",
    pad_inches=0.055,
    metadata={
        "CreationDate": None,
        "Subject": f"wdm-transform {revision}",
    },
)
plt.close(fig)
