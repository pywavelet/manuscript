"""Rebuild the Meyer overview and package architecture from a source checkout.

Run from the paper root with the package revision cited in the text, e.g.
    PYTHONPATH=../wdm_transform/src ../wdm_transform/.venv/bin/python src/scripts/figures.py

Uses NumPy, SciPy and Matplotlib. The PDF subject records the package Git SHA.
"""

from pathlib import Path
from subprocess import check_output

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wdm_transform as wdm
from matplotlib.patches import Patch, Rectangle
from scipy.signal import resample
from wdm_transform import transforms, windows

OUT = Path(__file__).resolve().parents[2] / "figures"
SOURCE = Path(wdm.__file__).resolve().parent
REV = check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
if check_output(["git", "status", "--porcelain", "--", "."], cwd=SOURCE):
    raise RuntimeError("Use a clean source tree so the PDF records the exact revision.")
NT, NF, DT, A = 12, 8, 1.0, 1 / 3
BACKEND = wdm.get_backend("numpy")
INK, BLUE, ORANGE = "#1A1A1A", "#4C7A9A", "#A65F3A"
PALE, MID, LINE = "#F4F4F4", "#DCDCDC", "#BEBEBE"
DC, NY = "#C6C6C6", "#ABABAB"
ATOMS = {(3, 2): (r"$\alpha$", BLUE), (9, 5): (r"$\beta$", ORANGE)}


def save(fig, name):
    path = OUT / (name + ".pdf")
    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None, "Subject": f"wdm_transform {REV}"},
    )
    plt.close(fig)
    print(path, REV)


def atoms(ax, spectrum):
    n = NT * NF
    k = np.arange(n)
    freq = np.fft.fftfreq(n, d=DT)
    for (i, m), (label, color) in ATOMS.items():
        # A single non-zero coefficient synthesizes exactly one unit atom.
        packed = np.zeros((NT, NF))
        packed[i, m] = 1
        wave = wdm.WDM(packed, dt=DT, a=A, backend=BACKEND)
        x = wave.to_time_series()
        g = x.data[0]
        gh = wave.to_frequency_series().data[0] / np.sqrt(n)
        direct = windows.gnmf(BACKEND, i, m, freq, DT * NF, NF, A, 1)
        np.testing.assert_allclose(gh, direct, atol=2e-14)
        np.testing.assert_allclose(np.fft.fft(g, norm="ortho"), direct, atol=2e-14)
        for src in (x, x.to_frequency_series()):
            np.testing.assert_allclose(
                src.to_wdm(nt=NT, a=A).coeffs, wave.coeffs, atol=2e-14
            )
        interp = resample(g, 20 * n)
        np.testing.assert_allclose(interp[::20], g, atol=1e-14)
        ax.axvspan(i - 0.5, i + 0.5, color=color, alpha=0.11, lw=0)
        ax.plot(np.arange(interp.size) / (20 * NF), interp, color=color, lw=1.35)
        ax.plot(k / NF, g, ".", color=color, ms=2.8)
        ax.text(i, 0.51, label, color=color, ha="center", va="center", fontsize=11)

        # The continuous positive-frequency lobe passes through the DFT samples.
        f = np.arange(20 * (n // 2) + 1) * 2 / (20 * NT)
        envelope = windows.phi_unit(BACKEND, f - m, A, 1) / np.sqrt(NT)
        np.testing.assert_allclose(envelope[::20], np.abs(gh[: n // 2 + 1]), atol=2e-14)
        spectrum.fill_between(f, envelope, color=color, alpha=0.17, lw=0)
        spectrum.plot(f, envelope, color=color, lw=1.35)
        spectrum.plot(f[::20], envelope[::20], ".", color=color, ms=2.8)
        spectrum.text(m, 0.318, label, color=color, ha="center", fontsize=11)

    ax.set(
        xlim=(0, NT),
        ylim=(-0.59, 0.59),
        yticks=[],
        xlabel=r"time $t$",
        ylabel=r"$g_{nm}[k]$",
    )
    ax.set_xticks([0, NT], ["$0$", "$T$"])
    spectrum.set(
        xlim=(0, NF),
        ylim=(0, 0.35),
        xlabel=r"frequency $f$",
        ylabel=r"$|\tilde g_{nm}[\ell]|$",
    )
    spectrum.set_xticks([0, NF], ["$0$", r"$f_{\max}$"])
    spectrum.set_yticks([0, 1 / np.sqrt(NT)], ["$0$", r"$1/\sqrt{N_t}$"])
    for plot, label in ((ax, "a"), (spectrum, "b")):
        plot.text(0.025, 0.955, rf"$({label})$", transform=plot.transAxes, va="top")
        plot.axhline(0, color=INK, lw=0.65, zorder=0)
        plot.tick_params(length=2.5, pad=2)


def tiling(ax):
    # Pack unique physical cell IDs so every label follows the software mapping.
    physical = np.arange(1, NT * (NF + 1) + 1).reshape(NT, NF + 1)
    physical[1::2, 0] = physical[1::2, -1] = 0
    packed = wdm.pack_wdm(physical, backend=BACKEND)
    assert packed.shape == (NT, NF) and np.all(packed)
    np.testing.assert_array_equal(wdm.unpack_wdm(packed, backend=BACKEND), physical)

    for (j, m), index in np.ndenumerate(packed):
        n, channel = divmod(int(index) - 1, NF + 1)
        text, color = "", INK
        if m == 0:
            assert (n, channel) == (j - j % 2, NF * (j % 2))
            code, fill = ("DC", DC) if channel == 0 else ("Ny", NY)
            text = rf"$\mathrm{{{code}}}_{{{n}}}$"
        else:
            assert (n, channel) == (j, m)
            if (n, m) in ATOMS:
                text, fill = ATOMS[n, m]
                color = "white"
            else:
                phase = windows.cnm(BACKEND, n, m)
                fill = PALE if np.isclose(phase, 1) else MID
        selected = (n, channel) in ATOMS
        ax.add_patch(
            Rectangle(
                (j - 0.5, m - 0.5),
                1,
                1,
                facecolor=fill,
                edgecolor=INK if selected else LINE,
                lw=0.85 if selected else 0.4,
                alpha=0.87 if selected else 1,
                zorder=2 if selected else 1,
            )
        )
        if text:
            ax.text(
                j,
                m,
                text,
                color=color,
                ha="center",
                va="center",
                fontsize=11 if selected else 9,
            )

    ax.set(xlim=(-0.5, NT - 0.5), ylim=(-0.5, NF - 0.5))
    ax.set_xticks([0, NT - 1], ["$0$", "$N_t{-}1$"])
    ax.set_yticks([0, NF - 1], ["$0$", "$N_f{-}1$"])
    ax.tick_params(length=0, pad=5)
    ax.text(-0.205, 1.025, r"$(c)$", transform=ax.transAxes)
    ax.text(0, 1.03, r"$W_{j,m}$", transform=ax.transAxes, fontsize=13)
    keys = ((PALE, "$C_{nm}=1$"), (MID, "$C_{nm}=i$"), (DC, "DC"), (NY, "Nyquist"))
    ax.legend(
        handles=[Patch(facecolor=c, edgecolor=LINE, lw=0.4, label=t) for c, t in keys],
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        borderaxespad=0,
        ncol=4,
        frameon=False,
        columnspacing=1.25,
        labelcolor="#555555",
        fontsize=8.5,
        handletextpad=0.4,
        handlelength=1.45,
        handleheight=1.1,
    )

    # Dimension arrows refer to the physical tiling on the interior channels.
    grey = "#656565"
    for start, end, style, coords in [
        ((2.55, 1.27), (3.45, 1.27), "<->", "data"),
        ((2.26, 1.55), (2.26, 2.45), "<->", "data"),
        ((0.10, -0.105), (0.96, -0.105), "->", "axes fraction"),
        ((-0.095, 0.10), (-0.095, 0.89), "->", "axes fraction"),
    ]:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords=coords,
            arrowprops={
                "arrowstyle": style,
                "color": grey,
                "lw": 0.7,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
    ax.text(3, 1.02, r"$\Delta T$", color=grey, ha="center", va="center", size=9)
    ax.text(1.9, 2, r"$\Delta F$", color=grey, ha="center", va="center", size=9)
    ax.text(0.5, -0.17, r"packed index $j$", ha="center", transform=ax.transAxes)
    ax.text(
        -0.185,
        0.50,
        r"packed channel $m$",
        rotation=90,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.annotate(
        r"$w_{nm}=\sqrt{2}\,\mathrm{Re}[C_{nm}^{*}X_m[n]]$",
        xy=(9.1, 5),
        xytext=(NT + 0.05, 4.72),
        va="center",
        size=9,
        arrowprops={"arrowstyle": "-", "lw": 0.75, "color": INK},
    )


def overview():
    fig = plt.figure(figsize=(10.75, 4.88))
    ax = fig.add_axes([0.058, 0.61, 0.242, 0.372])
    spectrum = fig.add_axes([0.058, 0.10, 0.242, 0.372])
    atoms(ax, spectrum)
    grid = fig.add_axes([0.45, 0.235, 0.408, 0.665])
    tiling(grid)
    save(fig, "wdm_overview")


def architecture():
    from matplotlib.patches import FancyBboxPatch

    # Use point coordinates and the bundled Computer Modern sans face.
    fig, ax = plt.subplots(figsize=(475 / 72, 198 / 72))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 475), ylim=(0, 198))
    ax.set_axis_off()
    grey = "#707070"

    def label(x, y, text, size, color=grey, ha="center"):
        ax.text(
            x,
            y,
            text.replace("_", r"$\_$") if "$" not in text else text,
            ha=ha,
            va="center",
            color=color,
            size=size,
            family="cmss10",
            math_fontfamily="cm",
        )

    def box(x, y, width, title, desc):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - 15.5),
                width,
                31,
                boxstyle="round,pad=0,rounding_size=2",
                fc="white",
                ec="#898989",
                lw=0.4,
            )
        )
        label(x, y + 6.5, title, 9, "#222222")
        label(x, y - 6, desc, 7.8)

    def connect(start, stop, src, dst, forward, inverse):
        assert callable(getattr(src, forward)) and callable(getattr(dst, inverse))
        ax.annotate(
            "",
            xy=(stop, 178),
            xytext=(start, 178),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 0.55,
                "color": grey,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 14,
            },
        )
        label((start + stop) / 2, 185, "." + forward, 7.5)
        label((start + stop) / 2, 171, "." + inverse, 7.5)

    for y, name in [(178, "Public API"), (102, "Transforms"), (25, "Backends")]:
        label(7, y, name, 8.6, ha="left")

    box(94, 178, 62, "TimeSeries", r"$x[k],\ \Delta t$")
    box(264, 178, 91, "FrequencySeries", r"$\tilde x[l],\ \Delta f$")
    box(428, 178, 69, "WDM", r"$N_t\times N_f$ packed")
    connect(
        125,
        218.5,
        wdm.TimeSeries,
        wdm.FrequencySeries,
        "to_frequency_series",
        "to_time_series",
    )
    connect(309.5, 393.5, wdm.FrequencySeries, wdm.WDM, "to_wdm", "to_frequency_series")
    assert hasattr(wdm.TimeSeries, "to_wdm") and hasattr(wdm.WDM, "to_time_series")
    ax.plot([94, 94, 209], [162.5, 149, 149], lw=0.45, color=grey)
    ax.plot([319, 428, 428], [149, 149, 162.5], lw=0.45, color=grey)
    label(264, 148.5, r".to$\_$wdm  $\leftrightarrow$  .to$\_$time$\_$series", 7.5)

    ax.add_patch(
        FancyBboxPatch(
            (69, 4),
            402,
            128,
            boxstyle="round,pad=0,rounding_size=5",
            ec="none",
            fc="#F5F5F5",
        )
    )
    label(78, 124, "package internals", 8.1, "#888888", "left")
    for x, name, formula in [
        (132, "from_freq_to_wdm", r"$\tilde x\mapsto W$"),
        (264, "from_wdm_to_freq", r"$W\mapsto\tilde x$"),
    ]:
        assert callable(getattr(transforms, name))
        box(x, 102, 95, name, formula)
        ax.plot([x, x], [86.5, 61], lw=0.4, color=grey)
    box(405, 102, 76, "windows.py", r"$\tilde\varphi,\ C_{nm},\ \tilde g_{nm}$")

    label(198, 70, "dispatch", 7.5)
    ax.plot([125, 414], [61, 61], lw=0.4, color=grey)
    for x, backend, device in [
        (125, "NumPy", "CPU"),
        (270, "CuPy", "GPU"),
        (414, "JAX", "CPU / GPU / TPU"),
    ]:
        module = transforms._TRANSFORM_MODULES[backend.lower()].split(".")[-1]
        box(x, 25, 99, f"{module}.py", f"{backend} ({device})")
        ax.annotate(
            "",
            xy=(x, 40.5),
            xytext=(x, 61),
            arrowprops={
                "arrowstyle": "->",
                "lw": 0.5,
                "color": grey,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 14,
            },
        )
    save(fig, "architecture")


if __name__ == "__main__":
    with mpl.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
        }
    ):
        overview()
        architecture()
