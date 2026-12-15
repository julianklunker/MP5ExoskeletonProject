"""matplotlib that also works without a screen (e.g. over SSH): figures are always saved as .png, shown if possible."""
import os
import sys

_NO_WINDOW = ("agg", "pdf", "ps", "svg", "cairo", "template")


def pyplot():
    import matplotlib
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_and_show(fig, png=None, show=True):
    import matplotlib
    import matplotlib.pyplot as plt
    if png:
        fig.savefig(png, dpi=120)
        print(f"Saved {png}")
    if show and matplotlib.get_backend().lower() not in _NO_WINDOW:
        plt.show()
    else:
        plt.close(fig)
