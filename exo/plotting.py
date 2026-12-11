import os
import sys

import matplotlib


def pyplot():
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        matplotlib.use("Agg")       # no screen (ssh): only save the figure
    import matplotlib.pyplot as plt
    return plt


def save_and_show(fig, png):
    import matplotlib.pyplot as plt
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()
