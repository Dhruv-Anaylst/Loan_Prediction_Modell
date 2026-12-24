"""Render a headless report, or verify all published numbers against a new fit."""

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent / "reports"
INK, BLUE, AMBER, TEAL, MUTED = "#122C49", "#3263A4", "#B3531B", "#047D73", "#52667D"


def page(kicker, headline, footnote, widths=(1, 1)):
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "axes.titlepad": 15,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CCD9E3",
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#E2EAF1",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": widths}
    )
    fig.subplots_adjust(left=0.086, right=0.955, bottom=0.21, top=0.72, wspace=0.33)
    fig.text(0.045, 0.92, kicker.upper(), fontsize=10, color=TEAL, weight="bold")
    fig.text(0.045, 0.838, headline, fontsize=20, weight="bold")
    fig.text(0.045, 0.053, footnote, color=MUTED, fontsize=10)
    return fig, *axes


def main(compute, plot):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Refit and verify the published tables without writing",
    )
    args = parser.parse_args()
    tables = compute()
    fig = plot(tables)
    with io.BytesIO() as buffer:
        fig.savefig(buffer, dpi=160, format="png")
        plt.close(fig)
        image = buffer.getvalue()
    if args.check:
        assert {p.stem for p in OUT.glob("*.csv")} == set(tables)
        with Image.open(OUT / "study.png") as png:
            assert png.size == (1920, 960)
            png.verify()
    else:
        OUT.mkdir(exist_ok=True)
        (OUT / "study.png").write_bytes(image)
    for name, table in tables.items():
        path = OUT / f"{name}.csv"
        if args.check:
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                table.reset_index(drop=True),
                check_dtype=False,
                rtol=0.00001,
                atol=0.00001,
            )
        else:
            table.to_csv(path, index=False, float_format="%.8f", lineterminator="\n")
    print(tables["summary"].round(4).to_string(index=False))
