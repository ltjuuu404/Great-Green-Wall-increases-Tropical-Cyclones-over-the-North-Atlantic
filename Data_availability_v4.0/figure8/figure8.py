"""Render the Figure 8 maps and MDR response bars on the restored Figure 7 basis."""
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, NullLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
SOURCE = HERE
OUTPUT = HERE / "outputs"
FIGURE7_REFERENCE = HERE.parent / "figure7" / "F07_gpi_and_environmental_contributions.nc"
DPI = 600
FONT = "Times New Roman"
FONT_SIZE, TITLE_SIZE, BORDER = 10, 14, 0.75
FIG_WIDTH = 183.0  # layout dimensions in mm
LEFT, RIGHT, TOP, GAP_X = 11.5, 3.5, 7.5, 11.0
LON_RANGE, LAT_RANGE = (-90, -10), (0, 35)
LON_TICKS, LAT_TICKS = (-90, -10, 30), (0, 35, 20)
MAP_MINOR_COUNT = 1
MAP_BORDER, MAP_MINOR_WIDTH, MAP_MINOR_LENGTH = 1.5, 1.25, 2.5
SHOW_MAP_GRID = False  # retain the R2 map style
CBAR_RATIO, CBAR_ASPECT, CBAR_GAP = 1.0, 40.0, 7.0
MAP_BOTTOM, MAP_ROW_EXTRA = 7.0, 6.0
RESPONSE_LEVELS = np.linspace(-1, 1, 11)
ABSOLUTE_LEVELS = np.linspace(0, 5, 11)
MDR = (-70.0, -17.5, 10.0, 20.0)

BAR_GAP, BAR_HEIGHT, BAR_BOTTOM = 14.5, 43.0, 14.0
BAR_WIDTH = 0.24
GPI_RANGE, GPI_TICKS, GPI_MINOR_COUNT = (-0.28, 0.94), (-0.2, 0.8, 0.2), 0
CONFIGURATIONS = ("Uncoupled", "Coupled")
COLORS = ("#3B83B6", "#DF782E")
INDICES = ("DGPI", "ENGPI")


def ticks(spec):
    start, end, spacing = spec
    return np.arange(start, end + 1e-8, spacing)


def make_map(fig, rect, cbar_rect, field, title, difference):
    crs=ccrs.PlateCarree()
    ax=fig.add_axes(rect,projection=crs)
    lat, lon = [next(d for d in field.dims if d.startswith(n)) for n in ("lat","lon")]
    levels = RESPONSE_LEVELS if difference else ABSOLUTE_LEVELS
    filled=ax.contourf(field[lon], field[lat], field.transpose(lat,lon),levels=levels,
                       cmap="RdBu_r" if difference else "YlOrRd",extend="both",transform=crs)
    ax.coastlines("50m",linewidth=0.45,zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),linewidth=0.3,linestyle=":",zorder=6)
    x0,x1,y0,y1=MDR
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor="black",
                           linewidth=BORDER,transform=crs,zorder=7))
    ax.set_extent([*LON_RANGE,*LAT_RANGE],crs=crs)
    ax.set_xticks(ticks(LON_TICKS),crs=crs)
    ax.set_yticks(ticks(LAT_TICKS),crs=crs)
    ax.set_xlim(*LON_RANGE)
    ax.set_ylim(*LAT_RANGE)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_minor_locator(AutoMinorLocator(MAP_MINOR_COUNT+1) if MAP_MINOR_COUNT else NullLocator())
    ax.tick_params(which="major", bottom=True, left=True, top=False, right=False,
                   length=5, pad=2, width=MAP_BORDER, direction="out")
    ax.tick_params(which="minor", bottom=True, left=True, top=False, right=False,
                   length=MAP_MINOR_LENGTH, width=MAP_MINOR_WIDTH, direction="out")
    if SHOW_MAP_GRID:
        ax.grid(which="major",color="0.6",linestyle="--",linewidth=0.5)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=TITLE_SIZE, pad=5)
    ax.spines["geo"].set_linewidth(MAP_BORDER)
    cax = fig.add_axes(cbar_rect)
    cbar = fig.colorbar(filled, cax=cax, orientation="horizontal", extend="both", spacing="uniform")
    cbar.outline.set_linewidth(BORDER)
    cax.tick_params(which="major",length=2,pad=1.5,width=BORDER,top=False,bottom=True)
    cax.tick_params(which="minor",length=0)


def map_panels():
    coupled = xr.load_dataset(FIGURE7_REFERENCE)
    uncoupled = xr.load_dataset(SOURCE / "F08_gpi_experiment_inputs.nc")
    panels = []
    for index, letter in zip(("dgpi", "engpi"), "ab"):
        response = uncoupled[f"{index}_noncoupled_response"]
        panels.append((response, f"({letter}) Uncoupled {index.upper()} (GGW-CTL)", True))
    for index, letter in zip(("dgpi", "engpi"), "cd"):
        response = coupled[f"{index}_diff"].reset_coords(drop=True)
        panels.append((response, f"({letter}) Coupled {index.upper()} (GGW-CTL)", True))
    for index, letter, operation in [("dgpi", "e", "c-a"), ("engpi", "f", "d-b")]:
        uncoupled_response = uncoupled[f"{index}_noncoupled_response"]
        coupled_response = coupled[f"{index}_diff"].reset_coords(drop=True).rename(
            {f"lat_{index}": "lat", f"lon_{index}": "lon"}
        ).sel(lat=uncoupled_response.lat, lon=uncoupled_response.lon)
        panels.append((coupled_response - uncoupled_response, f"({letter}) {index.upper()} Diff ({operation})", True))
    return panels


def draw_responses(ax, table):
    centres = np.array([0.0, 2.25])
    offsets = np.array([-0.31, 0.31])
    pairs = centres[:, None] + offsets
    hook = 0.035
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="0.63", linestyle="--", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=BORDER, zorder=1)
    for index, centre, positions in zip(INDICES, centres, pairs):
        rows = table.loc[index].loc[list(CONFIGURATIONS)]
        values = rows.estimate.to_numpy()
        errors = np.vstack((values - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - values))
        ax.bar(positions, values, width=BAR_WIDTH, color=COLORS, edgecolor="black",
               linewidth=BORDER, zorder=2)
        ax.errorbar(positions, values, yerr=errors, fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=3.2, capthick=0.9, zorder=3)
        for position, value, side, alignment in zip(positions, values, (-1, 1), ("right", "left")):
            ax.annotate(f"{value:.4f}", (position + side * BAR_WIDTH / 2, value),
                        xytext=(4 * side, 1), textcoords="offset points",
                        ha=alignment, va="bottom", zorder=5)
        left, right = positions
        bracket_y = rows.ci_high.max() + 0.082
        ax.plot([left, left, right, right],
                [bracket_y - hook, bracket_y, bracket_y, bracket_y - hook],
                color="black", linewidth=BORDER, zorder=4)
        p = table.loc[(index, "Coupled minus uncoupled response"), "p_raw"]
        ax.annotate(f"p = {p:.3g}", (centre, bracket_y), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.45))
        ax.annotate(index, (centre, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -20), textcoords="offset points", ha="center", va="top")
    ax.set_xlim(centres[0] - 0.96, centres[-1] + 0.96)
    ax.set_xticks(pairs.ravel(), labels=["UC", "C", "UC", "C"])
    ax.set_ylim(*GPI_RANGE)
    ax.set_yticks(ticks(GPI_TICKS))
    ax.yaxis.set_minor_locator(AutoMinorLocator(GPI_MINOR_COUNT + 1) if GPI_MINOR_COUNT else NullLocator())
    ax.tick_params(which="major", bottom=True, left=True, top=False, right=False,
                   direction="out", length=3, width=BORDER, pad=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(BORDER)
        spine.set_edgecolor("black")
    ax.set_ylabel("GGW − CTL")
    ax.yaxis.set_label_coords(-0.051, 0.5)
    ax.yaxis.label.set_verticalalignment("center")
    ax.set_title("(g) MDR-mean GPI response", loc="left", fontsize=TITLE_SIZE, fontweight="bold", pad=5)


def main():
    map_data = HERE.parent / "map_data"
    cartopy.config.update(data_dir=map_data, pre_existing_data_dir=map_data)
    for name in ("physical/ne_50m_coastline.shp", "cultural/ne_50m_admin_0_boundary_lines_land.shp"):
        if not (map_data / "shapefiles/natural_earth" / name).is_file():
            raise FileNotFoundError(name)
    font_manager.findfont(FONT, fallback_to_default=False)
    plt.rcParams.update({"font.family": FONT, "font.size": FONT_SIZE, "font.weight": "normal",
                         "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    width = (FIG_WIDTH - LEFT - RIGHT - GAP_X) / 2
    height = width * (LAT_RANGE[1] - LAT_RANGE[0]) / (LON_RANGE[1] - LON_RANGE[0])
    cbar_height = width * CBAR_RATIO / CBAR_ASPECT
    row = height + CBAR_GAP + cbar_height + MAP_BOTTOM + MAP_ROW_EXTRA
    total = TOP + 2 * row + height + CBAR_GAP + cbar_height + BAR_GAP + BAR_HEIGHT + BAR_BOTTOM
    fig = plt.figure(figsize=(FIG_WIDTH / 25.4, total / 25.4))

    def rectangle(x, y, width, height):
        return [x / FIG_WIDTH, y / total, width / FIG_WIDTH, height / total]

    for i, (field, title, difference) in enumerate(map_panels()):
        r, c = divmod(i, 2)
        left = LEFT + c * (width + GAP_X)
        bottom = total - TOP - r * row - height
        cbw = width * CBAR_RATIO
        make_map(fig, rectangle(left, bottom, width, height),
                 rectangle(left + (width - cbw) / 2, bottom - CBAR_GAP - cbar_height, cbw, cbar_height),
                 field, title, difference)
    table = pd.read_csv(SOURCE / "F08_MDR_response_statistics.csv").set_index(["index", "contrast"])
    ax = fig.add_axes(rectangle(LEFT, BAR_BOTTOM, 2 * width + GAP_X, BAR_HEIGHT))
    draw_responses(ax, table)
    OUTPUT.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png", "jpg"):
        options = {"pil_kwargs": {"quality": 95, "subsampling": 0}} if ext == "jpg" else {}
        temp = OUTPUT / f"F08.tmp.{ext}"
        fig.savefig(temp, dpi=DPI, facecolor="white", **options)
        temp.replace(OUTPUT / f"F08.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
