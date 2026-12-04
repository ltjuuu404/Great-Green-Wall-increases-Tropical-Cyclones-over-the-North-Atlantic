"""Render the R2 Figure 8 maps and annual MDR violin plots from local sources."""
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import AutoMinorLocator, NullLocator
import numpy as np
import pandas as pd
import xarray as xr

from prepare_gpi import load_r2_maps, select_coupled_grid

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
FIGURE_TYPE = "response"  # response, dgpi, engpi, paper_check (archived Figure 7)
DPI = 600
FONT = "Times New Roman"
FONT_SIZE, TITLE_SIZE, BORDER = 10, 14, 0.75
FIG_WIDTH = 183.0  # all layout dimensions below are millimetres
LEFT, RIGHT, TOP, GAP_X = 11.5, 3.5, 7.5, 11.0
LON_RANGE, LAT_RANGE = (-90, -10), (0, 35)
LON_TICKS, LAT_TICKS = (-90,-10,30), (0,35,20)  # start, end, step
MAP_MINOR_COUNT, GPI_MINOR_COUNT = 1, 0
MAP_BORDER, MAP_MINOR_WIDTH, MAP_MINOR_LENGTH = 1.5, 1.25, 2.5
SHOW_MAP_GRID = False  # retain the R2 map style
CBAR_RATIO, CBAR_ASPECT, CBAR_GAP = 1.0, 40.0, 7.0
MAP_BOTTOM, MAP_ROW_EXTRA = 7.0, 6.0
VIOLIN_GAP, VIOLIN_HEIGHT, VIOLIN_BOTTOM = 14.5, 49.0, 14.0
RESPONSE_LEVELS = np.linspace(-1, 1, 11)
ABSOLUTE_LEVELS = np.linspace(0, 5, 11)
GPI_RANGE, GPI_TICKS = (0.5, 5.5), (1.0, 5.0, 1.0)
EXPERIMENT_COLORS = {"CTL": "#377EB8", "GGW": "#DE732C"}
VIOLIN_WIDTH = 0.53
MDR = (-70., -17.5, 10., 20.)
SHOW_FIGURE = False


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


def mark_test(ax, left, right, height, p_value, prefix=""):
    hook = (GPI_RANGE[1] - GPI_RANGE[0]) * 0.021
    ax.plot([left, left, right, right], [height-hook, height, height, height-hook],
            color="black", linewidth=BORDER, zorder=5)
    ax.annotate(f"{prefix}p = {p_value:.3g}", xy=((left+right)/2, height),
                xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=6)


def draw_violins(ax, annual, statistics):
    configurations = ("Uncoupled", "Coupled")
    indexes = ("DGPI", "ENGPI")
    pair_centres = np.array([[0., 1.65], [3.95, 5.60]])
    offset = 0.38
    yspan = GPI_RANGE[1] - GPI_RANGE[0]
    rng = np.random.default_rng(8)
    groups = {key: group.sort_values("model_year")
              for key, group in annual.groupby(["configuration", "experiment"])}
    ax.set_axisbelow(True)
    ax.grid(axis="y",which="major",color="0.63",linestyle="--",linewidth=0.5)
    for index, centres in zip(indexes, pair_centres):
        pair_heights = []
        for configuration, centre in zip(configurations, centres):
            pair_values = []
            for experiment, position in zip(EXPERIMENT_COLORS, centre + np.array([-offset, offset])):
                group = groups[configuration, experiment]
                values = group[index].to_numpy()
                if len(values) != 30 or not np.isfinite(values).all() or group.model_year.nunique() != 30:
                    raise ValueError(f"Expected 30 annual {index} values for {configuration} {experiment}")
                color = EXPERIMENT_COLORS[experiment]
                violin = ax.violinplot(values, positions=[position], widths=VIOLIN_WIDTH,
                                       bw_method="scott", showextrema=False)["bodies"][0]
                violin.set_alpha(None)
                violin.set_facecolor(to_rgba(color, 0.42))
                violin.set_edgecolor("black")
                violin.set_linewidth(BORDER)
                # Only the display positions are jittered. The y values are the model years' JAS means.
                jitter = rng.uniform(-0.07, 0.07, size=values.size)
                ax.scatter(position+jitter, values, s=6, color=color, alpha=0.75,
                           linewidths=0, zorder=3)
                ax.scatter(position, values.mean(), s=25, facecolor="white", edgecolor="black",
                           linewidth=BORDER, zorder=4)
                pair_values.append(values)
            height = max(values.max() for values in pair_values) + 0.04*yspan
            p_value = statistics.loc[(index, configuration), "p_raw"]
            mark_test(ax, centre-offset, centre+offset, height, p_value)
            pair_heights.append(height)
        response_p = statistics.loc[(index, "Coupled minus uncoupled response"), "p_raw"]
        mark_test(ax, centres[0]-offset, centres[-1]+offset, max(pair_heights)+0.12*yspan,
                  response_p, prefix="Response difference, ")
        ax.annotate(index, xy=(centres.mean(), 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -19), textcoords="offset points", ha="center", va="top")
    handles = [Patch(facecolor=to_rgba(color, 0.42), edgecolor="black", linewidth=BORDER,
                     label=experiment) for experiment, color in EXPERIMENT_COLORS.items()]
    ax.legend(handles=handles,loc="lower right",bbox_to_anchor=(1.005,1.01),ncol=2,
              columnspacing=1.0,handlelength=1.25,handletextpad=0.35,borderaxespad=0,
              facecolor="white",frameon=False)
    ax.set_xlim(pair_centres[0,0]-0.9, pair_centres[-1,-1]+0.9)
    labels = ("Uncoupled (JAS)", "Coupled (JJA)")
    ax.set_xticks(pair_centres.ravel(), labels=labels*len(indexes))
    ax.set_ylim(*GPI_RANGE)
    ax.set_yticks(ticks(GPI_TICKS))
    ax.yaxis.set_minor_locator(AutoMinorLocator(GPI_MINOR_COUNT+1) if GPI_MINOR_COUNT else NullLocator())
    ax.tick_params(which="major",bottom=True,left=True,top=False,right=False,direction="out",
                   length=3,width=BORDER,pad=2)
    ax.tick_params(which="minor",length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(BORDER)
    ax.set_ylabel("Index value",labelpad=1.5)
    ax.set_title("(g) MDR-mean GPI",loc="left",fontsize=TITLE_SIZE,fontweight="bold",pad=5)


def map_panels():
    if FIGURE_TYPE == "paper_check":
        ref = xr.load_dataset(HERE.parent/"figure7"/"F07_gpi_and_environmental_contributions.nc")
        return [(ref[key], f"({letter}) {key.split('_')[0].upper()} {label}", difference)
                for key, letter, label, difference in [
                    ("dgpi_ctrl", "a", "Climatology", False),
                    ("engpi_ctrl", "b", "Climatology", False),
                    ("dgpi_diff", "c", "Difference", True),
                    ("engpi_diff", "d", "Difference", True),
                ]]

    coupled, uncoupled = load_r2_maps()
    if FIGURE_TYPE == "response":
        panels = []
        for index, letter in zip(("dgpi", "engpi"), "ab"):
            response = uncoupled[f"{index}_noncoupled_response"]
            panels.append((response, f"({letter}) Uncoupled {index.upper()} (GGW-CTL)", True))
        for index, letter in zip(("dgpi", "engpi"), "cd"):
            response = coupled[f"{index}_diff"].reset_coords(drop=True)
            panels.append((response, f"({letter}) Coupled {index.upper()} (GGW-CTL)", True))
        for index, letter, operation in [("dgpi", "e", "c-a"), ("engpi", "f", "d-b")]:
            uncoupled_response = uncoupled[f"{index}_noncoupled_response"]
            coupled_response = select_coupled_grid(coupled[f"{index}_diff"], uncoupled_response)
            response = coupled_response - uncoupled_response
            panels.append((response, f"({letter}) {index.upper()} Diff ({operation})", True))
        return panels

    if FIGURE_TYPE in ("dgpi", "engpi"):
        index = FIGURE_TYPE
        ctl = coupled[f"{index}_ctrl"].reset_coords(drop=True)
        ggw = ctl.astype("float64") + coupled[f"{index}_diff"].reset_coords(drop=True).astype("float64")
        return [
            (ctl, "(a) Coupled CTL", False),
            (ggw, "(b) Coupled GGW", False),
            (uncoupled[f"{index}_noncoupled_ctl"], "(c) Uncoupled CTL", False),
            (uncoupled[f"{index}_noncoupled_ggw"], "(d) Uncoupled GGW", False),
        ]
    raise ValueError(f"Unknown FIGURE_TYPE: {FIGURE_TYPE}")

def main():
    cartopy.config["data_dir"]=HERE.parent/"map_data"
    cartopy.config["pre_existing_data_dir"]=HERE.parent/"map_data"
    font_manager.findfont(FONT,fallback_to_default=False)
    plt.rcParams.update({"font.family": FONT,"font.size": FONT_SIZE,"font.weight":"normal",
                         "axes.labelsize":FONT_SIZE,"xtick.labelsize":FONT_SIZE,"ytick.labelsize":FONT_SIZE,
                         "legend.fontsize":FONT_SIZE,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.facecolor":"white","figure.facecolor":"white","axes.linewidth":BORDER})
    panels = map_panels()
    nrows=len(panels)//2
    width=(FIG_WIDTH-LEFT-RIGHT-GAP_X)/2
    height=width*(LAT_RANGE[1]-LAT_RANGE[0])/(LON_RANGE[1]-LON_RANGE[0])
    cbar_height = width * CBAR_RATIO / CBAR_ASPECT
    row = height + CBAR_GAP + cbar_height + MAP_BOTTOM + MAP_ROW_EXTRA
    show_violins = FIGURE_TYPE == "response"
    extra = VIOLIN_GAP + VIOLIN_HEIGHT if show_violins else 0
    bottom_margin = VIOLIN_BOTTOM if show_violins else MAP_BOTTOM
    total=TOP+(nrows-1)*row+height+CBAR_GAP+cbar_height+bottom_margin+extra
    fig=plt.figure(figsize=(FIG_WIDTH/25.4,total/25.4))
    def rectangle(x,y,w,h):
        return [x/FIG_WIDTH,y/total,w/FIG_WIDTH,h/total]
    for i,(field,title,difference) in enumerate(panels):
        r,c=divmod(i,2)
        left=LEFT+c*(width+GAP_X)
        bottom=total-TOP-r*row-height
        cbw=width*CBAR_RATIO
        make_map(fig,rectangle(left,bottom,width,height),
                 rectangle(left+(width-cbw)/2,bottom-CBAR_GAP-cbar_height,cbw,cbar_height),
                 field,title,difference)
    if show_violins:
        annual = pd.read_csv(HERE/"F08_MDR_annual_gpi.csv")
        statistics = pd.read_csv(HERE/"F08_MDR_response_statistics.csv").set_index(["index","contrast"])
        ax = fig.add_axes(rectangle(LEFT, bottom_margin, 2*width+GAP_X, VIOLIN_HEIGHT))
        draw_violins(ax, annual, statistics)
    OUTPUT.mkdir(exist_ok=True)
    stem="F08" if FIGURE_TYPE=="response" else "F08_"+FIGURE_TYPE
    for ext in ["pdf","svg","png","jpg"]:
        options={"pil_kwargs":{"quality":95}} if ext=="jpg" else {}
        temporary = OUTPUT/f"{stem}.tmp.{ext}"
        fig.savefig(temporary,dpi=DPI,facecolor="white",**options)
        temporary.replace(OUTPUT/f"{stem}.{ext}")
    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


if __name__=="__main__":
    main()
