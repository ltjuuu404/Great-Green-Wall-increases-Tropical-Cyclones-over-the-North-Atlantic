"""Render Figure 8 from script-relative source data. Change FIGURE_TYPE for optional four-map views."""
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, NullLocator
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
FIGURE_TYPE = "response"  # response, dgpi, engpi, paper_check (archived Figure 7)
DPI = 600
FONT = "Times New Roman"
FONT_SIZE, TITLE_SIZE, BORDER = 10, 14, 0.75
FIG_WIDTH = 183.0  # all layout dimensions below are millimetres
LEFT, RIGHT, TOP, GAP_X = 15.0, 3.5, 7.5, 11.0
LON_RANGE, LAT_RANGE = (-90, -10), (0, 35)
LON_TICKS, LAT_TICKS = (-90,-10,30), (0,35,20)  # start, end, step
MAP_MINOR_COUNT, GPI_MINOR_COUNT = 0, 0  # optional divisions; minor marks stay hidden
SHOW_MAP_GRID = False  # retain the R2 map style
CBAR_RATIO, CBAR_HEIGHT_RATIO, CBAR_GAP = 0.80, 0.06, 7.0
ROW_GAP, BAR_GAP, BAR_HEIGHT, BOTTOM = 14.5, 14.5, 42.0, 8.5
RESPONSE_LEVELS = np.linspace(-1, 1, 11)
ABSOLUTE_LEVELS = np.linspace(0, 5, 11)
GPI_RANGE, GPI_TICKS = (-0.4,1.34), (-0.4,1.2,0.4)
COLORS = {"Uncoupled":"#4B98C7", "Coupled":"#E38039"}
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
    ax.tick_params(which="major",bottom=True,left=True,top=False,right=False,
                   length=4,pad=2,width=BORDER,direction="out")
    ax.tick_params(which="minor",length=0)
    if SHOW_MAP_GRID:
        ax.grid(which="major",color="0.6",linestyle="--",linewidth=0.5)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=TITLE_SIZE,pad=4)
    ax.spines["geo"].set_linewidth(BORDER)
    cax=fig.add_axes(cbar_rect)
    label_ticks=[-0.8,-0.4,0,0.4,0.8] if difference else np.arange(6)
    cbar=fig.colorbar(filled,cax=cax,orientation="horizontal",ticks=label_ticks,extend="both")
    cbar.outline.set_linewidth(BORDER)
    cax.tick_params(which="major",length=2,pad=1.5,width=BORDER,top=False,bottom=True)
    cax.tick_params(which="minor",length=0)


def draw_responses(ax, table):
    positions=np.array([0.,1.16])
    offset=0.19
    yspan=GPI_RANGE[1]-GPI_RANGE[0]
    ax.set_axisbelow(True)
    ax.grid(axis="y",which="major",color="0.63",linestyle="--",linewidth=0.5)
    ax.axhline(0,linewidth=BORDER,color="black",zorder=1)
    for sign,mode in [(-1,"Uncoupled"),(1,"Coupled")]:
        rows=table.xs(mode,level="contrast").loc[["DGPI","ENGPI"]]
        center=rows.estimate.to_numpy()
        ci=np.vstack([center-rows.ci_low.to_numpy(),rows.ci_high.to_numpy()-center])
        x=positions+sign*offset
        ax.bar(x,center,width=0.31,color=COLORS[mode],edgecolor="black",linewidth=BORDER,
               label=mode,zorder=2)
        ax.errorbar(x,center,yerr=ci,fmt="none",ecolor="black",elinewidth=1,
                    capsize=3.4,capthick=1,zorder=3)
    for i,name in enumerate(["DGPI","ENGPI"]):
        group=table.loc[name]
        top=group.loc[["Uncoupled","Coupled"],"ci_high"].max()+0.09*yspan
        x=positions[i]
        ax.plot([x-offset,x-offset,x+offset,x+offset],[top-0.04*yspan,top,top,top-0.04*yspan],
                color="black",linewidth=BORDER)
        p=group.loc["Coupled minus uncoupled response","p_holm"]
        ax.text(x,top+0.014*yspan,f"p = {p:.4f}",va="bottom",ha="center",
                bbox=dict(facecolor="white",edgecolor="none",pad=0.4))
    ax.legend(loc="lower right",bbox_to_anchor=(1.005,1.01),ncol=2,
              columnspacing=1.0,handlelength=1.25,handletextpad=0.35,borderaxespad=0,
              facecolor="white",frameon=False)
    ax.set_xlim(-0.59,positions[-1]+0.59)
    ax.set_xticks(positions,labels=["DGPI","ENGPI"])
    ax.set_ylim(*GPI_RANGE)
    ax.set_yticks(ticks(GPI_TICKS))
    ax.yaxis.set_minor_locator(AutoMinorLocator(GPI_MINOR_COUNT+1) if GPI_MINOR_COUNT else NullLocator())
    ax.tick_params(which="major",bottom=True,left=True,top=False,right=False,direction="out",
                   length=3,width=BORDER,pad=2)
    ax.tick_params(which="minor",length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(BORDER)
    ax.set_ylabel("GGW − CTL",labelpad=1.5)
    ax.set_title("(g) MDR-mean GPI response",loc="left",fontsize=TITLE_SIZE,fontweight="bold",pad=5)


def map_panels(annual):
    means=annual[["dgpi","engpi"]].mean("year_index",skipna=False)
    delta=means.sel(experiment="GGW")-means.sel(experiment="CTL")
    if FIGURE_TYPE=="response":
        panels=[]
        for mode,letters in [("Uncoupled","ab"),("Coupled","cd")]:
            for index,letter in zip(["dgpi","engpi"],letters):
                panels.append((delta[index].sel(configuration=mode),
                               f"({letter}) {mode} {index.upper()} (GGW-CTL)",True))
        for index,letter,operation in [("dgpi","e","c-a"),("engpi","f","d-b")]:
            panel=delta[index].sel(configuration="Coupled")-delta[index].sel(configuration="Uncoupled")
            panels.append((panel,f"({letter}) {index.upper()} Diff ({operation})",True))
        return panels
    if FIGURE_TYPE in ("dgpi","engpi"):
        return [(means[FIGURE_TYPE].sel(configuration=mode,experiment=exp),f"({letter}) {mode} {exp}",False)
                for letter,(mode,exp) in zip("abcd",[("Coupled","CTL"),("Coupled","GGW"),("Uncoupled","CTL"),("Uncoupled","GGW")])]
    if FIGURE_TYPE=="paper_check":
        ref=xr.load_dataset(HERE.parent/"figure7"/"F07_gpi_and_environmental_contributions.nc")
        return [(ref[key],f"({letter}) {key.split('_')[0].upper()} {label}",diff) for key,letter,label,diff in
                [("dgpi_ctrl","a","Climatology",False),("engpi_ctrl","b","Climatology",False),
                 ("dgpi_diff","c","Difference",True),("engpi_diff","d","Difference",True)]]
    raise ValueError(f"Unknown FIGURE_TYPE: {FIGURE_TYPE}")


def main():
    cartopy.config["data_dir"]=HERE.parent/"map_data"
    cartopy.config["pre_existing_data_dir"]=HERE.parent/"map_data"
    font_manager.findfont(FONT,fallback_to_default=False)
    plt.rcParams.update({"font.family": FONT,"font.size": FONT_SIZE,"font.weight":"normal",
                         "axes.labelsize":FONT_SIZE,"xtick.labelsize":FONT_SIZE,"ytick.labelsize":FONT_SIZE,
                         "legend.fontsize":FONT_SIZE,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.facecolor":"white","figure.facecolor":"white","axes.linewidth":BORDER})
    ds=xr.load_dataset(HERE/"F08_JAS_annual_gpi.nc")
    if ds.attrs["rh_hpa"]!=600 or ds.attrs["months"]!="7,8,9":
        raise ValueError("The published comparison requires 600 hPa RH and physical JAS")
    panels=map_panels(ds)
    nrows=len(panels)//2
    width=(FIG_WIDTH-LEFT-RIGHT-GAP_X)/2
    height=width*(LAT_RANGE[1]-LAT_RANGE[0])/(LON_RANGE[1]-LON_RANGE[0])
    cbar_height=CBAR_HEIGHT_RATIO*height
    row=height+CBAR_GAP+cbar_height+ROW_GAP
    extra=BAR_GAP+BAR_HEIGHT if FIGURE_TYPE=="response" else 0
    total=TOP+(nrows-1)*row+height+CBAR_GAP+cbar_height+BOTTOM+extra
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
    if FIGURE_TYPE=="response":
        table=pd.read_csv(HERE/"F08_MDR_response_statistics.csv").set_index(["index","contrast"])
        ax=fig.add_axes(rectangle(LEFT,BOTTOM,2*width+GAP_X,BAR_HEIGHT))
        draw_responses(ax,table)
    OUTPUT.mkdir(exist_ok=True)
    stem="F08" if FIGURE_TYPE=="response" else "F08_"+FIGURE_TYPE
    for ext in ["pdf","svg","png","jpg"]:
        options={"pil_kwargs":{"quality":95}} if ext=="jpg" else {}
        fig.savefig(OUTPUT/f"{stem}.{ext}",dpi=DPI,facecolor="white",**options)
    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


if __name__=="__main__":
    main()
