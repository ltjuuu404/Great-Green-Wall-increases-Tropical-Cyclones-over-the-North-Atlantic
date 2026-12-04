"""Build the annual JAS GPI maps, MDR means and planned contrasts for Figure 8."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t

HERE = Path(__file__).resolve().parent
MDR = dict(lon=slice(-70.0, -17.5), lat=slice(10.0, 20.0))
MODELS = ("Uncoupled", "Coupled")
INDICES = ("dgpi", "engpi")


def annual_indices(source, grid):
    if list(source.month.values) != [7, 8, 9] or source.sizes["year_index"] != 30:
        raise ValueError("Expected 30 complete July–September seasons")
    if source.rh600.attrs.get("pressure_hPa") != 600:
        raise ValueError("Figure 7 reconstruction requires 600 hPa relative humidity")
    d = source.astype("float64")
    # Apply the historical equations to each monthly native-grid field.
    with np.errstate(invalid="ignore"):
        dgpi = ((2 + .1*d.vs)**-1.7 * (5.5 - 1.e5*d.dudy500)**2.3
                * (5 - 20*d.omega500)**3.3 * (5.5 + abs(1.e5*d.eta_dgpi))**2.4
                * np.exp(-11.8) - 1)
        engpi = ((1.e5 * abs(d.eta_engpi))**1.5 * (d.rh600/50.)**3
                 * (d.pi/70.)**3 * (1 + .1*d.vs_engpi)**-2)
    annual = xr.Dataset({"dgpi": dgpi, "engpi": engpi}).mean("month", skipna=False)
    native_is_target = (np.isin(grid.lat, annual.lat).all() and np.isin(grid.lon, annual.lon).all())
    if native_is_target:
        result = annual.sel(lat=grid.lat, lon=grid.lon)
    else:
        result = annual.interp(lat=grid.lat, lon=grid.lon, method="linear")
    result["model_year"] = source.model_year
    return result


def welch_contrast(samples, signs):
    """Welch–Satterthwaite CI and two-sided test for a linear contrast of means."""
    n = np.array([len(x) for x in samples])
    if not np.all(n == 30):
        raise ValueError("Each independent integration must provide 30 JAS means")
    terms = np.array([x.var(ddof=1) for x in samples]) / n * np.square(signs)
    estimate = float(np.dot(signs, [x.mean() for x in samples]))
    se = np.sqrt(terms.sum())
    df = terms.sum()**2 / np.sum(terms**2/(n-1))
    half = t.ppf(.975, df) * se
    return dict(estimate=estimate, ci_low=estimate-half, ci_high=estimate+half,
                df=df, p_raw=2*t.sf(abs(estimate/se), df))


def summarize(ds):
    inside = ds.sel(**MDR)
    regions = {}
    for index in INDICES:
        valid = inside[index+"_mask"].astype(bool)
        if not valid.any():
            raise ValueError("Empty MDR mask")
        regions[index.upper()] = inside[index].where(valid).mean(("lat","lon"), skipna=True)
    series = xr.Dataset(regions)
    series["model_year"] = ds.model_year
    rows = series.to_dataframe().reset_index()[["configuration","experiment","model_year","DGPI","ENGPI"]]
    if rows.isna().any().any() or rows.duplicated(["configuration","experiment","model_year"]).any():
        raise ValueError("Incomplete or duplicate season")
    contrasts = []
    for index in ("DGPI", "ENGPI"):
        groups = {(mode,run): part[index].to_numpy() for (mode,run),part in rows.groupby(["configuration","experiment"])}
        ordered = []
        for mode in MODELS:
            samples = [groups[mode,"GGW"], groups[mode,"CTL"]]
            ordered.extend(samples)
            contrasts.append(dict(index=index, contrast=mode, **welch_contrast(samples, [1,-1])))
        contrasts.append(dict(index=index, contrast="Coupled minus uncoupled response",
                              **welch_contrast(ordered, [-1,1,1,-1])))
    stats = pd.DataFrame(contrasts)
    # The two bracketed interaction tests constitute the planned family.
    ii = stats.loc[stats.contrast.eq("Coupled minus uncoupled response")].sort_values("p_raw").index
    stats["p_holm"] = np.nan
    stats.loc[ii,"p_holm"] = np.minimum(1., np.maximum.accumulate(stats.loc[ii,"p_raw"].to_numpy() * [2,1]))
    return rows, stats


def main():
    with xr.open_dataset(HERE/"F08_ocean_mask.nc") as s:
        mask = s["paper_sst25_ocean_mask"].load().astype(bool)
    groups = []
    for model in MODELS:
        with xr.open_dataset(HERE/f"F08_JAS_{model.lower()}_monthly_terms.nc") as src:
            groups.append(annual_indices(src,mask).load())
    ds = xr.concat(groups, pd.Index(MODELS,name="configuration"), join="exact")
    for name in INDICES:
        keep = mask & np.isfinite(ds[name]).all(("year_index","experiment","configuration"))
        ds[name+"_mask"] = keep.astype("int8")
        ds[name] = ds[name].where(keep)
        ds[name].attrs.update(units="1", season="JAS")
    ds.attrs.update(season="physical July–September", months="7,8,9", rh_hpa=600,
                    omega_exponent=3.3, MDR="10–20 N, 70–17.5 W, inclusive grid centres",
                    aggregation="monthly indices on native grids; equal mean of three months; annual values on common grid; equal grid-cell weights in MDR",
                    mask="fixed annual climatological SST >25 degC in either coupled run; ocean and valid in all four cases and all years")
    series, stats = summarize(ds)
    ds.to_netcdf(HERE/"F08_JAS_annual_gpi.nc",encoding={n:{"zlib":True,"complevel":3} for n in INDICES})
    series.to_csv(HERE/"F08_MDR_annual_gpi.csv",index=False,float_format="%.12g")
    stats.to_csv(HERE/"F08_MDR_response_statistics.csv",index=False,float_format="%.12g")
    print(series.groupby(["configuration","experiment"])[["DGPI","ENGPI"]].mean().to_string())
    print(stats.to_string(index=False))
    print("MDR cells",[(n,int(ds[n+"_mask"].sel(**MDR).sum())) for n in INDICES])


if __name__ == "__main__":
    main()
