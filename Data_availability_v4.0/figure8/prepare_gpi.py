"""Rebuild Figure 8 MDR statistics against the restored Figure 7 reference."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t

HERE = Path(__file__).resolve().parent
FIGURE7_REFERENCE = HERE.parent / "figure7" / "F07_gpi_and_environmental_contributions.nc"
MDR = dict(lon=slice(-70.0, -17.5), lat=slice(10.0, 20.0))
MONTHS = {"Uncoupled": (7, 8, 9), "Coupled": (6, 7, 8)}
TERMS_FILES = {
    "Uncoupled": "F08_uncoupled_JAS_monthly_terms.nc",
    "Coupled": "F08_coupled_JJA_monthly_terms.nc",
}
INDICES = ("dgpi", "engpi")


def load_r2_maps():
    coupled = xr.load_dataset(FIGURE7_REFERENCE)
    uncoupled = xr.load_dataset(HERE / "F08_gpi_experiment_inputs.nc")
    return coupled, uncoupled


def select_coupled_grid(field, grid):
    """Select the original coupled coordinates of the R2 comparison grid."""
    coord_names = {name: name.split("_")[0] for name in field.dims}
    return field.reset_coords(drop=True).rename(coord_names).sel(lat=grid.lat, lon=grid.lon)


def annual_indices(source, grid, configuration):
    if tuple(source.month.values) != MONTHS[configuration] or source.sizes["year_index"] != 30:
        raise ValueError(f"Expected 30 complete R2 seasons for {configuration}")
    if source.rh700.attrs.get("pressure_hPa") != 700:
        raise ValueError("R2 Figure 8 requires 700 hPa relative humidity")
    if not np.all(np.diff(source.model_year.values, axis=1) == 1):
        raise ValueError(f"Expected consecutive integration years for {configuration}")
    d = source.astype("float64")
    with np.errstate(invalid="ignore"):
        dgpi = ((2 + 0.1*d.vs)**-1.7 * (5.5 - 1e5*d.dudy500)**2.3
                * (5 - 20*d.omega500)**3.3 * (5.5 + abs(1e5*d.eta_dgpi))**2.4
                * np.exp(-11.8) - 1)
        engpi = ((1e5 * abs(d.eta_engpi))**1.5 * (d.rh700/50)**3
                 * (d.pi/70)**3 * (1 + 0.1*d.vs_engpi)**-2)
    annual = xr.Dataset({"dgpi": dgpi, "engpi": engpi}).mean("month", skipna=False)
    if configuration == "Coupled":
        result = annual.sel(lat=grid.lat, lon=grid.lon)
    else:
        result = annual.interp(lat=grid.lat, lon=grid.lon, method="linear")
    result["model_year"] = source.model_year
    return result


def check_archived_means(d, name, coupled, uncoupled):
    """Use the original map support and check all four reconstructed climatologies."""
    old_c_ctl = select_coupled_grid(coupled[f"{name}_ctrl"], uncoupled)
    old_c_response = select_coupled_grid(coupled[f"{name}_diff"], uncoupled)
    old_u_response = uncoupled[f"{name}_noncoupled_response"]
    mask = (np.isfinite(old_c_response) & np.isfinite(old_u_response)
            & uncoupled.paper_sst25_ocean_mask.astype(bool))
    if not bool(mask.any()) or not bool(np.isfinite(d).all(("year_index", "experiment", "configuration")).where(mask, True).all()):
        raise ValueError(f"Missing annual values on R2 {name.upper()} map cells")
    references = {
        "Coupled": (old_c_ctl, old_c_ctl.astype("float64") + old_c_response.astype("float64")),
        "Uncoupled": (uncoupled[f"{name}_noncoupled_ctl"], uncoupled[f"{name}_noncoupled_ggw"]),
    }
    for configuration, fields in references.items():
        avgs = d.sel(configuration=configuration).mean("year_index", skipna=False)
        for experiment, reference in zip(("CTL", "GGW"), fields):
            actual = avgs.sel(experiment=experiment).where(mask)
            expected = reference.where(mask)
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0,
                                       err_msg=f"{name.upper()} {configuration} {experiment} vs R2 map")
        response = avgs.sel(experiment="GGW") - avgs.sel(experiment="CTL")
        reference = old_c_response if configuration == "Coupled" else old_u_response
        np.testing.assert_allclose(response.where(mask), reference.where(mask), atol=3e-6, rtol=0,
                                   err_msg=f"{name.upper()} {configuration} response vs R2 map")
        max_error = float(abs(response - reference).where(mask).max())
        print(f"{name.upper()} {configuration}: {int(mask.sum())} mapped cells, "
              f"max archived response difference {max_error:.3g}", flush=True)
    return mask


def welch_contrast(samples, signs):
    """Two-sided t-test and pointwise 95% CI for a contrast of independent means."""
    n = np.array([len(values) for values in samples])
    if not np.all(n == 30):
        raise ValueError("Each integration must provide 30 seasonal means")
    terms = np.array([values.var(ddof=1) for values in samples]) / n * np.square(signs)
    estimate = float(np.dot(signs, [values.mean() for values in samples]))
    se = np.sqrt(terms.sum())
    df = terms.sum()**2 / np.sum(terms**2/(n-1))
    half = t.ppf(0.975, df) * se
    return dict(estimate=estimate, ci_low=estimate-half, ci_high=estimate+half,
                df=df, p_raw=2*t.sf(abs(estimate/se), df))


def summarize(ds):
    inside = ds.sel(**MDR)
    series = xr.Dataset()
    for index in INDICES:
        valid = inside[f"{index}_mask"].astype(bool)
        if not bool(valid.any()):
            raise ValueError(f"No {index.upper()} ocean cells inside the MDR")
        series[index.upper()] = inside[index].where(valid).mean(("lat", "lon"), skipna=True)
    series["model_year"] = ds.model_year
    rows = series.to_dataframe().reset_index()[["configuration", "experiment", "model_year", "DGPI", "ENGPI"]]
    if rows.isna().any().any() or rows.duplicated(["configuration", "experiment", "model_year"]).any():
        raise ValueError("Missing or duplicate model year")
    contrasts = []
    for index in ("DGPI", "ENGPI"):
        groups = {key: part[index].to_numpy()
                  for key, part in rows.groupby(["configuration", "experiment"])}
        ordered = []
        for configuration in MONTHS:
            samples = [groups[configuration, "GGW"], groups[configuration, "CTL"]]
            ordered.extend(samples)
            contrasts.append(dict(index=index, contrast=configuration, **welch_contrast(samples, [1, -1])))
        contrasts.append(dict(index=index, contrast="Coupled minus uncoupled response",
                              **welch_contrast(ordered, [-1, 1, 1, -1])))
    return rows, pd.DataFrame(contrasts)


def main():
    coupled, uncoupled = load_r2_maps()
    groups = []
    for configuration, filename in TERMS_FILES.items():
        with xr.open_dataset(HERE / filename) as source:
            groups.append(annual_indices(source, uncoupled, configuration).load())
    ds = xr.concat(groups, pd.Index(list(MONTHS), name="configuration"), join="exact")
    for index in INDICES:
        mask = check_archived_means(ds[index], index, coupled, uncoupled)
        ds[f"{index}_mask"] = mask.astype("int8")
        ds[index] = ds[index].where(mask)
        ds[index].attrs.update(units="1")
    ds["season_month"] = (("configuration", "season_month_index"),
                          np.asarray(list(MONTHS.values()), dtype="int8"))
    ds.attrs.update(
        rh_hpa=700,
        omega_exponent=3.3,
        MDR="10–20 N, 70–17.5 W, inclusive grid centres",
        coupled_season="Physical June–August; legacy end-stamped July–September selection",
        uncoupled_season="Physical July–September selected from the averaging intervals",
        aggregation="Equal average of the three monthly indices, then equal weights over the R2 MDR ocean cells",
        mask="Common valid ocean cells from the restored Figure 7 and uncoupled maps on the comparison grid",
        coupled_map_reference="../figure7/F07_gpi_and_environmental_contributions.nc",
    )
    series, stats = summarize(ds)
    rows = stats.set_index(["index", "contrast"])
    for index in INDICES:
        region = ds[f"{index}_mask"].sel(**MDR)
        if int(region.sum()) != 129:
            raise ValueError(f"Expected 129 common MDR ocean grid cells for {index.upper()}")
        reference_diff = select_coupled_grid(coupled[f"{index}_diff"], uncoupled).sel(**MDR)
        total = float(reference_diff.where(region).mean())
        if index == "engpi":
            np.testing.assert_allclose(total, float(coupled.engpi_total_diff), atol=1e-7, rtol=0)
        estimate = rows.loc[(index.upper(), "Coupled"), "estimate"]
        np.testing.assert_allclose(estimate, total, atol=1e-7, rtol=0)
    ds.to_netcdf(HERE / "F08_R2_annual_gpi.nc",
                 encoding={name: {"zlib": True, "complevel": 3} for name in INDICES})
    series.to_csv(HERE / "F08_MDR_annual_gpi.csv", index=False, float_format="%.12g")
    stats.to_csv(HERE / "F08_MDR_response_statistics.csv", index=False, float_format="%.12g")
    print(series.groupby(["configuration", "experiment"])[["DGPI", "ENGPI"]].mean().to_string())
    print(stats.to_string(index=False))
    print("MDR cells:", {name: int(ds[f"{name}_mask"].sel(**MDR).sum()) for name in INDICES})


if __name__ == "__main__":
    main()
