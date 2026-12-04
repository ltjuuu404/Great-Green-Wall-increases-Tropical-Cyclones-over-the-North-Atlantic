"""Collect the monthly fields used by the restored R2 Figure 8."""
import argparse
from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr

from prepare_gpi import HERE, MONTHS, TERMS_FILES

UNITS = {"vs": "m s-1", "dudy500": "s-1", "omega500": "Pa s-1", "eta_dgpi": "s-1",
         "pi": "m s-1", "vs_engpi": "m s-1", "eta_engpi": "s-1", "rh700": "%"}
DGPI_FIELDS = {"vs": "Vs", "dudy500": "dudy_500hPa", "omega500": "omega_500hPa",
               "eta_dgpi": "abs_vort_850hPa"}
ENGPI_FIELDS = {"pi": "Vpot", "vs_engpi": "Vshear", "eta_engpi": "eta"}
YEARS = {"Coupled": (range(31, 61), range(90, 120)), "Uncoupled": (range(1, 31),)*2}


def read(var, index=slice(None)):
    return np.ma.asarray(var[index], dtype="float64").filled(np.nan)


def grid_indices(coordinates, target, longitude=False):
    values = np.asarray(coordinates)
    if longitude:
        values = (values + 180) % 360 - 180
    indices = np.abs(values[:, None] - target[None, :]).argmin(axis=0)
    np.testing.assert_allclose(values[indices], target, atol=1e-7, rtol=0)
    return indices


def end_stamp(source, year, month):
    time = source["time"]
    stamp = nc.num2date(time[0], time.units, getattr(time, "calendar", "standard"))
    if (stamp.year, stamp.month, stamp.day) != (year, month+1, 1):
        raise ValueError(f"Unexpected monthly end stamp in {source.filepath()}: {stamp}")


def coupled_fields(engpi_root, dgpi_root, target, experiment, year, month):
    eng_dir, dg_dir, model, prefix = (
        ("control", "case_control", "B2000_f19_g17_Out", "dgpi_components_"),
        ("sensitivity", "case_surface", "B2000_f19_g17_Veg", "dgpi_components_surface_"),
    )[experiment]
    date = f"{year:04d}-{month:02d}.nc"
    with nc.Dataset(dgpi_root / dg_dir / f"{prefix}{date}") as s:
        end_stamp(s, year, month)
        iy = grid_indices(s["lat"][:], target.lat.values)
        ix = grid_indices(s["lon"][:], target.lon.values, longitude=True)
        fields = {name: read(s[native], (0, iy, ix)) for name, native in DGPI_FIELDS.items()}
    with nc.Dataset(engpi_root / eng_dir / f"{model}.engpi.{date}") as s:
        end_stamp(s, year, month)
        iy = grid_indices(s["lat"][:], target.lat.values)
        ix = grid_indices(s["lon"][:], target.lon.values, longitude=True)
        if float(s["plev"][()]) != 70000:
            raise ValueError(f"Expected the archived RH700 run: {s.filepath()}")
        level = np.flatnonzero(s["interp_plev"][:] == 70000).item()
        fields.update({name: read(s[native], (0, iy, ix)) for name, native in ENGPI_FIELDS.items()})
        fields["rh700"] = read(s["RH"], (0, level, iy, ix))
        np.testing.assert_array_equal(fields["rh700"], read(s["H_700"], (0, iy, ix)))
    return target.lat.values, target.lon.values, fields


def uncoupled_fields(cache, experiment, year, month):
    case = ("noncoupled_ctl", "noncoupled_ggw")[experiment]
    stamp = f"{year:04d}-{month:02d}"
    matches = sorted(cache.glob(f"{case}_{stamp}_*.nc"))
    if len(matches) != 1:
        raise ValueError(f"Expected one original monthly component file for {case} {stamp}")
    with nc.Dataset(matches[0]) as s:
        if (s.source_case != case or int(s.source_year) != year or int(s.source_month) != month
                or s.source_month_basis != "filename" or int(s.rh700_actual_selected_hpa) != 700):
            raise ValueError(f"Unexpected provenance in {matches[0].name}")
        return read(s["lat"]), read(s["lon"]), {name: read(s[name]) for name in UNITS}


def collect(configuration, sources, out):
    data = None
    months = MONTHS[configuration]
    for exp_no, years in enumerate(YEARS[configuration]):
        for i, year in enumerate(years):
            for j, month in enumerate(months):
                if configuration == "Coupled":
                    y, x, fields = coupled_fields(sources.coupled_engpi, sources.coupled_dgpi,
                                                   sources.grid, exp_no, year, month)
                else:
                    y, x, fields = uncoupled_fields(sources.monthly_cache, exp_no, year, month)
                if data is None:
                    lat, lon = y, x
                    shape = (2, 30, 3, len(lat), len(lon))
                    data = {name: np.empty(shape, dtype="float32") for name in UNITS}
                np.testing.assert_array_equal(y, lat)
                np.testing.assert_array_equal(x, lon)
                for name, field in fields.items():
                    data[name][exp_no, i, j] = field
        print(f"{configuration} {('CTL', 'GGW')[exp_no]}: {len(years)} seasons", flush=True)
    dims = ("experiment", "year_index", "month", "lat", "lon")
    terms = xr.Dataset(
        {name: (dims, values, {"units": UNITS[name]}) for name, values in data.items()},
        coords={"experiment": ["CTL", "GGW"], "year_index": np.arange(1, 31),
                "month": list(months), "lat": lat, "lon": lon},
    )
    terms["model_year"] = (("experiment", "year_index"), np.asarray(YEARS[configuration], dtype="int16"))
    terms.rh700.attrs.update(pressure_hPa=700, long_name="relative humidity at 700 hPa")
    terms.attrs.update(
        configuration=configuration,
        month_basis="physical month of the averaging interval",
        spatial_support=("Original coupled grid cells within the map domain" if configuration == "Coupled"
                         else "Original atmosphere-only native grids over the North Atlantic"),
    )
    target = out / TERMS_FILES[configuration]
    terms.to_netcdf(target, encoding={name: {"zlib": True, "complevel": 3} for name in UNITS})
    print(target.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-cache", type=Path, required=True)
    parser.add_argument("--coupled-engpi", type=Path, required=True)
    parser.add_argument("--coupled-dgpi", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    for name in ("monthly_cache", "coupled_engpi", "coupled_dgpi"):
        setattr(args, name, HERE / getattr(args, name))
    out = HERE / args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    with xr.open_dataset(HERE / "F08_gpi_experiment_inputs.nc") as s:
        args.grid = s["paper_sst25_ocean_mask"].load()
    for configuration in MONTHS:
        collect(configuration, args, out)


if __name__ == "__main__":
    main()
