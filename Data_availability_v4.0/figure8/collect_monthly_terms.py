"""Assemble native-grid Figure 8 terms from the four simulations' own archives.

Optional upstream step. The two compact output files are supplied with the release.
The monthly component cache contains the original pyPI and horizontal derivatives.
Humidity is read anew from the coordinate-labelled pressure profiles or CAM RELHUM.
"""

import argparse
from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
FIELDS = {"vs": "m s-1", "dudy500": "s-1", "omega500": "Pa s-1", "eta_dgpi": "s-1",
          "pi": "m s-1", "vs_engpi": "m s-1", "eta_engpi": "s-1", "rh600": "%"}
MONTHS = (7, 8, 9)


def read(variable, index):
    return np.ma.asarray(variable[index], dtype=np.float64).filled(np.nan)


def grid_slice(axis, chosen, longitude=False):
    axis = np.asarray(axis)
    if longitude:
        axis = (axis + 180) % 360 - 180
    start = np.flatnonzero(np.isclose(axis, chosen[0], rtol=0, atol=1e-7)).item()
    span = slice(start, start+len(chosen))
    np.testing.assert_allclose(axis[span], chosen, rtol=0, atol=1e-7)
    return span


def hybrid_rh(raw, iy, ix):
    ps = read(raw["PS"], (0, iy, ix))
    a, b = raw["hyam"][:], raw["hybm"][:]
    p = a[:, None, None] * float(raw["P0"][()]) + b[:, None, None] * ps
    # Read just the model levels bracketing 600 and 700 hPa in this domain.
    if not (np.diff(p, axis=0) > 0).all():
        raise ValueError("CAM hybrid pressures must increase from model top to surface")
    ref = {}
    for level in [600, 700]:
        target = level * 100.
        upper = np.sum(p < target, axis=0).clip(1, len(a)-1)
        lo, hi = int(upper.min()-1), int(upper.max()+1)
        rh = read(raw["RELHUM"], (0, slice(lo, hi), iy, ix))
        ix1 = (upper-lo)[None]
        r0 = np.take_along_axis(rh, ix1-1, axis=0)[0]
        r1 = np.take_along_axis(rh, ix1, axis=0)[0]
        p0 = np.take_along_axis(p, (upper-1)[None], axis=0)[0]
        p1 = np.take_along_axis(p, upper[None], axis=0)[0]
        ref[level] = np.where((p[0] <= target) & (target <= p[-1]),
                              r0 + (r1-r0)*(target-p0)/(p1-p0), np.nan)
    return ref


def collect(regime, cache, coupled_engpi, uncoupled_hist, out):
    from collections import Counter
    values = {}
    years_out = []
    source_names = []
    audit = Counter()
    starts = (31, 90) if regime == "coupled" else (1, 1)
    for exp_no, (exp, start) in enumerate(zip(["ctl", "ggw"], starts)):
        case = f"{regime}_{exp}"
        years = np.arange(start, start+30)
        years_out.append(years)
        for j, year in enumerate(years):
            for k, month in enumerate(MONTHS):
                stamp = f"{year:04d}-{month:02d}"
                matches = list(cache.glob(f"{case}_{stamp}_*.nc"))
                if len(matches) != 1:
                    raise ValueError(f"Expected one cache for {case} {stamp}, found {len(matches)}")
                with nc.Dataset(matches[0]) as c:
                    if (c.source_case != case or int(c.source_year) != year or
                            int(c.source_month) != month or c.source_month_basis != "filename"):
                        raise ValueError(f"Source mismatch: {matches[0].name}")
                    la, ln = c["lat"][:], c["lon"][:]
                    if not values:
                        lat, lon = la, ln
                        shape = (2, 30, 3, len(lat), len(lon))
                        values = {name: np.empty(shape, dtype="float32") for name in FIELDS}
                    np.testing.assert_array_equal(la, lat)
                    np.testing.assert_array_equal(ln, lon)
                    for name in FIELDS:
                        if name != "rh600":
                            values[name][exp_no,j,k] = read(c[name], slice(None))
                    if regime == "coupled":
                        sub = ("control", "sensitivity")[exp_no]
                        prefix = ("B2000_f19_g17_Out","B2000_f19_g17_Veg")[exp_no]
                        path = coupled_engpi/sub/f"{prefix}.engpi.{stamp}.nc"
                        with nc.Dataset(path) as d:
                            iy, ix = grid_slice(d["lat"][:],lat), grid_slice(d["lon"][:],lon,True)
                            lev = np.asarray(d["interp_plev"][:])
                            p600 = np.flatnonzero(lev == 60000).item()
                            p700 = np.flatnonzero(lev == 70000).item()
                            rh600 = read(d["RH"], (0, p600, iy, ix))
                            rh700 = read(d["RH"], (0, p700, iy, ix))
                            np.testing.assert_allclose(rh600, read(d["H_700"],(0,iy,ix)), atol=1e-5)
                            for n, original in [("pi","Vpot"),("eta_engpi","eta"),("vs_engpi","Vshear")]:
                                np.testing.assert_allclose(values[n][exp_no,j,k],read(d[original],(0,iy,ix)),rtol=2e-6,atol=1e-9)
                    else:
                        prefix = ("case", "case_surface")[exp_no]
                        path = uncoupled_hist/prefix/"atm"/"hist"/f"{prefix}.cam.h0.{stamp}.nc"
                        if Path(c.source_raw_path).name != path.name:
                            raise ValueError(f"Raw and processed case names differ for {case} {stamp}")
                        with nc.Dataset(path) as d:
                            iy, ix = grid_slice(d["lat"][:],lat), grid_slice(d["lon"][:],lon,True)
                            t=d["time"]
                            mid=nc.num2date(np.mean(d["time_bnds"][0]),t.units,calendar=t.calendar)
                            if (mid.year,mid.month) != (year,month):
                                raise ValueError(f"Incorrect averaging bounds: {path.name}")
                            rh = hybrid_rh(d, iy, ix)
                            rh600, rh700 = rh[600], rh[700]
                    # Independently check time, case, pressure and horizontal alignment.
                    np.testing.assert_allclose(rh700, read(c["rh700"],slice(None)), atol=1e-4, rtol=1e-6)
                    values["rh600"][exp_no,j,k] = rh600
                    source_names.append(path.name)
                    audit[case] += 1
            if j % 10 == 9:
                print(f"{case}: {j+1} seasons", flush=True)
    dims = ("experiment","year_index","month","lat","lon")
    ds = xr.Dataset({n:(dims,a,{"units":FIELDS[n]}) for n,a in values.items()},
                    coords={"experiment":["CTL","GGW"],"year_index":np.arange(1,31),
                            "month":list(MONTHS),"lat":lat,"lon":lon})
    ds["model_year"] = (("experiment","year_index"), np.asarray(years_out,dtype="int16"))
    ds.rh600.attrs.update(pressure_hPa=600, long_name="Relative humidity at 600 hPa")
    ds.attrs.update(configuration=regime, season="July–September, physical CAM averaging intervals",
                    source_months_checked=len(source_names),
                    description="Unsmoothed native-grid monthly components for Figure 8, before any horizontal interpolation.")
    tag = {"coupled":"coupled", "noncoupled":"uncoupled"}[regime]
    dest = out/f"F08_JAS_{tag}_monthly_terms.nc"
    ds.to_netcdf(dest,encoding={n:{"zlib":True,"complevel":3} for n in FIELDS})
    print(dest.name,dict(audit),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--monthly-cache",type=Path,required=True)
    p.add_argument("--coupled-engpi-rh600",type=Path,required=True)
    p.add_argument("--uncoupled-hist-root",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,default=HERE)
    a=p.parse_args()
    out=HERE/a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    for model in ["coupled","noncoupled"]:
        collect(model,HERE/a.monthly_cache,HERE/a.coupled_engpi_rh600,HERE/a.uncoupled_hist_root,out)
