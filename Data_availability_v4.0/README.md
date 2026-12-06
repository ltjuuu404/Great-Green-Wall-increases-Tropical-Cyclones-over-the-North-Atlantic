# Data availability v4.0

Figure source data and Python scripts for Figures 1–11 and S1–S8 of the Great Green Wall study. [Figure manifest](manifest.csv)

## Figure 7

The Figure 7 data and original plotting implementation correspond to the November 8 review folder’s reference manuscript (GGW-NATC_1103_tracked.docx). Run `python figure7/figure7.py` from the package directory. The script finds the NetCDF and basemaps relative to its own path. It writes `figure7/outputs/figure7.svg`.

The two Total bars are MDR means across 129 valid ocean grid cells in 10–20°N, 70–17.5°W. Raw monthly fields reproduce the archived coupled maps using 700 hPa relative humidity for ENGPI and a DGPI pressure-velocity exponent of 3.3. The historical July–September end timestamps represent physical June–August averaging intervals. [Figure 7 data](figure7/F07_gpi_and_environmental_contributions.nc)

## Figure 8

From the package directory, install the dependencies with `python -m pip install -r requirements.txt` and run `python figure8/figure8.py`. It reads the coupled maps from the same Figure 7 NetCDF and saves F08.pdf, F08.svg, F08.png and F08.jpg in `figure8/outputs/`. [Offline basemaps](map_data/)

To rebuild the annual fields and response statistics, run `python figure8/prepare_gpi.py`. It verifies the reconstructed climatologies against their map fields and checks that the coupled DGPI and ENGPI means match the restored Figure 7 totals. The optional `figure8/collect_monthly_terms.py` assembles the monthly terms from the simulation component archives.

| Figure 8 input | Contents |
| --- | --- |
| [Coupled maps](figure7/F07_gpi_and_environmental_contributions.nc) and [uncoupled maps and mask](figure8/F08_gpi_experiment_inputs.nc) | Archived map fields for panels (a–f). The last map row subtracts the uncoupled response from the coupled response on the common grid. |
| [Coupled monthly terms](figure8/F08_coupled_JJA_monthly_terms.nc) and [uncoupled monthly terms](figure8/F08_uncoupled_JAS_monthly_terms.nc) | Physical June–August for the coupled runs and July–September for the uncoupled runs. |
| [Annual GPI fields](figure8/F08_R2_annual_gpi.nc) | DGPI and ENGPI for each model year, with the physical months and ocean masks. |
| [MDR annual series](figure8/F08_MDR_annual_gpi.csv) | DGPI and ENGPI means across the same 129 valid ocean grid cells for each model year. |
| [Response statistics](figure8/F08_MDR_response_statistics.csv) | GGW minus CTL for each configuration, the difference between the two responses, 95% confidence intervals and unadjusted two-sided Welch t-test p values. |

Panel (g) shows GGW minus CTL for DGPI and ENGPI within the MDR, using 30 annual means per run. The error bars show 95% confidence intervals. Each bracket compares the coupled and uncoupled GGW responses. ENGPI uses 700 hPa relative humidity in all four experiments.

The remaining figures use their v3.5 source files. Figure S4 uses the 850/200 hPa wind panels, Figure S7(b) gives basin-wide AEW frequency, and Figure S8 shows the dust aerosol optical depth response.
