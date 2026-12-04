# Data availability v4.0

Figure source data and Python scripts for Figures 1–11 and S1–S8 of the Great Green Wall study. Version 4.0 revises Figure 8. [Figure manifest](manifest.csv)

## Reproduce Figure 8

From the package directory, install the dependencies with `python -m pip install -r requirements.txt` and run `python figure8/figure8.py`. The script resolves its inputs relative to its own location and writes Figures F08.pdf, F08.svg, F08.png and F08.jpg to `figure8/outputs/`. The maps use the bundled Natural Earth files. [Offline basemaps](map_data/)

To rebuild the annual fields, regional means and t-test statistics from the supplied monthly terms, run `python figure8/prepare_gpi.py` before plotting. The source files contain both model configurations’ monthly physical inputs on their respective native grids. The optional `figure8/collect_monthly_terms.py` assembles these inputs from the study’s larger CAM and component archives.

| Figure 8 input | Contents |
| --- | --- |
| [Coupled monthly terms](figure8/F08_JAS_coupled_monthly_terms.nc) and [uncoupled monthly terms](figure8/F08_JAS_uncoupled_monthly_terms.nc) | Native-grid July, August and September fields for 30 years of each CTL and GGW integration, including 600 hPa relative humidity, potential intensity, 200–850 hPa shear, 500 hPa zonal-wind gradient and pressure velocity, and 850 hPa absolute vorticity. |
| [Ocean mask](figure8/F08_ocean_mask.nc) | Ocean grid cells where annual climatological SST exceeds 25 °C in either coupled integration. |
| [Annual GPI fields](figure8/F08_JAS_annual_gpi.nc) | Annual JAS DGPI and ENGPI on the common comparison grid, original integration years and masks. These fields supply the six maps. |
| [MDR annual series](figure8/F08_MDR_annual_gpi.csv) | Arithmetic means across the 129 common ocean cells in 10–20°N, 70–17.5°W. Each row is one integration year and supplies one point per index in panel (g). |
| [Response statistics](figure8/F08_MDR_response_statistics.csv) | GGW minus CTL in each configuration, the difference between the two responses, 95% confidence intervals, and raw two-sided t-test p values. |

Both indices are evaluated for each physical calendar month before the three monthly indices are averaged. For DGPI, the power on the 500 hPa pressure-velocity term is 3.3. The violins show the distribution of 30 annual JAS MDR means per integration. Colored dots represent model years and white circles mark integration means. Short brackets compare GGW and CTL within each configuration using two-sided Welch t-tests. Long brackets report the raw two-sided p values for the difference between the two GGW responses using Welch–Satterthwaite degrees of freedom. The tests use model years as independent samples. OWZ tracking was performed for the coupled runs. Figure 8 quantifies the environments of the two configurations using GPI.

## Figure 7 provenance

Figure 7 retains its R2 source data. A numerical reconstruction against monthly source fields identifies 600 hPa relative humidity and an exponent of 3.3 for the DGPI vertical-motion term. The historical time-coordinate filter selects the physical months June–August on the end-stamped monthly files. Figure 8 uses the same index definitions with physical July–September in all panels. In the archived Fig. 7(f), the Total bar (0.17243) equals the response averaged over all 421 valid map cells. For the same historical response the mean over the 129 MDR cells is 0.41101. Fig. 8(g) uses only the MDR for both indices. [Figure 7 inputs](figure7/F07_gpi_and_environmental_contributions.nc)

The remaining figures use their v3.5 source files. Figure S4 uses the 850/200 hPa wind panels, Figure S7(b) gives basin-wide AEW frequency, and Figure S8 shows the dust aerosol optical depth response.
