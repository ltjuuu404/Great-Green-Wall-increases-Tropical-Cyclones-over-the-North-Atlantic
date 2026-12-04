# Data availability v4.0

Figure source data and Python scripts for Figures 1–11 and S1–S8 of the Great Green Wall study. Version 4.0 reproduces the six R2 Figure 8 maps and adds annual MDR violin plots. [Figure manifest](manifest.csv)

## Reproduce Figure 8

From the package directory, install the dependencies with `python -m pip install -r requirements.txt` and run `python figure8/figure8.py`. The script resolves its inputs relative to its own location and writes Figures F08.pdf, F08.svg, F08.png and F08.jpg to `figure8/outputs/`. The maps use the bundled Natural Earth files. [Offline basemaps](map_data/)

To rebuild the annual fields, regional means and t-test statistics for panel (g), run `python figure8/prepare_gpi.py` before plotting. It checks the reconstructed means against the archived map fields. The optional `figure8/collect_monthly_terms.py` assembles the monthly terms from the study’s component archives.

| Figure 8 input | Contents |
| --- | --- |
| [Coupled R2 maps](figure8/F08_coupled_gpi_reference.nc) and [uncoupled R2 maps and mask](figure8/F08_gpi_experiment_inputs.nc) | Original data for panels (a–f). The last map row subtracts the uncoupled responses from the coupled responses at overlapping coordinates. |
| [Coupled monthly terms](figure8/F08_coupled_JJA_monthly_terms.nc) and [uncoupled monthly terms](figure8/F08_uncoupled_JAS_monthly_terms.nc) | June–August for each coupled run and July–September for each uncoupled run. Inputs include RH at 700 hPa, potential intensity, 200–850 hPa shear, the 500 hPa zonal-wind gradient and pressure velocity, and 850 hPa absolute vorticity. |
| [Annual GPI fields](figure8/F08_R2_annual_gpi.nc) | DGPI and ENGPI on the comparison grid, with the model years, the physical months for each configuration, and the original shared ocean masks. |
| [MDR annual series](figure8/F08_MDR_annual_gpi.csv) | Arithmetic means across the 129 common ocean cells in 10–20°N, 70–17.5°W. Each row is one integration year and supplies one point per index in panel (g). |
| [Response statistics](figure8/F08_MDR_response_statistics.csv) | GGW minus CTL in each configuration, the difference between the two responses, 95% confidence intervals, and raw two-sided t-test p values. |

Both indices are evaluated each month before averaging the three months used in the corresponding maps. The original coupled selection used July–September end stamps, representing physical June–August. The uncoupled maps use physical July–September. For DGPI, the power on the 500 hPa pressure-velocity term is 3.3. Each violin shows 30 seasonal MDR means from one run. Colored dots represent model years and white circles mark integration means. Short brackets compare GGW and CTL within a configuration using two-sided Welch t-tests. Long brackets show raw two-sided p values for the difference between the coupled June–August and uncoupled July–September responses using Welch–Satterthwaite degrees of freedom. The tests treat model years as independent samples. OWZ tracking was performed for the coupled runs. Figure 8 quantifies the environments of the two configurations using GPI.

## Figure 7 provenance

Figure 7 retains its R2 source data. A numerical reconstruction against monthly source fields identifies 600 hPa relative humidity and an exponent of 3.3 for the DGPI vertical-motion term. The historical time-coordinate filter selects the physical months June–August on the end-stamped monthly files. The R2 Figure 8 ENGPI uses 700 hPa relative humidity. In the archived Fig. 7(f), the Total bar (0.17243) equals the response averaged over all 421 valid map cells. For that field the mean over the 129 MDR cells is 0.41101. Fig. 8(g) uses the MDR for both indices. [Figure 7 inputs](figure7/F07_gpi_and_environmental_contributions.nc)

The remaining figures use their v3.5 source files. Figure S4 uses the 850/200 hPa wind panels, Figure S7(b) gives basin-wide AEW frequency, and Figure S8 shows the dust aerosol optical depth response.
