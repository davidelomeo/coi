# COI: Cyanobacteria Occurrence Index

`coi` computes the **Cyanobacteria Occurrence Index (COI)** from satellite water reflectance.

Each pixel's spectrum is compared with a library of 25 reference Optical Water Types (OWTs) for inland waters. This gives one membership score (Sowt) per OWT. The scores are combined into a weighted sum (Wsum), and Wsum is rescaled to a 0–1 index (COI). By default, the package uses the extended 25-OWT library and the OWT weights from [Lomeo *et al.* (2025)](https://doi.org/10.1016/j.isprsjprs.2025.03.006).

Supported sensors: **OLCI**, **MERIS** and **MODIS**. You can also give your own list of bands.

You can use `coi` from the command line on netCDF files, or from Python on xarray, NumPy or pandas data. It processes pixels in blocks, so memory use stays low on large scenes. It also works with lazy, dask-backed data.

> [!IMPORTANT]
> The COI was developed with OLCI (Sentinel-3A/B) reflectance from the ESA Lake_cci v3 lake colour product, which is atmospherically corrected with **Polymer v4.17b**. The OWT library, the weights and the default Wsum range all come from that data. Reflectance from another atmospheric correction (or another sensor) may bias the COI, so use it with care.

**Contents:** [Method](#method) · [Results from the paper](#results-from-the-paper) · [Installation](#installation) · [Input data](#input-data) · [Output](#output) · [Command line](#command-line) · [Python](#python) · [Custom weights and reference files](#custom-weights-and-reference-files) · [Upgrading](#upgrading) · [Tests](#tests) · [Citation](#citation)

---

## Method

![Flowchart of the COI workflow: OLCI spectra from the ESA Lake_cci v3 product (Polymer v4.17b) are classified into optical water types; OWTs associated with cyanobacteria are split into sub-types to build a 25-OWT library; OWT membership scores are combined into a weighted sum (Wsum), which is rescaled into the COI.](docs/figures/coi_workflow.png)

*How the OWT library, the OWT weights and the COI were derived. Figure from [Lomeo et al. (2025)](https://doi.org/10.1016/j.isprsjprs.2025.03.006), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The package ships the resulting 25-OWT library and weights, and applies the last two steps of the workflow. For each valid pixel, it does the following:

1. **Standardise.** Divide the pixel spectrum, and each reference OWT spectrum, by its area (trapezoidal integral over wavelength).
2. **Score.** Compute the spectral angle θ between the pixel and each OWT. The membership score is Sowt = 1 − θ/π, so 1 means an identical shape.
3. **Fractionality.** Compute each OWT's share of the total score: Pᵢ = Sowtᵢ^exp / Σⱼ Sowtⱼ^exp. The paper uses exp = 1, which is the default.
4. **Weighted sum.** Wsum = Σᵢ Sowtᵢ · wᵢ · Pᵢ, where wᵢ is the weight of OWT *i*.
5. **Index.** COI = (Wsum − min_wsum) / (max_wsum − min_wsum), clipped to [0, 1].

The range is fixed: it is not taken from the Wsum values in your data, so COI values can be compared between scenes and dates. Wsum values outside the range give a COI of 0 or 1. The default range (`min_wsum = 223`, `max_wsum = 321`) was derived for OLCI. To use other boundaries, for example for other sensors or band sets, set `min_wsum` and `max_wsum` in Python, or `--min-wsum` and `--max-wsum` on the command line.

### Local COI

On request (`local_coi=True`, or `--local-coi` on the command line), the output also has `coi_local`, which takes its two boundaries from your data:

COI_local = (Wsum − smallest Wsum) / (largest Wsum − smallest Wsum)

`coi` is still returned, with the fixed range, so you get both. The output also has `wsum_local`, the Wsum that `coi_local` is computed from. Wsum does not depend on the boundaries, so `wsum_local` holds the same values as `wsum`. The two boundaries used are saved as `wsum_local_min` and `wsum_local_max` (in a Dataset or netCDF file; for NumPy and pandas input they are the smallest and largest value of `wsum_local`).

- **It is relative to the data of one run:** the whole array or file you pass in. The pixel with the smallest Wsum is 0 and the one with the largest is 1, so values from different scenes, dates or files are **not** comparable. To share boundaries, combine the data first and run it once.
- **Only pixels with a result count.** Pixels that are NaN or outside `valid_mask` are left out. A single poor-quality spectrum can otherwise set a boundary, so filter by quality: `valid_mask` in Python, `--valid-where` on the command line.
- If there are not two different Wsum values (for example a single spectrum), `coi_local` is NaN.

## Results from the paper

![Histograms of COI, with the matching Wsum on the top axis, for oligotrophic, mesotrophic, eutrophic and hyper-eutrophic waters. Higher trophic states shift towards higher COI values.](docs/figures/coi_trophic_state_histogram.webp)

*Distribution of COI (bottom axis) and the matching Wsum (top axis) by trophic state. Figure from [Lomeo et al. (2025)](https://doi.org/10.1016/j.isprsjprs.2025.03.006), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Maps of Winam Gulf (23 March 2018) and Lake Erie (25 July 2019) comparing three algorithms from the literature (Maximum Peak Height, Mixture Density Network and Simis07, in mg m⁻³) with the COI (0 to 1).](docs/figures/coi_algorithm_comparison.webp)

*COI compared with three algorithms from the literature (Maximum Peak Height, Mixture Density Network and Simis07) in Winam Gulf on 23 March 2018 and Lake Erie on 25 July 2019. Figure from [Lomeo et al. (2025)](https://doi.org/10.1016/j.isprsjprs.2025.03.006), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

## Installation

`coi` needs Python 3.11 or newer. It installs numpy, pandas, xarray and netCDF4.

### pip

```bash
pip install "git+https://github.com/davidelomeo/coi.git"
```

To install with dask support (lazy and parallel processing of large files):

```bash
pip install "coi[dask] @ git+https://github.com/davidelomeo/coi.git"
```

### uv

To install into the current environment:

```bash
uv pip install "git+https://github.com/davidelomeo/coi.git"
```

To add it as a dependency of a uv project:

```bash
uv add "git+https://github.com/davidelomeo/coi.git"
```

### conda / mamba

Install the dependencies from conda-forge, then install `coi` itself with pip into the same environment:

```bash
conda create -n coi -c conda-forge python=3.12 numpy pandas xarray netcdf4 dask pip
```

```bash
conda activate coi
```

```bash
pip install "git+https://github.com/davidelomeo/coi.git"
```

### From a local clone (for development)

```bash
git clone https://github.com/davidelomeo/coi.git
```

```bash
cd coi && pip install -e ".[test]"
```

To check the installation:

```bash
coi --version
```

---

## Input data

`coi` reads reflectance at the sensor's bands in either of two layouts:

1. **One variable per band** in an `xarray.Dataset` or netCDF file, named `Rw<wavelength>`, for example `Rw443`. Names with a `_mean` suffix, such as `Rw443_mean`, are also accepted.
2. **One array with a wavelength dimension**, such as the output of [satconv](https://github.com/davidelomeo/satconv): a netCDF variable, an `xarray.DataArray`, a NumPy array (wavelength on the last axis) or a pandas DataFrame (one row per observation, columns named `443` or `Rw443`).

In the second layout, each band uses the input wavelength closest to it, which must be within 1.5 nm (so a 682 nm band centre serves as `Rw681`). Other wavelengths are ignored. The input is expected to be **band reflectance**: convolve hyperspectral spectra to the sensor's bands first. Input with more than 30 wavelengths, no more than 10 nm apart, is treated as hyperspectral and gives a warning (or, if bands are missing, an error that says so).

In both layouts:

- The data can have any number of dimensions (e.g. `(y, x)`, `(time, lat, lon)`). Band variables must all have the same ones.
- The input can be on any scale, for example `Rw` or `Rrs`. Each spectrum is standardised by its area before it is compared with the reference spectra, so a constant scale factor does not change the result.
- A pixel is returned as NaN if any of its bands is NaN or infinite, or if it falls outside the optional `valid_mask`.

### Sensors and bands

| Sensor | Bands used |
|---|---|
| `OLCI` | Rw412, Rw443, Rw490, Rw510, Rw560, Rw620, Rw665, Rw674, Rw681, Rw709, Rw754, Rw779 |
| `MERIS` | Same as OLCI, without Rw674 |
| `MODIS` | Rw412, Rw443, Rw488, Rw555, Rw667, Rw678, Rw748 |

The reference OWT library is defined on the 12 OLCI bands. For MODIS, each band is compared with the nearest OLCI reference band:

| MODIS | Rw412 | Rw443 | Rw488 | Rw555 | Rw667 | Rw678 | Rw748 |
|---|---|---|---|---|---|---|---|
| Reference (OLCI) | Rw412 | Rw443 | Rw490 | Rw560 | Rw665 | Rw681 | Rw754 |

Sensor names are case-insensitive. With **custom bands** (`bands=[...]` or `-b`), every band must be a row of the reference OWT table. For the default library, that means a subset of the 12 OLCI bands above.

---

## Output

From the command line, `COI` and a DataArray, the output is an `xarray.Dataset` with the input's coordinates and these variables (NumPy and pandas input return the same values as [arrays or columns](#numpy-and-pandas)):

| Variable | Description |
|---|---|
| `wsum` | Weighted sum of the OWT membership scores (Wsum) |
| `coi` | Cyanobacteria Occurrence Index, between 0 and 1 |
| `wsum_local` | Wsum that `coi_local` is computed from, the same values as `wsum` (only with `local_coi` / `--local-coi`) |
| `coi_local` | COI between the smallest and largest Wsum of the data, see [Local COI](#local-coi) (only with `local_coi` / `--local-coi`) |
| `wsum_local_min`, `wsum_local_max` | The two boundaries of `coi_local`, one value each (only with `local_coi` / `--local-coi`) |
| `top1_owt`, `top2_owt`, `top3_owt` | Names of the three OWTs with the highest membership scores (Sowt), from highest to lowest, for example `6.2` (only with `return_top3` / `--return-top3`) |
| `top1_sowt`, `top2_sowt`, `top3_sowt` | Membership scores of `top1_owt`, `top2_owt` and `top3_owt`, between 0 and 1 (only with `return_top3` / `--return-top3`) |
| `sowt_<OWT>` | Membership score of each OWT, between 0 and 1 (only with `return_all` / `--return-all` / `return_scores`) |
| `Rw*` | The input bands (only with `return_all` / `--return-all`) |

Pixels without a result (see [Input data](#input-data)) are NaN in the numeric variables and empty text (`''`) in the `top*_owt` variables. In netCDF files, the OWT names are stored as compact character arrays, and xarray reads them back as text.

`return_top3` and `return_all` are independent: give both to get the three most similar OWTs and every score.

---

## Command line

```bash
coi -i input.nc -o output.nc -s OLCI
```

The input file can have either [layout](#input-data). To go from hyperspectral spectra to COI in two steps:

```bash
satconv -i spectra.nc -o olci.nc -s OLCI_S3A -v rrs --range 412 779
```

```bash
coi -i olci.nc -o coi.nc -s OLCI --valid-where rrs_QC=1 --keep rrs_QC latitude longitude
```

| Option | Description | Default |
|---|---|---|
| `-i`, `--input` | Input netCDF file | required |
| `-o`, `--output` | Output netCDF file (folders are created if needed) | required |
| `-s`, `--sensor` | `OLCI`, `MERIS` or `MODIS` | one of `-s` / `-b` |
| `-b`, `--bands` | Comma-separated custom bands, e.g. `"Rw443,Rw490,Rw560"` | one of `-s` / `-b` |
| `-v`, `--variable` | Variable with a wavelength dimension to read the bands from | found automatically if there are no band variables (`Rw443`, …) |
| `--dim` | Name of its wavelength dimension | recognised by its name |
| `--valid-where` | Only compute pixels where an input variable has a given value: `NAME=VALUE`, or `NAME=VALUE,VALUE` for any of several. Other pixels are NaN. Repeat it to require several conditions | every pixel |
| `--keep` | Input variables to copy into the output, with their coordinates, e.g. `rrs_QC latitude` | none |
| `--weights-file` | JSON file with custom OWT weights | packaged weights |
| `--owt-file` | CSV file with custom reference OWT spectra | packaged library |
| `--min-wsum` | Wsum mapped to COI = 0 | 223.0 |
| `--max-wsum` | Wsum mapped to COI = 1 | 321.0 |
| `--exp` | Exponent of the fractionality term | 1.0 |
| `--return-all` | Also write the input bands and every `sowt_*` score | off |
| `--local-coi` | Also write [`coi_local`](#local-coi), with the boundaries taken from the input file, plus `wsum_local`, `wsum_local_min` and `wsum_local_max` | off |
| `--return-top3` | Also write the three OWTs with the highest membership scores, `top1_owt` to `top3_owt`, and their scores, `top1_sowt` to `top3_sowt` | off |
| `--version` | Print the version and exit | |

More examples:

```bash
# MODIS with a different Wsum range
coi -i input.nc -o output.nc -s MODIS --min-wsum 200 --max-wsum 300

# Custom bands
coi -i input.nc -o output.nc -b Rw443,Rw490,Rw560,Rw665,Rw681

# Custom weights and reference OWT library
coi -i input.nc -o output.nc -s OLCI --weights-file weights.json --owt-file reference_owt.csv

# Also keep the input bands and the OWT scores
coi -i input.nc -o output.nc -s MERIS --return-all

# Also write the three most similar OWTs and their scores
coi -i input.nc -o output.nc -s OLCI --return-top3

# Add the local COI, with the boundaries taken from the good-quality pixels of this file
coi -i input.nc -o output.nc -s OLCI --local-coi --valid-where rrs_QC=1
```

The wavelengths of a spectral variable can be given by a coordinate or data variable called `wavelength`, or by the dimension itself.

Coordinates and `--keep` variables are copied with their stored types and values. Compound and variable-length numeric types cannot be copied. Only the root group of a netCDF-4 file is read.

The output variables are compressed (zlib, level 5), and the file has `processing_date` (UTC) and `history` attributes. The command never overwrites its input file, and an existing output file is only replaced once the new one has been written completely. On a problem with the input, the options or the files, it logs the error and exits with status 1. `python -m coi` runs the same command.

---

## Python

There are two entry points, one per [input layout](#input-data): `COI` for a Dataset with one variable per band, and `compute_coi` for an array with wavelengths.

### One variable per band: `COI`

```python
import xarray as xr
from coi import COI

ds = xr.open_dataset("input.nc")

result = COI(
    ds=ds,
    sensor="OLCI",
).process_spectral_data()

result.to_netcdf("output.nc")
```

`result` is an `xarray.Dataset` with `wsum` and `coi` (see [Output](#output)). For a table with one row per pixel, use `result.to_dataframe()`.

### Options

```python
import json
import pandas as pd
from coi import COI

with open("weights.json") as f:
    weights = json.load(f)
reference = pd.read_csv("reference_owt.csv", index_col=0)  # band names as the index

result = COI(
    ds,
    sensor="OLCI",             # or bands=["Rw443", "Rw490", ...] (give one, not both)
    w_owt=weights,             # default: packaged weights
    reference_owt=reference,   # default: packaged 25-OWT library
    min_wsum=223.0,            # Wsum mapped to COI = 0
    max_wsum=321.0,            # Wsum mapped to COI = 1
    exp=1.0,                   # exponent of the fractionality term
    valid_mask=ds["Rw443"] > 0,  # optional boolean DataArray; False -> NaN
    return_all=True,           # also return the input Rw* bands and every sowt_* score
    local_coi=True,            # also return coi_local (boundaries from this data) and wsum_local
    return_top3=True,          # also return top1_owt to top3_owt and top1_sowt to top3_sowt
).process_spectral_data()
```

With `return_all=True`, the result also contains every `Rw*` variable of the input and one `sowt_<OWT>` variable per reference OWT (for example `sowt_1.2`). Each `sowt_*` score is between 0 and 1, and 1 means the spectrum has exactly the shape of that OWT.

With `return_top3=True`, the result also contains the names of the three OWTs with the highest scores, `top1_owt`, `top2_owt` and `top3_owt`, and those scores, `top1_sowt`, `top2_sowt` and `top3_sowt`. With fewer than three OWTs in the reference library, there is one of each per OWT.

`min_wsum` and `max_wsum` set the Wsum values that map to COI = 0 and COI = 1. They are fixed boundaries, not taken from your data (see [Method](#method)). With `local_coi=True` you also get the [local COI](#local-coi), which these two options do not affect.

### An array with wavelengths: `compute_coi`

An `xarray.DataArray` gives the same Dataset as `COI`. Here with [satconv](https://github.com/davidelomeo/satconv):

```python
import xarray as xr
from coi import compute_coi
from convolution import convolve

ds = xr.open_dataset("spectra.nc")

olci = convolve(
    ds["rrs"],
    sensor="OLCI_S3A",
)

result = compute_coi(
    olci,
    sensor="OLCI",
)
```

`compute_coi` takes the same `sensor`, `bands`, `w_owt`, `reference_owt`, `min_wsum`, `max_wsum`, `exp`, `valid_mask`, `local_coi` and `return_top3` options as `COI`, plus:

| Option | Description | Default |
|---|---|---|
| `wavelengths` | Wavelengths (nm) of the input; required for NumPy | read from the coordinate or column names |
| `dim` | Wavelength dimension of a DataArray | recognised by its name |
| `return_scores` | Also return every OWT membership score | `False` |
| `tolerance` | Largest distance (nm) between a band and the input wavelength used for it | 1.5 |

### NumPy and pandas

NumPy input has wavelength on the **last** axis, and returns arrays with the other axes:

```python
from coi import compute_coi

result = compute_coi(
    values,               # (..., n_wavelengths)
    wavelengths=centres,  # nm
    sensor="OLCI",
)

result.coi            # (...)
result.wsum           # (...)
result.scores         # (..., n_owt) with return_scores=True, otherwise None
result.coi_local      # (...) with local_coi=True, otherwise None
result.wsum_local     # (...) with local_coi=True, otherwise None
result.top_owt        # (..., 3) with return_top3=True, otherwise None: OWT names, '' where there is no result
result.top_sowt       # (..., 3) with return_top3=True, otherwise None: their scores, NaN where there is no result
```

`result.top_owt[..., 0]` is `top1_owt`, `result.top_owt[..., 1]` is `top2_owt`, and so on.

A DataFrame with one row per observation and one column per wavelength returns a DataFrame with the same index, and the columns `wsum` and `coi`, plus `wsum_local` and `coi_local` with `local_coi=True`, one `sowt_*` column per OWT with `return_scores=True`, and `top1_owt` to `top3_owt` and `top1_sowt` to `top3_sowt` with `return_top3=True`:

```python
table = compute_coi(
    frame,
    sensor="OLCI",
)
```

### Large files (dask)

If `dask` is installed, open the file in chunks. The calculation then stays lazy and runs chunk by chunk, in parallel, when the result is written or computed:

```python
ds = xr.open_dataset("big_scene.nc", chunks={"y": 2048, "x": 2048})

result = COI(
    ds=ds,
    sensor="OLCI",
).process_spectral_data()      # lazy, nothing computed yet

result.to_netcdf("output.nc")  # computed here
```

`compute_coi` is lazy in the same way for a dask-backed DataArray.

### Reference OWT library

`load_reference_owt` returns the library that `coi` compares each spectrum with:

```python
from coi import load_reference_owt

reference = load_reference_owt()  # pandas.DataFrame, 12 OLCI bands x 25 OWTs

reference["OWT_6.2"]              # spectrum of one water type
```

The index (`wl`) holds the band names, `Rw412` to `Rw779`, and each `OWT_<name>` column is the standardised mean spectrum of one water type. The `<name>` is what `top*_owt` and `sowt_<name>` refer to. To use the wavelengths as numbers, for example to plot the spectra:

```python
wavelengths = reference.index.str.removeprefix("Rw").astype(int)

reference.set_axis(wavelengths).plot()  # needs matplotlib
```

Each call returns a new table. You can change it, for example keep only some water types, and pass it back as `reference_owt`:

```python
result = compute_coi(
    olci,
    sensor="OLCI",
    reference_owt=reference[["OWT_2", "OWT_3", "OWT_6.2"]],
)
```

Removing water types changes Wsum, so the default Wsum range no longer applies as derived.

### Lower-level functions

The two steps of the method are also available on their own:

```python
from coi import compute_spectral_angle, calculate_wsum_and_coi

# spectra: numpy array of shape (n_pixels, n_bands), in the order of `bands`
scores = compute_spectral_angle(spectra, bands, reference_owt)  # (n_pixels, n_owt), 1 - angle/pi

# ds_scores: Dataset with one 'sowt_<OWT>' variable per OWT
ds_scores = calculate_wsum_and_coi(ds_scores, w_owt, min_wsum=223.0, max_wsum=321.0, exp=1.0)
```

---

## Custom weights and reference files

**Reference OWT library (CSV).** The packaged library can be [loaded in Python](#reference-owt-library), and `load_reference_owt().to_csv("reference_owt.csv")` saves a copy to edit. The first column holds the band names (`Rw412`, `Rw443`, …) and there is one column per OWT, named `OWT_<name>`:

```text
wl,OWT_1.2,OWT_4.2,...,OWT_13
Rw412,0.0691,0.0365,...,0.3710
Rw443,0.0415,0.0542,...,0.3147
...
```

**Weights (JSON).** There is one entry per OWT, keyed `sowt_<name>`. The names must match the `OWT_<name>` columns of the reference library:

```json
{"sowt_1.2": 1000, "sowt_4.2": 0, "sowt_6.2": 100, "...": "...", "sowt_13": 0}
```

The packaged files are in [`coi/core_files/`](coi/core_files): `OWT_inland_mean_standardised_extended.csv` and `w_owt.json`.

---

## Upgrading

### From 0.4

- The names of the most similar OWTs are only returned on request. `return_top3=True` (`--return-top3`) gives `top1_owt` to `top3_owt`, which replace `dominant_owt_1` to `dominant_owt_3`, and their scores, `top1_sowt` to `top3_sowt`. Without it, the output is `wsum` and `coi`, plus what other options add.
- `CoiArrays.dominant_owt` is now `top_owt`, with the scores in `top_sowt`. Both are None without `return_top3=True`. The fields are now `wsum`, `coi`, `scores`, `coi_local`, `wsum_local`, `top_owt` and `top_sowt`.
- `wsum`, `coi` and the other outputs are unchanged.

### From 0.3

- Python 3.11+ and NumPy 2 are required.
- `COI` and the command line give the same results as before, now always computed in double precision (also for `float32` input).
- `processing_date` is now in UTC, and the command line adds a `history` attribute.
- The command line shows a full traceback for unexpected errors, instead of only a log message.
- New: `compute_coi`, the [local COI](#local-coi), `load_reference_owt`, and the `--variable`, `--dim`, `--keep` and `--valid-where` options.

---

## Tests

```bash
pip install -e ".[test]"
```

```bash
pytest
```

GitHub Actions runs the tests on Python 3.11 and 3.14, and lints with `ruff check`.

---

## Citation

If you use this package, please cite the paper that describes the method:

> Lomeo, D., Simis, S. G. H., Liu, X., Selmes, N., Warren, M. A., Jungblut, A. D., & Tebbs, E. J. (2025). A novel cyanobacteria occurrence index derived from optical water types in a tropical lake. *ISPRS Journal of Photogrammetry and Remote Sensing*, 223, 58–77. https://doi.org/10.1016/j.isprsjprs.2025.03.006

```bibtex
@article{lomeo2025coi,
  title   = {A novel cyanobacteria occurrence index derived from optical water types in a tropical lake},
  author  = {Lomeo, Davide and Simis, Stefan G. H. and Liu, Xiaohan and Selmes, Nick and Warren, Mark A. and Jungblut, Anne D. and Tebbs, Emma J.},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {223},
  pages   = {58--77},
  year    = {2025},
  doi     = {10.1016/j.isprsjprs.2025.03.006}
}
```

## License

The code is released under the MIT license. See [LICENSE](LICENSE).

The figures in [`docs/figures/`](docs/figures) are from Lomeo *et al.* (2025) and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
