# SHARP

**Single-cell H&E alignment with RNA profiles.** SHARP registers the
hematoxylin channel of a post-assay H&E section onto the nuclear stain of an
imaging-based spatial transcriptomics run from the same section (Bruker CosMx
or 10x Genomics Xenium), automatically and without landmarks. It then assigns
each H&E-detected nucleus to the profiled cell whose segmentation contains it,
and reports the quality of both steps.

The step-by-step method, acceptance criteria and troubleshooting are in the
accompanying STAR Protocols article. This README covers installation and the
package itself.

> The distribution is named **`sharp-registration`**; the import is
> `import sharp`. An unrelated package holds the name `sharp` on PyPI, so
> `pip install sharp` installs the wrong thing.

## Install

Python 3.10 or later (tested on 3.10 to 3.13; the protocol uses 3.11), in its
own conda environment:

```bash
conda create -n sharp python=3.11
conda activate sharp
git clone https://github.com/dulailab/SHARP.git
cd SHARP
git checkout v1.0.0
pip install .
```

Or, from the clone, `conda env create -f environment.yml` does the same with
Parquet support included.

Confirm the install, including the registration backend (`antspyx` 0.6.3 or
later, installed as a dependency):

```bash
python -c "import sharp; print(sharp.__version__)"
python -c "import ants; print(ants.__version__)"
```

Both must succeed: SHARP imports ANTsPy lazily, so `import sharp` alone does
not prove that registration will run. Two optional tools need environments of
their own because their dependencies conflict with SHARP's: napari-CosMx
(provides `stitch-images`, to stitch your own CosMx fields of view) and
[Hover-Next](https://github.com/digitalpathologybern/hover_next_inference)
(only to run nucleus-segmentation inference).

For development: `pip install -e ".[dev]"`, then `pytest`: about 330 tests,
two minutes on one core, including end-to-end runs with real registration.
`tools/make_reference_outputs.py` collects the reference outputs deposited on
Zenodo from finished run directories.

**Checking an installation.** Each example archive on Zenodo includes a
`*_reference_out/` folder with the manifest and alignment scores from our own
run. Compare your `alignment_quality.json` against it; scores differ slightly
across machines because the registration backend is not bit-reproducible.

## Quickstart

The H&E pixel size, `he_full_mpp`, is required and has no default. It is the
pixel size of the **full-resolution** H&E, and a wrong value rescales every
coordinate. Read it from the file and check where it came from; if the file
declares nothing, use the scanner's own record.

```python
from pathlib import Path
from sharp import PixelSizes, RegistrationConfig, read_he_pixel_size_detail, run_pipeline

he = Path("data/xenium_he.ome.tif")
he_mpp, source = read_he_pixel_size_detail(he)
print(he_mpp, source)   # source: ome-xml, aperio-description, tiff-resolution, openslide, or None
```

**Xenium**

```python
config = RegistrationConfig(
    platform="xenium",
    xenium_dir=Path("data/xenium_run"),
    xenium_boundaries="nucleus",
    he_pyramid=he,
    hovernext_dir=Path("data/xenium_hovernext_out"),
    out_dir=Path("sharp_out/xenium"),
    pixels=PixelSizes(he_full_mpp=he_mpp, he_pyramid_downsample=4, work_mpp=1.0),
    he_rot90_k=1, he_fliplr=True,
    initial_align="com",
)
artifacts = run_pipeline(config, verbose=True, show_plots=False)
```

**CosMx**, from an already-stitched slide:

```python
config = RegistrationConfig(
    platform="cosmx",
    cosmx_zarr_dna=Path("data/cosmx/stitched.zarr/images/DNA"),
    cosmx_zarr_labels=Path("data/cosmx/stitched.zarr/images/labels"),
    slide_id=1,
    meta_path=Path("data/cosmx/metadata.csv"),      # must contain cell_ID
    he_pyramid=Path("data/cosmx_he.ome.tif"),
    hovernext_dir=Path("data/cosmx_hovernext_out"),
    out_dir=Path("sharp_out/cosmx"),
    pixels=PixelSizes(cosmx_mpp=0.1203, he_full_mpp=he_mpp,
                      he_pyramid_downsample=4, work_mpp=1.0),
    he_rot90_k=1, he_fliplr=True,
    initial_align="com",
)
artifacts = run_pipeline(config, verbose=True, show_plots=False)
```

The orientation (`he_rot90_k`, `he_fliplr`) belongs to your instrument and
scanner pairing. Determine it once, with
`orientation_grid(config, thumb_mpp=8.0, save_path=Path("qc_orientation_grid.png"), show=True)`
or `launch_orientation_picker(config)`, and reuse it. Use one output directory
per sample: saved transforms are reused only when the manifest in that
directory matches the current geometry.

**Turning off Dice.** `report_dice=False` leaves Dice and IoU out of the
registration scores (they come back as `null`), for runs where the instrument
imaged only part of the section or the H&E carries tissue the run never
covered. Dice is capped by the coverage fraction there however good the
alignment, so it reads as a problem that isn't one. Mutual information and edge
correlation still rank the stages, and the manifest records `REPORT_DICE`.

**Skipping SyN.** `affine_only=True` stops the cascade after the affine
stage. The affine result is used, and saved, as the `syn` stage, so every
downstream step and output is unchanged, and the manifest records
`AFFINE_ONLY`. It is not recommended, and a warning says so: affine cannot
correct local distortion, so some regions may remain unaligned. Saved
transforms are never reused across the two modes.

The protocol carries the worked version of both, against the example
datasets; `examples/` holds only the helper scripts it refers to.

## Nucleus sources

Any method that yields nucleus centroids in full-resolution H&E pixel
coordinates works.

- **Existing Hover-Next output:** `hovernext_dir=` a directory of `pred_*.tsv`
  files. The class vocabulary is discovered from the files, so any checkpoint
  works.
- **Hover-Next inference:** `hovernext=HoverNextConfig(...)` runs (or reuses)
  inference in Hover-Next's own environment; see below.
- **A table from any other detector:** CSV, TSV or Parquet, one row per
  nucleus.

```python
config = RegistrationConfig(
    ...,
    annotation_source="points",
    points_path=Path("data/centroids.csv"),
    points_x_col="x", points_y_col="y",   # full-resolution H&E pixels
    points_class_col="cell_class",        # optional; omit for an unclassified table
    points_id_col="object_id",            # optional; ids are generated otherwise
)
```

To inspect a table first, `load_points("data/centroids.csv", class_col="cell_class")`
returns it in the same form the pipeline uses; extra columns are carried along.

With no nucleus source configured, the pipeline still registers and saves the
transforms, overlays and manifest, and returns with `artifacts.final is None`.
A segmentation can be added later and warped through the saved transforms.

## Outputs

Everything is written to `out_dir`:

- `nuclei_to_<platform>_matched.csv` (and `.parquet` when `pyarrow` is
  installed): one row per detected nucleus, matched or not, with its class,
  H&E and warped coordinates, label value, decoded cell identifier and any
  joined metadata.
- `pipeline_manifest.json`: geometry, transform paths, registration and
  matching scores, and segmentation provenance. Keep it with `transforms/`;
  transforms cannot be reused safely without it.
- `alignment_quality.json`: registration scores per stage.
- `transforms/`: re-applicable ANTs transforms, in physical units.
- `work_canvases/`: nuclear-stain and hematoxylin canvases as pyramidal
  OME-TIFFs, for QuPath, napari or Fiji.
- `qc_random_patches.pdf` (the primary visual check), `qc_orientation.png`,
  `qc_overlay_{rigid,affine,syn}.png`, `qc_centroids_on_tissue.png`,
  `qc_<platform>_cell_composition.csv` and, where the metadata has a
  `predicted_celltype` column, `qc_class_vs_celltype_crosstab.csv`. CosMx runs
  add `qc_fov_panels.png` and, with a `sample` column,
  `qc_per_sample_match_summary.csv`.

**Matching quality.** With nuclei, the run scores the matching over the
capture footprint and prints the protocol's acceptance quantities next to
their expected values: the one-to-one rate over nuclei inside the footprint
(the number to report), the share of cells with exactly one nucleus against
its ceiling (nuclei available per cell), the distance from each one-to-one
nucleus to the centroid of the segment it landed in, and the one-to-one rate
under induced offsets of 0, 2, 5 and 10 µm. All of it is stored under
`matching_quality` in `pipeline_manifest.json`. The distance is measured to the
platform's *nucleus* centroid only for Xenium with nucleus boundaries; for
CosMx, whose label raster is whole-cell, it is measured to the cell centroid,
which overstates the nucleus-to-nucleus separation. The criterion (over 99% of
pairs within half the mean cell diameter) uses a diameter estimated from the
segmentation or the Xenium `cell_area`; set `mean_cell_diameter_um` to supply
your own.

## Platforms at a glance

|                   | CosMx                                     | Xenium                                        |
|-------------------|-------------------------------------------|-----------------------------------------------|
| Nuclear image     | stitched zarr `images/DNA`                | `morphology_focus.ome.tif`                    |
| Label raster      | stitched zarr `images/labels`             | **none**; rasterized here from polygons       |
| Label → `cell_ID` | Szudzik unpairing of `(fov, cell)`        | lookup built during rasterization             |
| Pixel size        | `pixels.cosmx_mpp` (0.1203)               | read from `experiment.xenium`                 |
| Metadata          | `meta_path` CSV                           | `cells.csv.gz`, auto-located in `xenium_dir`  |

**Pooled metadata.** A CosMx metadata CSV that pools several runs repeats
cell identifiers, because field and cell numbers restart with every run. The
join is scoped to one run by `slide_tissue_name` (`sample_token` derives it);
without that, a join whose identifiers are not unique is refused rather than
silently multiplying rows.
| FOVs              | yes (per-sample masking, `drop_fovs`)     | no; those options are rejected for Xenium     |
| Upstream stitch   | optional `stitch-images` subprocess       | not needed                                    |

**Nucleus vs cell boundaries (Xenium).** `xenium_boundaries="nucleus"`
(default) rasterizes `nucleus_boundaries.csv.gz`. Nucleus detectors find
nuclei, so nucleus polygons give tighter, less collision-prone matches. Switch
to `"cell"` to catch more nuclei at the cost of more multi-nucleus cells.

**Why this works for CosMx.** The stitcher renders the integer label image into
the same frame as the DNA image in one pass, so the two are pixel-aligned by
construction. Labels are `(fov, cell)` pairs encoded with Szudzik pairing; the
closed-form decoder turns any label back into a `c_<slide>_<fov>_<cell>`
identifier. Hematoxylin is registered onto the DNA with a rigid → affine → SyN
cascade (ANTs), and nucleus centroids are carried through the same warp.

## Pixel sizes

- **H&E (`he_full_mpp`)**: required, no default (see Quickstart). Some exports
  declare no resolution at all; Hover-Next then falls back to its own default
  (0.2425 µm/px) when resampling, so the two can disagree with each other and
  with the truth, and the result looks like a registration or orientation
  failure rather than a scaling one.
- **Xenium**: read from `experiment.xenium`, then the morphology OME-XML.
- **CosMx**: `cosmx_mpp` defaults to 0.1203 µm/px; confirm it against the run's
  acquisition record.

For a file that declares nothing,
`examples/check_he_pixel_size.py <he_file> --cosmx-run <dir>` (or
`--xenium-dir <dir>`) `[--assumed <MPP>]` cross-checks a candidate value
against a hard lower bound from the platform's imaged region: the H&E covers
at least that region, so `mpp >= imaged_extent_um / he_pixels`. A value below
the bound is impossible, not merely suspicious.

## Stitching CosMx (optional upstream step)

CosMx fields of view are stitched into a zarr by napari-CosMx's `stitch-images`
console script. SHARP can run it for you as a subprocess, or you can point at an
already-stitched zarr. `stitch-images` normally lives in a **separate** conda
environment (napari and antspyx have conflicting dependencies), so give its full
path:

```python
from sharp import PixelSizes, RegistrationConfig, StitchConfig, run_pipeline

config = RegistrationConfig(
    he_pyramid=Path("data/he.ome.tif"),
    out_dir=Path("sharp_out/sampleA"),
    slide_id=1,
    pixels=PixelSizes(cosmx_mpp=0.1203, he_full_mpp=he_mpp),
    stitch=StitchConfig(
        cellstats_dir=Path("cosmx_export/sampleA/CellStatsDir"),
        runsummary_dir=Path("cosmx_export/sampleA/RunSummary"),
        output_zarr=Path("stitched/sampleA"),
        um_per_px=0.1203,   # must match cosmx_mpp
        stitch_executable="<path to the napari env>/Scripts/stitch-images.exe",
    ),
)
artifacts = run_pipeline(config, verbose=True)   # stitches, then registers
```

The pipeline runs `stitch-images` (reusing a complete existing output unless
`force_restitch=True`), then derives `cosmx_zarr_dna` and `cosmx_zarr_labels`
from `<output_zarr>/images/DNA` and `<output_zarr>/images/labels`; paths you
set explicitly take precedence. To stitch on its own, use `stitch_cosmx` and
`stitched_subpaths`. `-i` maps to `cellstats_dir`, `-f` to `runsummary_dir`
(the directory with `*FOV_Locations.csv`), `-o` to `output_zarr`, `-u` to
`um_per_px`. The stitched zarr can be tens of GB.

Leave `stitch_executable=None` and `find_stitch_executable()` searches PATH,
sibling conda environments and the usual install locations. To find it
yourself: `conda activate <napari env>` then `where.exe stitch-images`
(Windows) or `which stitch-images`.

## Hover-Next

SHARP can **run Hover-Next inference for you** or **adopt an existing output
directory**. Either way, downstream code only sees a directory of `pred_*.tsv`
files, so the rest of the pipeline is identical.

```python
from sharp import HoverNextConfig, RegistrationConfig

config = RegistrationConfig(
    ...,
    hovernext=HoverNextConfig(
        repo_dir="tools/hover_next_inference",       # a clone of the Hover-Next repository
        input_slide="data/he.ndpi",
        output_root="hovernext_results",
        checkpoint="lizard_convnextv2_large",        # colon H&E
        tta=4,
        # python_executable="<hovernext env>/python",  # if called from another env
    ),
)
```

`run_pipeline(config)` then runs (or reuses) inference before registration;
`get_hovernext_dir(HoverNextConfig(...))` drives it directly. Behavior built in
from real runs: `.ndpi` inputs trigger an idempotent patch to the repository's
`src/data_utils.py` extension allow-list; `--inf_workers` is forced to `0` on
Windows (OpenSlide handles don't pickle); a complete existing output is reused
unless `force_rerun=True`; and the harmless end-of-run `*_inst.zip` locking
error on Windows is tolerated as long as the `pred_*.tsv` files were written.
Inference needs Hover-Next's own environment (PyTorch, CUDA, OpenSlide).

**Any checkpoint, any tissue.** Class names come from the weights: Lizard
(`lizard_convnextv2_{large,base,tiny}`) is colon H&E and emits seven classes;
PanNuke (`pannuke_convnextv2_tiny_{1,2,3}`) spans 19 tissue types and emits
five, under different filenames. You do not configure this: the vocabulary is
discovered from the `pred_*.tsv` files, so switching tissue is just a different
`checkpoint=`. Weights download from Zenodo on first use.
`examples/check_hovernext_output.py <dir>` shows what a run produced.

- **Use `checkpoint_subdir=True` when comparing checkpoints.** Hover-Next names
  output folders after the slide, not the weights, so two checkpoints sharing
  an `output_root` write into the same folder. With the flag, each gets
  `<output_root>/<checkpoint>/<slide_stem>/`. Without it, a stored output whose
  taxonomy disagrees with the configured checkpoint is refused rather than
  reused.
- **The manifest records provenance.** `pipeline_manifest.json` has a
  `nuclei_source` block naming the source, checkpoint, taxonomy and classes, so
  a matched table is never ambiguous about whose vocabulary its classes use.
  `tag_outputs_with_source=True` also puts the source in the output filenames.
- **Class labels are not comparable across checkpoints.** PanNuke collapses
  lymphocyte, plasma, neutrophil and eosinophil into one `inflammatory` class,
  and its `epithelial` means non-neoplastic epithelium. Any analysis keyed on
  class names needs a per-taxonomy branch.

`hn_class_files` accepts an explicit `{class: filename}` map to pin a
vocabulary; a mismatched directory then fails loudly instead of loading a
partial set.

## Batches and sweeps

**Several H&E exports of one slide:** `run_he_sweep(base_config, he_paths,
out_root, auto_he_mpp=True, require_declared_mpp=True)` registers each export
into its own directory and writes a per-variant summary. With `auto_he_mpp`,
each file's declared pixel size is used; a file declaring none is skipped
(`require_declared_mpp=True`) or given the base configuration's value
(`False`), and is skipped either way if the base configuration has none.

**A CosMx cohort:** `run_batch(manifest_path, root, ...)` reads a CSV manifest
(`experiment`, `original_cosmx_ID`, `HE_ID`, `sample_ID`) and runs every sample.
Pass `he_full_mpp=` or fill a `he_full_mpp` column for every H&E (a filled cell
overrides the argument); missing values fail before any sample runs.

- `output_root` sends results somewhere other than beside the raw data, which
  is useful when inputs sit on a shared drive.
- `CellStatsDir` and `RunSummary` are found by searching down from each sample
  folder, since AtoMx exports bury them under `RawFiles/<slot>/<timestamp>/`.
  Both must come from the same directory: pairing a `CellStatsDir` from one run
  with a `RunSummary` from another produces a stitch that completes and is
  silently misaligned. An `st_run_dir` manifest column pins a specific run;
  `discover_run_dir=False` restores the flat layout; `max_search_depth`
  (default 5) bounds the walk.
- `hovernext_root` adopts previous Hover-Next output by searching beneath
  `<hovernext_root>/<sample_ID>`; a `hovernext_dir` column pins an exact path.
- `hovernext_template=HoverNextConfig(...)` runs inference per sample (only
  `input_slide` and `output_root` are filled in). `hovernext_output_root` keeps
  inference off a network drive, `hovernext_first=True` runs every sample's
  inference before any registration, `check_hovernext_env=True` (default)
  verifies the Hover-Next environment first, and `dry_run=True` prints each
  command without running anything.

## Using stages independently

Each stage is a plain function:

```python
from sharp import (
    load_platform, load_he, pad_to_common_canvas,
    register, save_transforms,
    load_hovernext, load_points, orient_points_to_moving, check_centroid_frame,
    warp_centroids,
    read_labvals, decode_cell_ids, join_metadata, build_final_dataframe,
    capture_footprint, label_stats, match_metrics_in_footprint,
    induced_offset_response, centroid_distance, per_cell_composition,
    save_random_patches_pdf,
)
```

The CosMx decoder needs neither ANTs nor zarr:

```python
from sharp.pairing import build_cell_ids
fovs, cells, ids = build_cell_ids([0, 42, 1000], slide_id=1)
```

Saved transforms are in physical units and independent of resolution: load the
manifest, reload imagery at a finer `work_mpp`, and apply them.

```python
from sharp.pipeline import read_manifest
from sharp.registration import load_transforms, warp_image
manifest = read_manifest("sharp_out/xenium/pipeline_manifest.json")
reg = load_transforms(manifest["ants_transforms"])
warped = warp_image(moving_img, fixed_img, reg.syn_fwd, work_mpp=0.25)
```

To add a platform, write a loader in `platforms.py` returning a
`PlatformInputs` (normalized nuclear image, uint32 label raster in the same
frame, and a `LabelDecoder`), plus a decoder in `labels.py` if the ID encoding
is new.

## Module map

`from sharp import ...` gives exactly the names the protocol uses. Everything
else is importable from its module, e.g.
`from sharp.alignment_qc import score_from_overlay_tiff`; asking the top level
for one of those names raises an `ImportError` that says which module to use.

| Module | Responsibility |
|---|---|
| `config` | `RegistrationConfig`, `PixelSizes`, `StitchConfig` |
| `platforms`, `xenium` | platform loaders; Xenium polygon rasterization |
| `stitch` | run napari-CosMx `stitch-images`, derive zarr subpaths |
| `pairing`, `labels` | Szudzik (un)pairing and label-to-cell decoding |
| `io_images`, `probe` | H&E pyramid loading, hematoxylin, resampling; file diagnosis |
| `orient_picker` | orientation grid and interactive picker |
| `registration` | ANTs rigid → affine → SyN, transform save/load, warps |
| `hovernext` | run Hover-Next inference or adopt an output directory |
| `points`, `nuclei` | load nuclei (Hover-Next or a points table), orient, warp, decode, join |
| `alignment_qc` | image-level registration scores, capture footprint |
| `matching_qc` | footprint matching rates, cell-side ceiling, offset control, centroid distance |
| `qc`, `plots` | QC tables, patch PDF, overlays and figures |
| `pipeline` | manifest and the `run_pipeline` orchestrator |
| `sweep`, `batch` | multiple H&E exports of one slide; cohort batches |

Labels are always resampled with nearest-neighbor interpolation, so integer
label values survive intact.

## Citation

If you use SHARP, please cite the accompanying STAR Protocols article
(reference to be added on publication) and the archived version you used.
`CITATION.cff` holds the citation metadata; GitHub's "Cite this repository"
button reads it.

## License

MIT; see `LICENSE`.
