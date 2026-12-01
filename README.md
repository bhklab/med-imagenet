# Med-ImageNet: A Standardized Index of AI-Ready Medical Imaging Datasets

[![GitHub Release](https://img.shields.io/github/v/release/bhklab/med-imagenet)](https://github.com/bhklab/med-imagenet/releases/latest)
[![CI tests](https://github.com/bhklab/med-imagenet/actions/workflows/main.yaml/badge.svg)](https://github.com/bhklab/med-imagenet/actions/workflows/main.yaml)
[![pixi-badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json&style=flat-square)](https://github.com/prefix-dev/pixi)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/med-imagenet)](https://pypi.org/project/med-imagenet/)
[![PyPI - Version](https://img.shields.io/pypi/v/med-imagenet)](https://pypi.org/project/med-imagenet/)
[![PyPI - Format](https://img.shields.io/pypi/format/med-imagenet)](https://pypi.org/project/med-imagenet/)

## Core Features

Med-ImageNet is an open-source platform that indexes heterogeneous public
medical imaging collections and turns them into AI-ready resources for
research. It provides tools to **query**, **download**, and
**preprocess** medical imaging datasets from public and user-provided
sources through a unified Python interface.

![Index](docs/figures/overview.png)

## Platform Components

The platform comprises three integrated components:

1. **Med-ImageDB** -- Dataset indexing, query API, and secure image and
   metadata retrieval across all supported collections. The index can be found
   [here](https://huggingface.co/datasets/bhklab2026/med-image-index).

2. **Med-ImageTools** --
   Converts downloaded DICOM to NIfTI (`imgnet download -p`). See the
   [med-imagetools repository](https://github.com/bhklab/med-imagetools) and
   paper ([Kim et al., F1000Research 2025](https://doi.org/10.12688/f1000research.127142.3))
   for what the conversion does.

3. **Med-ImageNet Repository** -- Unifies these modules into a scalable and
   reproducible data compendium supporting both raw data access and AI-ready
   outputs (e.g., NIfTI format) for deep learning integration.

![Architecture](docs/figures/architecture.jpg)

## Installing Med-ImageNet

```console
pip install med-imagenet
```

```console
imgnet --help
```

Find the CT series in 4D-Lung that have a tumour contour, then download
them and convert them to NIfTI:

```console
imgnet query -c 4D-Lung -m CT -m RTSTRUCT -r 'RTSTRUCT(ROINames=="Tumor")' | imgnet download -p
```

See the [documentation](https://bhklab.github.io/med-imagenet/) for
querying, reproducibility, and output files.

## Key Capabilities

- Queries across **all supported collections** with associated metadata
- Establishes explicit links between **paired imaging modalities**
  (e.g., CT with RTSTRUCTs)
- Query and request datasets based on **imaging modality** and DICOM
  metadata such as **imaging region** (`BodyPartExamined`). Region values
  are the raw DICOM strings, not harmonised, and rules match them as
  case-sensitive regular expressions. Add `(?i)` to ignore case:
  `MR(BodyPartExamined=="(?i)prostate")` finds prostate MR in 10
  collections, where `=="PROSTATE"` finds 9
- Records the index commit and software versions with every query and
  processed output, and can pin the index to one commit
- Downloads from TCIA/IDC, S3, Dropbox, Zenodo, and HuggingFace sources
- Processes raw DICOM files to generate **AI-ready NIfTI outputs**,
  tabular metadata files, and dataset summaries

## License

This project uses the following license: [License](https://github.com/bhklab/med-imagenet/blob/main/LICENSE)
