# Segment Any Mesh

This repository contains the source code and configuration files for **Segment Any Mesh (SAMesh)**, a zero-shot mesh part segmentation pipeline.

The public repository is intentionally kept lightweight: it includes code, configuration, dependency metadata, and this README only. Papers, experiment outputs, datasets, rendered figures, notebooks, mesh assets, and model checkpoints are excluded from version control.

## Repository Layout

```text
src/samesh/       Core Python package
scripts/          Auxiliary source scripts and evaluation utilities
configs/          Example YAML configuration files
pyproject.toml    Python package metadata and dependencies
environment.yml   Conda environment export
README.md         Project overview
```

## Installation

```bash
pip install -e .
```

The project depends on SAM/SAM2/SAM3-style segmentation models and other geometry/rendering libraries. Install model packages and download checkpoints separately according to their upstream instructions.

## Configuration

Configuration files live in `configs/`. The default paths are relative so the repository does not expose local machine paths:

- `checkpoints/` for local model checkpoints
- `outputs/` for generated caches and segmentation results

These directories are ignored by Git. Update the YAML files locally to match your machine before running experiments.

## Notes on Excluded Files

The following are deliberately not uploaded:

- paper drafts and LaTeX/PDF build artifacts
- experiment outputs, logs, caches, and evaluation results
- model checkpoints and downloaded weights
- notebooks
- mesh/image/video assets and rendered paper figures
- local third-party source snapshots

## Contributors

George Tang*, William Zhao, Logan Ford, David Benhaim, Paul Zhang

*Work done during an internship at Backflip AI.
