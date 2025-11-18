# TIE Phase Reconstruction - Quick Start Guide

This repository contains scripts for Transport of Intensity Equation (TIE) phase reconstruction from brightfield microscopy z-stacks.

## Prerequisites

**Required**: Conda environment `spotiflow` must be activated before running scripts.

```bash
conda activate spotiflow
```

## Available Scripts

### 1. `main.py` - Original Script (Fixed 5 z-planes)
The original implementation expecting exactly 5 z-planes per stack.

**Usage:**
```bash
conda activate spotiflow
python main.py
```

**Note:** Input/output paths are hardcoded in the script (lines 34-35).

### 2. `main_flexible.py` - New Flexible Script ⭐ **RECOMMENDED**
Enhanced version supporting any number of z-planes with full command-line configuration.

**Quick Start with wrapper script:**
```bash
./run_tie_flexible.sh -i /path/to/images -z 5 -s 0.25
```

**Or directly with Python:**
```bash
conda activate spotiflow
python main_flexible.py -i /path/to/images -z 5 -s 0.25
```

## Common Usage Examples

### Standard 5-plane acquisition (like original)
```bash
./run_tie_flexible.sh -i small_dataset/ -z 5 -s 0.25
```

### Dense 7-plane acquisition
```bash
./run_tie_flexible.sh -i data/ -z 7 -s 0.2
```

### Custom output directory
```bash
./run_tie_flexible.sh -i raw_data/ -o results_custom/ -z 5 -s 0.25
```

### Multi-channel timelapse (Brightfield only)
```bash
./run_tie_flexible.sh -i timelapse/ -z 25 -s 0.25 --channel-filter "Brightfield"
```

### Different z-stack sizes
```bash
# Minimal 3-plane
./run_tie_flexible.sh -i data/ -z 3 -s 0.5

# Dense 11-plane
./run_tie_flexible.sh -i data/ -z 11 -s 0.2

# Large 25-plane
./run_tie_flexible.sh -i data/ -z 25 -s 0.1
```

## Key Differences: Original vs Flexible

| Feature | `main.py` | `main_flexible.py` |
|---------|-----------|-------------------|
| Z-planes supported | Fixed: 5 only | Any number ≥ 3 |
| Input directory | Hardcoded | Command-line `-i` |
| Output directory | Fixed | Command-line `-o` |
| Z-step | Hardcoded | Command-line `-s` |
| Image shape | Fixed 1200×1200 | Auto-detected |
| Index selection | Hardcoded lines 109-125 | Automatic |
| Help text | No | Yes (`--help`) |

## Input Data Format

- **File format**: TIFF images (`.tif` or `.tiff`)
- **Organization**: Sequential files, sorted alphabetically
- **Naming**: Should sort correctly (e.g., `img_0000.tif`, `img_0001.tif`, ...)
- **Structure**: Each z-stack contains exactly `z-planes` images, repeated for each timepoint

Example with 5 z-planes, 2 timepoints:
```
input_dir/
  img_000.tif  ← timepoint 0, z-plane 0
  img_001.tif  ← timepoint 0, z-plane 1
  img_002.tif  ← timepoint 0, z-plane 2
  img_003.tif  ← timepoint 0, z-plane 3
  img_004.tif  ← timepoint 0, z-plane 4
  img_005.tif  ← timepoint 1, z-plane 0
  img_006.tif  ← timepoint 1, z-plane 1
  ...
```

## Output

Results saved as 16-bit TIFF files:
- Default location: `<input-dir>/results_python/`
- Filename format: `Tie_XXX_MIN_MAX.tif`
- One file per timepoint

## Getting Help

### View all options
```bash
./run_tie_flexible.sh --help
```

### Detailed documentation
See [USAGE_FLEXIBLE.md](USAGE_FLEXIBLE.md) for comprehensive documentation including:
- Full parameter descriptions
- Algorithm details
- Troubleshooting guide
- Advanced examples

## Troubleshooting

### Error: "conda: command not found"
Install Miniconda or Anaconda, then ensure conda is initialized in your shell.

### Error: "Environment 'spotiflow' not found"
Create or ask for the spotiflow environment setup instructions.

### Error: "z-planes too small"
Need at least 3 z-planes. Check your `--z-planes` argument matches your data.

### Error: "No TIFF files found"
Ensure your input directory contains `.tif` or `.tiff` files.

## Quick Test

Test with the provided small dataset:
```bash
./run_tie_flexible.sh -i small_dataset/ -z 25 -s 0.25
```

(Adjust `-z` to match the actual number of z-planes in your small_dataset)

## Requirements

Key Python packages (included in spotiflow environment):
- numpy
- scipy  
- matplotlib
- scikit-image
- tifffile (or imageio)

Plus custom modules:
- reconPhaseTieTvWeightedBatch.py
- genFourierWeights.py
- tieOtf.py

## Contact

For questions or issues, contact: Francois El-Daher
