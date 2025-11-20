# Quantitative Phase Imaging (QPI)

A Python implementation for phase reconstruction using the Transport-of-Intensity Equation (TIE) approach with Total Variation (TV) regularization.

## Overview

This project implements algorithms to estimate phase shifts on every pixel of brightfield microscopy images using the transport-of-intensity equation. It is particularly useful for biological imaging applications, allowing for quantitative analysis of cellular structures without staining.

Based on the methods described in: [Variations of intracellular density during the cell cycle arise from tip-growth regulation in fission yeast](https://elifesciences.org/articles/64901)

## Features

- **Flexible z-stack support**: Works with any number of z-planes (≥3), not just 5
- **Command-line interface**: All parameters configurable via CLI arguments
- **Multi-channel support**: Filter by channel name (e.g., "Brightfield") for complex acquisitions
- **Auto-detection**: Automatically infers image dimensions
- **Robust phase reconstruction** from defocused brightfield images
- **Weighted TIE** (Transport-of-Intensity Equation) implementation
- **Total Variation (TV) regularization** for noise suppression
- **Batch processing** for time-series experiments
- **Improved TIFF handling**: Uses `tifffile` instead of OpenCV

## Requirements

- Python 3.8+
- NumPy
- SciPy
- Matplotlib
- scikit-image
- tifffile (or imageio as fallback)
- Conda environment `spotiflow` (recommended)

## Installation

Clone the repository:

```bash
git clone https://github.com/feldaher/Quantitative-phase-imaging.git
cd Quantitative-phase-imaging
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install numpy scipy matplotlib scikit-image tifffile
```

## Quick Start

### Using the Flexible Script (Recommended)

The new `main_flexible.py` script supports any number of z-planes with full command-line control.

**Activate conda environment** (required):
```bash
conda activate spotiflow
```

**Basic usage** (using wrapper script):
```bash
./run_tie_flexible.sh -i /path/to/images -z 5 -s 0.25
```

**Or directly with Python**:
```bash
python main_flexible.py -i /path/to/images -z 5 -s 0.25
```

**Multi-channel timelapse** (filter by Brightfield):
```bash
./run_tie_flexible.sh -i /path/to/data -z 25 -s 0.25 --channel-filter "Brightfield"
```

**Get help**:
```bash
./run_tie_flexible.sh --help
```

See [QUICKSTART.md](QUICKSTART.md) for more examples and [USAGE_FLEXIBLE.md](USAGE_FLEXIBLE.md) for comprehensive documentation.

## Usage

### Option 1: Flexible Script (Recommended) ⭐

The `main_flexible.py` script supports **any number of z-planes** (≥3) and provides full command-line configuration.

**Required arguments:**
- `-i` / `--input-dir`: Input directory with TIFF images
- `-z` / `--z-planes`: Number of z-planes per stack
- `-s` / `--z-step`: Distance between z-planes (in micrometers)

**Common usage examples:**

```bash
# Standard 5-plane acquisition
./run_tie_flexible.sh -i data/ -z 5 -s 0.25

# Dense 11-plane acquisition
./run_tie_flexible.sh -i data/ -z 11 -s 0.2

# Multi-channel data (filter by Brightfield)
./run_tie_flexible.sh -i timelapse/ -z 25 -s 0.25 --channel-filter "Brightfield"

# Custom output directory
./run_tie_flexible.sh -i raw_data/ -o results/ -z 7 -s 0.3

# Different microscope settings (40x objective, NA=0.95)
./run_tie_flexible.sh -i data/ -z 5 -s 0.25 --magnification 40 --na 0.95
```

**Available parameters:**
- `--output-dir`: Output directory (default: `<input-dir>/results_python`)
- `--wavelength`: Illumination wavelength in meters (default: 512e-9)
- `--magnification`: Microscope magnification (default: 60)
- `--pixel-size`: Camera pixel size in meters (default: 108.3e-9)
- `--na`: Numerical aperture (default: 1.4)
- `--lambda-tv`: TV regularization parameter (default: 2.5e-3)
- `--iterations`: Number of iterations (default: 250)
- `--min-radian`: Min phase for output scaling (default: -10)
- `--max-radian`: Max phase for output scaling (default: 30)
- `--near-offset`: Offset for near derivative (default: 1)
- `--far-offset`: Offset for far derivative (default: auto)
- `--channel-filter`: Filter by channel name (e.g., "Brightfield")

### Option 2: Original Script (Fixed 5 z-planes)

The original `main.py` script expects exactly 5 z-planes per stack with hardcoded parameters.

**Usage:**
```bash
conda activate spotiflow
python main.py
```

**Configuration:** Edit the `path` variable in `main.py` to point to your images:

```python
path = "/path/to/your/images"
```

### Image Requirements

- **File format**: TIFF (.tif or .tiff)
- **Organization**: Sequential files, sorted alphabetically
- **Z-stack structure**: Each complete z-stack contains the specified number of planes
- **Multi-channel support** (flexible script only): Use `--channel-filter` to process specific channels

**Example file structure** (5 z-planes, 2 timepoints):
```
data/
  img_000.tif  ← timepoint 0, z-plane 0
  img_001.tif  ← timepoint 0, z-plane 1
  img_002.tif  ← timepoint 0, z-plane 2 (center/in-focus)
  img_003.tif  ← timepoint 0, z-plane 3
  img_004.tif  ← timepoint 0, z-plane 4
  img_005.tif  ← timepoint 1, z-plane 0
  ...
```

**Multi-channel example** (25 z-planes with Brightfield and Fluorescence):
```
timelapse/
  Density_cell_cycle_000001_Brightfield_000.tif
  Density_cell_cycle_000001_Brightfield_001.tif
  ...
  Density_cell_cycle_000001_Brightfield_024.tif
  Density_cell_cycle_000001_Fluorescence_000.tif  ← Ignored with --channel-filter
  ...
```

### Customization (Original Script)

Key parameters that can be modified in `main.py`:

```python
# Physical parameters
data = {
    'nu': 512e-9,  # wavelength in meters
    'mag': 60,     # magnification
    'px': 108.3e-9,  # pixel size in meters
    'NA': 1.2      # numerical aperture
}

# Reconstruction parameters
LAMBDA = [2.5e-3]  # regularization parameter
z_step = 1         # corresponding to 500 nm between images in z-stack
data['dzNear'] = 0.5e-6  # distance between images (500 nm)
data['dzFar'] = 1.5e-6   # distance to most out of focus image (1500 nm)
```

## Algorithm Description

The reconstruction process consists of the following steps:

1. **Load z-stack images** at different focal planes
2. **Select plane offsets**: 
   - Flexible script: Automatically selects center plane and near/far offsets
   - Original script: Uses hardcoded indices for 5-plane stacks
3. **Calculate axial intensity derivatives** using symmetric finite differences
4. **Generate Fourier domain filters** using `genFourierWeights.py`
5. **Apply optical transfer functions (OTF)** using `tieOtf.py`
6. **Reconstruct phase** using Total Variation regularization via `reconPhaseTieTvWeighted.py`
7. **Save resulting phase images** as 16-bit TIFF

### Z-Plane Selection (Flexible Script)

The flexible script uses symmetric finite differences around a center plane:

- **Center plane**: `center_idx = z_planes // 2` (in-focus reference)
- **Near derivative**: Images at `center_idx ± 1` (default, high-frequency info)
- **Far derivative**: Images at `center_idx ± 2` (default, low-frequency info)

For a 5-plane stack [0,1,2,3,4]:
- Center: plane 2
- Near pair: planes 1 and 3
- Far pair: planes 0 and 4

For a 7-plane stack [0,1,2,3,4,5,6]:
- Center: plane 3
- Near pair: planes 2 and 4
- Far pair: planes 1 and 5

## File Structure

### Core Scripts
- `main_flexible.py`: **Flexible script** supporting arbitrary z-stack sizes with CLI
- `main.py`: Original script for 5-plane z-stacks with hardcoded parameters
- `run_tie_flexible.sh`: Wrapper script with conda environment handling
- `example_multichannel.sh`: Helper script for multi-channel timelapse processing

### Algorithm Modules
- `genFourierWeights.py`: Generates frequency domain filters
- `tieOtf.py`: Creates optical transfer functions for TIE
- `reconPhaseTieTvWeighted.py`: Core algorithm for TV regularized phase reconstruction
- `reconPhaseTieTvWeightedBatch.py`: Wrapper for batch processing

### Documentation
- `README.md`: This file
- `QUICKSTART.md`: Quick start guide with common examples
- `USAGE_FLEXIBLE.md`: Comprehensive documentation for the flexible script
- `requirements.txt`: Python package dependencies

## Output

The reconstructed phase images are saved in the output directory (default: `<input-dir>/results_python/`) with filenames following the pattern:

```
Tie_XXX_MIN_MAX.tif
```

Where:
- `XXX` is the timepoint number (zero-padded)
- `MIN` is the minimum phase value (radians)
- `MAX` is the maximum phase value (radians)
- Images are saved as 16-bit TIFF files

Example output:
```
results_python/
  Tie_000_-10_30.tif  ← timepoint 0
  Tie_001_-10_30.tif  ← timepoint 1
  Tie_002_-10_30.tif  ← timepoint 2
  ...
```

## Comparison: Original vs Flexible Script

| Feature | `main.py` | `main_flexible.py` |
|---------|-----------|-------------------|
| Z-planes supported | Fixed: 5 only | Any number ≥ 3 |
| Command-line arguments | No | Yes, full CLI |
| Input directory | Hardcoded in script | CLI argument `-i` |
| Output directory | Fixed location | CLI argument `-o` |
| Z-step configuration | Hardcoded | CLI argument `-s` |
| Image dimensions | Fixed 1200×1200 | Auto-detected |
| Channel filtering | No | Yes, `--channel-filter` |
| Index selection | Hardcoded (lines 109-125) | Automatic |
| Help documentation | No | Yes, `--help` |
| TIFF handling | Uses cv2 | Uses tifffile |

## Troubleshooting

### Common Issues

**Error: "conda: command not found"**
- Install Miniconda/Anaconda and ensure conda is initialized in your shell

**Error: "Environment 'spotiflow' not found"**
- Create the environment or contact the maintainer for setup instructions

**Error: "z-planes too small"**
- Need at least 3 z-planes for reconstruction
- Check your `--z-planes` argument matches your actual data

**Error: "No TIFF files found"**
- Ensure input directory contains `.tif` or `.tiff` files
- Check file permissions and path

**Error: "No TIFF files found with 'Brightfield' in filename"**
- Verify channel name spelling in filenames
- Try without `--channel-filter` to see all files being detected

**Warning: "Number of files is not evenly divisible by z-planes"**
- Have incomplete z-stacks at the end of your dataset
- Script will process complete stacks and ignore remainder
- Check if `--z-planes` value is correct

## Tips for Best Results

1. **Choose appropriate z-step**: 
   - Too small: redundant information, larger datasets
   - Too large: may miss phase variations
   - Recommended: ~0.2-0.5 µm for typical cells

2. **Z-plane count**:
   - Minimum: 3 planes
   - Recommended: 5-11 planes for good balance
   - More planes provide more information but slower processing

3. **Offset selection** (flexible script):
   - Default auto-selection works well for most cases
   - Manual `--near-offset` and `--far-offset` for fine-tuning
   - Larger far-offset captures more defocus information

4. **Quality checks**:
   - Verify input files are in correct focus sequence
   - Check output phase values are reasonable for your sample
   - Compare results with different z-plane configurations

## Documentation

- **Quick Start**: See [QUICKSTART.md](QUICKSTART.md) for common usage examples
- **Detailed Usage**: See [USAGE_FLEXIBLE.md](USAGE_FLEXIBLE.md) for comprehensive documentation
- **Command-line Help**: Run `./run_tie_flexible.sh --help` for all options

## Citation

If you use this code in your research, please cite:

Haupt A, Ershov D, Minina N. [Variations of intracellular density during the cell cycle arise from tip-growth regulation in fission yeast](https://elifesciences.org/articles/64901). eLife. 2021.

## License

This project is based on research methods published in eLife and is made available for academic and research purposes.

## Contact

For questions or issues:
- Open an issue on GitHub
- Contact: Francois El-Daher

## Acknowledgments

Based on the Transport of Intensity Equation methods and implementations for quantitative phase imaging in biological microscopy.
