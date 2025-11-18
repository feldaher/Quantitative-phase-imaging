# Flexible TIE Reconstruction Script

## Overview

`main_flexible.py` is an enhanced version of the TIE (Transport of Intensity Equation) reconstruction script that supports arbitrary numbers of z-planes through command-line arguments.

## Key Features

- **Flexible z-stack size**: Works with any number of z-planes (≥3)
- **Command-line interface**: All parameters configurable via CLI
- **Automatic offset selection**: Intelligently selects near/far plane pairs
- **Custom input/output**: Specify input and output directories
- **Generalizes the core algorithm**: Automatically adapts to different z-stack configurations

## Installation

### Using Conda Environment (Recommended)

This script requires the `spotiflow` conda environment:

```bash
conda activate spotiflow
```

If you don't have the environment yet, ensure required packages are installed:

```bash
pip install -r requirements.txt
```

Or install minimal dependencies:

```bash
pip install numpy scipy matplotlib scikit-image tifffile
```

## Basic Usage

**Important**: Always activate the conda environment first!

```bash
conda activate spotiflow
```

### Minimal Example (Required Arguments)

**Using wrapper script (recommended):**
```bash
./run_tie_flexible.sh -i /path/to/images -z 5 -s 0.25
```

**Or directly with Python:**
```bash
conda activate spotiflow
python main_flexible.py -i /path/to/images -z 5 -s 0.25
```

### Full Example with All Options

```bash
./run_tie_flexible.sh \
    -i /path/to/input/images \
    -o /path/to/output/results \
    -z 7 \
    -s 0.5 \
    --wavelength 512e-9 \
    --magnification 60 \
    --pixel-size 108.3e-9 \
    --na 1.4 \
    --lambda-tv 2.5e-3 \
    --iterations 250 \
    --min-radian -10 \
    --max-radian 30 \
    --bitsize 16 \
    --near-offset 1 \
    --far-offset 3
```

## Command-Line Arguments

### Required Arguments

| Argument | Short | Description |
|----------|-------|-------------|
| `--input-dir` | `-i` | Input directory containing TIFF z-stack images |
| `--z-planes` | `-z` | Number of z-planes per stack (must be ≥3) |
| `--z-step` | `-s` | Distance between adjacent z-planes in micrometers (µm) |

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--output-dir` | `<input>/results_python` | Output directory for results |
| `--wavelength` | `512e-9` | Illumination wavelength in meters |
| `--magnification` | `60.0` | Microscope magnification |
| `--pixel-size` | `108.3e-9` | Camera pixel size in meters |
| `--na` | `1.4` | Numerical aperture of objective |
| `--lambda-tv` | `2.5e-3` | TV regularization parameter |
| `--iterations` | `250` | Number of iterations for reconstruction |
| `--min-radian` | `-10.0` | Minimum phase value for output scaling |
| `--max-radian` | `30.0` | Maximum phase value for output scaling |
| `--bitsize` | `16` | Bit depth for output images |
| `--near-offset` | `1` | Offset from center for near derivative |
| `--far-offset` | `auto` | Offset from center for far derivative |
| `--channel-filter` | `None` | Filter filenames by channel name (e.g., "Brightfield") |

## How It Works

### Z-Plane Selection Algorithm

The script uses symmetric finite differences around a center plane:

1. **Center plane**: `center_idx = z_planes // 2`
   - This is the in-focus reference image (I₀)

2. **Near derivative pair**: 
   - Images at indices: `center_idx ± near_offset`
   - Default near_offset = 1
   - Used for high-frequency information

3. **Far derivative pair**:
   - Images at indices: `center_idx ± far_offset`
   - Auto-selected (offset=2 if available, or maximum)
   - Used for low-frequency information

4. **Derivatives computed as**:
   - `y1 = (I[center+near] - I[center-near]) / I0`
   - `y2 = (I[center+far] - I[center-far]) / I0`

### Examples of Plane Selection

#### 5-plane stack (default, like original script)
```
Planes: [0, 1, 2, 3, 4]
Center: 2
Near pair: 1 and 3 (offset=1)
Far pair: 0 and 4 (offset=2)
```

#### 3-plane stack (minimal)
```
Planes: [0, 1, 2]
Center: 1
Near pair: 0 and 2 (offset=1)
Far pair: 0 and 2 (offset=1, same as near)
```

#### 7-plane stack
```
Planes: [0, 1, 2, 3, 4, 5, 6]
Center: 3
Near pair: 2 and 4 (offset=1)
Far pair: 1 and 5 (offset=2)
```

#### 11-plane stack with custom offsets
```bash
python main_flexible.py -i data/ -z 11 -s 0.2 --near-offset 1 --far-offset 4
```
```
Planes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
Center: 5
Near pair: 4 and 6 (offset=1)
Far pair: 1 and 9 (offset=4)
```

## Input Data Organization

The script expects TIFF files organized sequentially:
- Files should be named so they sort correctly (e.g., `img_0000.tif`, `img_0001.tif`, ...)
- Each z-stack should contain exactly `--z-planes` images
- Multiple timepoints are processed automatically

Example with 5 z-planes and 3 timepoints:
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

Results are saved as 16-bit TIFF images:
- Filename format: `Tie_XXX_MIN_MAX.tif`
  - `XXX` = timepoint number (zero-padded)
  - `MIN`, `MAX` = phase range used for scaling
- One output file per timepoint

## Common Use Cases

### Standard 5-plane acquisition (0.25 µm steps)
```bash
./run_tie_flexible.sh -i data/ -z 5 -s 0.25
```

### Dense 11-plane acquisition (0.2 µm steps)
```bash
./run_tie_flexible.sh -i data/ -z 11 -s 0.2
```

### Sparse 3-plane acquisition (0.5 µm steps)
```bash
./run_tie_flexible.sh -i data/ -z 3 -s 0.5
```

### Custom output location
```bash
./run_tie_flexible.sh -i raw_data/ -o processed_results/ -z 7 -s 0.3
```

### Different microscope configuration (40x, NA=0.95)
```bash
./run_tie_flexible.sh -i data/ -z 5 -s 0.25 --magnification 40 --na 0.95
```

### Multi-channel timelapse (filter by channel name)
```bash
./run_tie_flexible.sh -i timelapse_data/ -z 25 -s 0.25 --channel-filter "Brightfield"
```

This will only process files containing "Brightfield" in the filename, useful for:
- Multi-channel acquisitions (Brightfield, Fluorescence, etc.)
- Complex naming schemes like: `Density_cell_cycle_000002_Brightfield_005.tif`

## Troubleshooting

### Error: "z-planes too small"
- Need at least 3 z-planes for reconstruction
- Solution: Acquire more z-planes or check `--z-planes` value

### Error: "near-offset must be between 1 and X"
- The requested offset exceeds available planes
- Solution: Reduce `--near-offset` or increase `--z-planes`

### Error: "far-offset must be > near-offset"
- Far offset should sample more distant planes
- Solution: Increase `--far-offset` or use auto-selection (omit argument)

### Warning: "Number of files is not evenly divisible"
- Have extra files that don't form complete z-stacks
- Script will process complete stacks and ignore remainder
- Solution: Check file count or `--z-planes` value

## Performance Considerations

- Memory usage scales with: `z_planes × timepoints × image_width × image_height`
- For large datasets, consider processing in batches
- Reconstruction time per timepoint is independent of z-stack size (only uses 2 derivatives)

## Comparison with Original Script

| Feature | Original `main.py` | New `main_flexible.py` |
|---------|-------------------|------------------------|
| Z-planes supported | Fixed at 5 | Any number ≥3 |
| Hardcoded indices | Lines 109-125 | Automatic selection |
| Input directory | Hardcoded in script | Command-line argument |
| Output directory | Fixed location | Configurable |
| Image shape | Fixed 1200×1200 | Auto-detected |
| Documentation | Minimal | Full help text |

## Tips for Best Results

1. **Choose appropriate z-step**:
   - Too small: redundant information, larger datasets
   - Too large: may miss phase variations
   - Rule of thumb: ~0.2-0.5 µm for typical cells

2. **Odd vs. even z-planes**:
   - Odd numbers give a clear center plane
   - Even numbers work but center is slightly offset

3. **Offset selection**:
   - Default auto-selection works well for most cases
   - Manual selection useful for optimizing specific features
   - Larger far-offset captures more defocus information

4. **Quality checks**:
   - Verify input files are in focus sequence
   - Check output phase values are reasonable
   - Compare results with different z-plane numbers

## Contact

For questions or issues, contact: Francois El-Daher
