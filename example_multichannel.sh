#!/bin/bash
# Example script for processing multi-channel timelapse data
# 
# This demonstrates how to process data with filenames like:
#   Density_cell_cycle_000002_Brightfield_005.tif
# Where:
#   - 000002 is the timepoint (6 digits)
#   - Brightfield is the channel name
#   - 005 is the z-plane number (3 digits)
#
# Usage: ./example_multichannel.sh <input_directory>

# Exit on error
set -e

# Check if input directory is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <input_directory>"
    echo ""
    echo "Example:"
    echo "  $0 /path/to/timelapse_data"
    exit 1
fi

INPUT_DIR="$1"

# Configuration for your specific acquisition
Z_PLANES=25          # Number of z-planes per stack
Z_STEP=0.25          # Distance between z-planes in micrometers
CHANNEL="Brightfield" # Channel name to filter

echo "=========================================="
echo "Multi-channel Timelapse Processing"
echo "=========================================="
echo "Input directory: $INPUT_DIR"
echo "Z-planes: $Z_PLANES"
echo "Z-step: $Z_STEP µm"
echo "Channel filter: $CHANNEL"
echo "=========================================="
echo ""

# First, let's check what files will be processed
echo "Checking for Brightfield images..."
BRIGHTFIELD_COUNT=$(ls "$INPUT_DIR"/*${CHANNEL}*.tif 2>/dev/null | wc -l)

if [ "$BRIGHTFIELD_COUNT" -eq 0 ]; then
    echo "ERROR: No files found matching pattern *${CHANNEL}*.tif"
    echo ""
    echo "Files in directory:"
    ls -1 "$INPUT_DIR"/*.tif 2>/dev/null | head -10
    exit 1
fi

echo "Found $BRIGHTFIELD_COUNT Brightfield TIFF files"

# Calculate expected timepoints
EXPECTED_TIMEPOINTS=$((BRIGHTFIELD_COUNT / Z_PLANES))
echo "Expected timepoints: $EXPECTED_TIMEPOINTS"
echo ""

# Ask for confirmation
read -p "Proceed with processing? (y/n) " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

# Run the reconstruction
echo ""
echo "Starting TIE reconstruction..."
echo ""

./run_tie_flexible.sh \
    --input-dir "$INPUT_DIR" \
    --z-planes $Z_PLANES \
    --z-step $Z_STEP \
    --channel-filter "$CHANNEL"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "Results saved to: ${INPUT_DIR}/results_python/"
echo "=========================================="
