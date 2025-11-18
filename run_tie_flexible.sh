#!/bin/bash
# Wrapper script to run flexible TIE reconstruction with correct conda environment
#
# Usage: ./run_tie_flexible.sh [arguments for main_flexible.py]
# Example: ./run_tie_flexible.sh -i data/ -z 5 -s 0.25

# Activate the required conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate spotiflow

# Check if activation was successful
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate 'spotiflow' conda environment"
    echo "Please ensure the environment exists: conda env list"
    exit 1
fi

echo "Using conda environment: spotiflow"
echo "Python: $(which python)"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Run the Python script with all passed arguments
python "${SCRIPT_DIR}/main_flexible.py" "$@"

# Capture exit code
EXIT_CODE=$?

# Deactivate conda environment
conda deactivate

exit $EXIT_CODE
