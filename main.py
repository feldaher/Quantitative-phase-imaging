
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug  6 12:29:58 2024

@author: Francois El-Daher
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.optimize import curve_fit
import reconPhaseTieTvWeightedBatch
import genFourierWeights
import tieOtf
from skimage import img_as_float
import argparse
# Prefer tifffile for saving TIFFs; fall back to imageio if not available.
try:
    import tifffile as tiff
    write_tiff = tiff.imwrite
except Exception:
    try:
        import imageio
        write_tiff = imageio.imwrite
    except Exception:
        write_tiff = None

# Initialize lists to store the minimum standard deviations and in-focus filenames
min_std = []
infoc_filename = []

# Get directory to folder with images
#path = "/Users/fwaharte/Documents/Analysis/Density mapping/QPI_Matlab/Data/SHE4_20072023_water"
#path ="/Users/feldaher/Documents/SwainLab/Density mapping/data_yeast/SHE4_20072023_water"
path = "/Users/fwaharte/Documents/Analysis/Density_mapping/TIE_analysis/small_dataset/"

# Command line arguments
parser = argparse.ArgumentParser(description='Run TIE reconstruction on z-stacks')
parser.add_argument('--z-stack', '-z', type=int, default=5, help='Number of images per z-stack (default: 5)')
parser.add_argument('--z-step', '-s', type=float, default=0.25, help='Distance between z images in micrometers (default: 0.25 µm)')
args = parser.parse_args()

z_stack = args.z_stack  # Number of images per stack (from CLI)
# convert micrometers to meters
z_step_m = args.z_step * 1e-6

if not os.path.exists(path):
    print("Path not found")
else:
    print(f'User selected {path}')

#os.chdir(path)
files = [f for f in os.listdir(path) if (f.endswith('.tif') or f.endswith('.tiff'))]
files.sort()

print("first file: ", files[0])

# Number of timepoints in folder
number_timepoints = len(files) // z_stack

# TIE QPI
# z_step_m is provided by CLI (in meters)

# Physical parameters

data= {'nu': 512e-9, 'mag': 60, 'px': 108.3e-9, 'NA': 1.4}
# wavelength in meters, magnification, pixel size in meters, numerical aperture

# wave number (by definiton)
data['k'] = 2 * np.pi / data['nu']
# maximal frequency
data['fmax'] = 1 / (2 * max(data['px'] / data['mag'], data['nu'] / (2 * data['NA'])))
# distance between images 500 nm
# distance to most out of focus image 1500 nm
# initialize dz values; will be updated per-stack based on available offsets
data['dzNear']= z_step_m
data['dzFar']= 2 * z_step_m
# correction value for the singularity at the origin
data['sval']= 1
# number of iterations
data['T']= 250
# relative-error tolerance
data['tol'] = 1e-12

# Reconstruction settings
LAMBDA = [2.5e-3]
minRadian = -10
maxRadian = 30
bitsize = 16
maxIntensity = (2 ** bitsize) - 1



# Initialize list to store image filenames
# infer image shape from the first image file
first_img = plt.imread(os.path.join(path, files[0]))
img_shape = first_img.shape
images = np.empty((z_stack, number_timepoints, img_shape[0], img_shape[1]), dtype=np.uint16)


resdir = os.path.join(path, 'results_python')
os.makedirs(resdir, exist_ok=True)

for n in range(number_timepoints):
    print('-------------------------------------------------------')
    print('Phase Imaging via Transport-of-Intensity Approach')
    print('-------------------------------------------------------')
    print('Variations of intracellular density during the cell cycle arise from tip-growth regulation in fission yeast')
    print('-------------------------------------------------------\n')

    for q in range(z_stack):
        i = n * z_stack + q
        # Read the image file
        images[q, n, :, :] = plt.imread(os.path.join(path, files[i]))
        print(n, i)


    # Load images for analysis

    # Define center index and available offsets
    center_idx = z_stack // 2

    # Choose I0 (in-focus). For even z_stack we pick the right-center index.
    I0 = images[center_idx, n, :, :]

    # Determine nearest and farthest symmetric offsets available around center
    max_offset = min(center_idx, z_stack - 1 - center_idx)
    if max_offset < 1:
        raise ValueError(f"z-stack too small ({z_stack}) to compute axial derivatives")

    near_offset = 1
    far_offset = max(2, max_offset) if max_offset >= 2 else max_offset

    # Image indices used
    im_minus_near = images[center_idx - near_offset, n, :, :]
    im_plus_near = images[center_idx + near_offset, n, :, :]

    im_minus_far = images[center_idx - far_offset, n, :, :]
    im_plus_far = images[center_idx + far_offset, n, :, :]

    print('::: Data is loaded!')


    im_plus_far = img_as_float(im_plus_far)
    im_plus_near = img_as_float(im_plus_near)
    im_minus_far = img_as_float(im_minus_far)
    im_minus_near = img_as_float(im_minus_near)
    I0 = img_as_float(I0)

    # axial derivatives (symmetric differences around center)
    y2 = (im_plus_far - im_minus_far) / I0
    y1 = (im_plus_near - im_minus_near) / I0

    # observations indicate which axial derivative is closest and most distant
    data['bNear'] = y1
    data['bFar'] = y2

    # compute dz values used by the reconstruction (half-distance from center to the pair)
    data['dzNear'] = near_offset * z_step_m
    data['dzFar'] = far_offset * z_step_m

    # data dimensions
    data['dims'] = data['bNear'].shape

    #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    #%Reconstruction
    #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    #construct filters
    [data['W_low'], data['W_high']] = genFourierWeights.genFourierWeights(data['dims'][1],data['dims'][0],data['dzNear'],data['mag'], data['nu'], data['fmax'], 5e-1, 3.1416 / 10, True)
    #forward operators (as Fourier multipliers)
    data['tieOtfNear'] = tieOtf.tie_otf(data['dims'][1],data['dims'][0],data['fmax'],data['nu'],data['dzNear'])

    data['tieOtfFar'] = tieOtf.tie_otf(data['dims'][1],data['dims'][0],data['fmax'],data['nu'],data['dzFar'])

    VERBOSE = True
    ###############################
    #  WTIE-TV Reconstruction
    ###############################
    PHI_TIE = reconPhaseTieTvWeightedBatch.recon_phase_tie_tv_weighted_batch(data, LAMBDA, VERBOSE);

    for ii in range(len(LAMBDA)):
        lambda_val = LAMBDA[ii]

        phi =  np.array(PHI_TIE[0][ii])

        # Adjust dynamic range for saved images
        FinalImage = np.uint16((phi + abs(minRadian)) * maxIntensity / (maxRadian - minRadian))

        if write_tiff is None:
            raise ImportError("No TIFF writer available. Install 'tifffile' or 'imageio'.")
        write_tiff(os.path.join(resdir, f'Tie_{n:03d}_{minRadian}_{maxRadian}.tif'), FinalImage)



# Background correction?




