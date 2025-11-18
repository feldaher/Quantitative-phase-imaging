#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flexible TIE (Transport of Intensity Equation) reconstruction script.
Supports arbitrary number of z-planes with command-line configuration.

Created on Tue Aug  6 12:29:58 2024
Modified: Nov 18 2025 - Added flexible z-stack support

@author: Francois El-Daher
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.optimize import curve_fit
import reconPhaseTieTvWeightedBatch
import genFourierWeights
import tieOtf
from skimage import img_as_float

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


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='TIE phase reconstruction from z-stack brightfield microscopy images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input-dir', '-i',
        type=str,
        required=True,
        help='Input directory containing TIFF z-stack images'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='Output directory for results (default: <input-dir>/results_python)'
    )
    
    parser.add_argument(
        '--z-planes', '-z',
        type=int,
        required=True,
        help='Number of z-planes per stack (must be >= 3)'
    )
    
    parser.add_argument(
        '--z-step', '-s',
        type=float,
        required=True,
        help='Distance between adjacent z-planes in micrometers (µm)'
    )
    
    parser.add_argument(
        '--wavelength',
        type=float,
        default=512e-9,
        help='Illumination wavelength in meters'
    )
    
    parser.add_argument(
        '--magnification',
        type=float,
        default=60.0,
        help='Microscope magnification'
    )
    
    parser.add_argument(
        '--pixel-size',
        type=float,
        default=108.3e-9,
        help='Camera pixel size in meters'
    )
    
    parser.add_argument(
        '--na',
        type=float,
        default=1.4,
        help='Numerical aperture of objective'
    )
    
    parser.add_argument(
        '--lambda-tv',
        type=float,
        default=2.5e-3,
        help='TV regularization parameter'
    )
    
    parser.add_argument(
        '--iterations',
        type=int,
        default=250,
        help='Number of iterations for reconstruction'
    )
    
    parser.add_argument(
        '--min-radian',
        type=float,
        default=-10.0,
        help='Minimum phase value for output scaling (radians)'
    )
    
    parser.add_argument(
        '--max-radian',
        type=float,
        default=30.0,
        help='Maximum phase value for output scaling (radians)'
    )
    
    parser.add_argument(
        '--bitsize',
        type=int,
        default=16,
        help='Bit depth for output images'
    )
    
    parser.add_argument(
        '--near-offset',
        type=int,
        default=1,
        help='Offset from center for near axial derivative (default: 1)'
    )
    
    parser.add_argument(
        '--far-offset',
        type=int,
        default=None,
        help='Offset from center for far axial derivative (default: auto-select)'
    )
    
    parser.add_argument(
        '--channel-filter',
        type=str,
        default="Brightfield",
        help='Filter filenames by channel name (e.g., "Brightfield" to only process brightfield images)'
    )
    
    return parser.parse_args()


def select_z_offsets(z_planes, near_offset, far_offset=None):
    """
    Select appropriate offsets for near and far axial derivatives.
    
    Parameters
    ----------
    z_planes : int
        Total number of z-planes in stack
    near_offset : int
        Requested offset for near derivative
    far_offset : int or None
        Requested offset for far derivative (None = auto-select)
    
    Returns
    -------
    center_idx : int
        Index of center (in-focus) plane
    near_offset : int
        Validated near offset
    far_offset : int
        Validated far offset
    """
    center_idx = z_planes // 2
    max_offset = min(center_idx, z_planes - 1 - center_idx)
    
    if max_offset < 1:
        raise ValueError(f"z-planes too small ({z_planes}). Need at least 3 planes.")
    
    # Validate near offset
    if near_offset < 1 or near_offset > max_offset:
        raise ValueError(f"near-offset must be between 1 and {max_offset}")
    
    # Auto-select or validate far offset
    if far_offset is None:
        # Auto-select: use offset 2 if available, otherwise max available
        far_offset = min(2, max_offset) if max_offset >= 2 else max_offset
        if far_offset == near_offset and max_offset > near_offset:
            far_offset = near_offset + 1
    else:
        if far_offset < 1 or far_offset > max_offset:
            raise ValueError(f"far-offset must be between 1 and {max_offset}")
        if far_offset <= near_offset:
            raise ValueError(f"far-offset ({far_offset}) must be > near-offset ({near_offset})")
    
    return center_idx, near_offset, far_offset


def compute_axial_derivatives(images, timepoint, center_idx, near_offset, far_offset):
    """
    Compute near and far axial derivatives from z-stack images.
    
    Parameters
    ----------
    images : ndarray
        Image array [z_planes, timepoints, height, width]
    timepoint : int
        Current timepoint index
    center_idx : int
        Index of center plane
    near_offset : int
        Offset for near derivative
    far_offset : int
        Offset for far derivative
    
    Returns
    -------
    I0 : ndarray
        In-focus intensity image (float)
    y1 : ndarray
        Near axial derivative
    y2 : ndarray
        Far axial derivative
    """
    # Extract images at appropriate offsets
    I0 = images[center_idx, timepoint, :, :]
    
    im_minus_near = images[center_idx - near_offset, timepoint, :, :]
    im_plus_near = images[center_idx + near_offset, timepoint, :, :]
    
    im_minus_far = images[center_idx - far_offset, timepoint, :, :]
    im_plus_far = images[center_idx + far_offset, timepoint, :, :]
    
    # Convert to float
    I0 = img_as_float(I0)
    im_plus_near = img_as_float(im_plus_near)
    im_minus_near = img_as_float(im_minus_near)
    im_plus_far = img_as_float(im_plus_far)
    im_minus_far = img_as_float(im_minus_far)
    
    # Compute symmetric finite differences for axial derivatives
    y1 = (im_plus_near - im_minus_near) / I0
    y2 = (im_plus_far - im_minus_far) / I0
    
    return I0, y1, y2


def main():
    """Main execution function."""
    args = parse_arguments()
    
    # Validate and setup paths
    input_dir = os.path.abspath(args.input_dir)
    if not os.path.exists(input_dir):
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)
    
    if args.output_dir is None:
        output_dir = os.path.join(input_dir, 'results_python')
    else:
        output_dir = os.path.abspath(args.output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print('=' * 70)
    print('Phase Imaging via Transport-of-Intensity Approach')
    print('=' * 70)
    print(f'Input directory:  {input_dir}')
    print(f'Output directory: {output_dir}')
    print(f'Z-planes:         {args.z_planes}')
    print(f'Z-step:           {args.z_step} µm ({args.z_step * 1e-6} m)')
    if args.channel_filter:
        print(f'Channel filter:   "{args.channel_filter}"')
    print('=' * 70)
    
    # Convert z-step to meters
    z_step_m = args.z_step * 1e-6
    
    # Get list of TIFF files with optional channel filtering
    files = [f for f in os.listdir(input_dir) if f.endswith(('.tif', '.tiff'))]
    
    # Apply channel filter if specified
    if args.channel_filter:
        files = [f for f in files if args.channel_filter in f]
        if len(files) == 0:
            print(f'ERROR: No TIFF files found with "{args.channel_filter}" in filename')
            sys.exit(1)
    
    files.sort()
    
    if len(files) == 0:
        print("ERROR: No TIFF files found in input directory")
        sys.exit(1)
    
    print(f'\nFound {len(files)} TIFF files')
    print(f'First file: {files[0]}')
    
    # Calculate number of timepoints
    number_timepoints = len(files) // args.z_planes
    if len(files) % args.z_planes != 0:
        print(f"WARNING: Number of files ({len(files)}) is not evenly divisible by z-planes ({args.z_planes})")
        print(f"Will process {number_timepoints} complete stacks, ignoring {len(files) % args.z_planes} extra files")
    
    if number_timepoints == 0:
        print(f"ERROR: Not enough files for even one complete z-stack")
        sys.exit(1)
    
    print(f'Number of timepoints: {number_timepoints}\n')
    
    # Determine z-plane offsets
    center_idx, near_offset, far_offset = select_z_offsets(
        args.z_planes, args.near_offset, args.far_offset
    )
    
    dzNear = near_offset * z_step_m
    dzFar = far_offset * z_step_m
    
    print(f'Z-plane indexing:')
    print(f'  Center (in-focus):  index {center_idx}')
    print(f'  Near pair offsets:  ±{near_offset} (dz = {dzNear*1e6:.3f} µm)')
    print(f'  Far pair offsets:   ±{far_offset} (dz = {dzFar*1e6:.3f} µm)')
    print()
    
    # Infer image shape from first file
    first_img = plt.imread(os.path.join(input_dir, files[0]))
    img_shape = first_img.shape
    print(f'Image shape: {img_shape}')
    
    # Initialize image array
    images = np.empty((args.z_planes, number_timepoints, img_shape[0], img_shape[1]), dtype=np.uint16)
    
    # Setup physical parameters
    data = {
        'nu': args.wavelength,
        'mag': args.magnification,
        'px': args.pixel_size,
        'NA': args.na,
        'dzNear': dzNear,
        'dzFar': dzFar,
        'sval': 1,
        'T': args.iterations,
        'tol': 1e-12
    }
    
    # Compute derived parameters
    data['k'] = 2 * np.pi / data['nu']
    data['fmax'] = 1 / (2 * max(data['px'] / data['mag'], data['nu'] / (2 * data['NA'])))
    
    # Reconstruction settings
    LAMBDA = [args.lambda_tv]
    maxIntensity = (2 ** args.bitsize) - 1
    
    # Check TIFF writer availability
    if write_tiff is None:
        print("ERROR: No TIFF writer available. Install 'tifffile' or 'imageio'.")
        sys.exit(1)
    
    print('\nStarting reconstruction...\n')
    
    # Process each timepoint
    for n in range(number_timepoints):
        print(f'--- Timepoint {n+1}/{number_timepoints} ---')
        
        # Load z-stack for this timepoint
        for q in range(args.z_planes):
            i = n * args.z_planes + q
            images[q, n, :, :] = plt.imread(os.path.join(input_dir, files[i]))
        
        print(f'  Loaded z-stack (files {n*args.z_planes} to {(n+1)*args.z_planes-1})')
        
        # Compute axial derivatives
        I0, y1, y2 = compute_axial_derivatives(
            images, n, center_idx, near_offset, far_offset
        )
        
        data['bNear'] = y1
        data['bFar'] = y2
        data['dims'] = data['bNear'].shape
        
        # Construct filters (only needs to be done once, but keeping structure for now)
        [data['W_low'], data['W_high']] = genFourierWeights.genFourierWeights(
            data['dims'][1], data['dims'][0], data['dzNear'],
            data['mag'], data['nu'], data['fmax'], 5e-1, 3.1416 / 10, True
        )
        
        # Forward operators (as Fourier multipliers)
        data['tieOtfNear'] = tieOtf.tie_otf(
            data['dims'][1], data['dims'][0], data['fmax'], data['nu'], data['dzNear']
        )
        data['tieOtfFar'] = tieOtf.tie_otf(
            data['dims'][1], data['dims'][0], data['fmax'], data['nu'], data['dzFar']
        )
        
        # WTIE-TV Reconstruction
        print(f'  Running reconstruction...')
        PHI_TIE = reconPhaseTieTvWeightedBatch.recon_phase_tie_tv_weighted_batch(
            data, LAMBDA, False  # Set VERBOSE=False to reduce output
        )
        
        # Save results
        for ii in range(len(LAMBDA)):
            phi = np.array(PHI_TIE[0][ii])
            
            # Adjust dynamic range for saved images
            FinalImage = np.uint16(
                (phi + abs(args.min_radian)) * maxIntensity / (args.max_radian - args.min_radian)
            )
            
            output_filename = f'Tie_{n:03d}_{args.min_radian}_{args.max_radian}.tif'
            output_path = os.path.join(output_dir, output_filename)
            write_tiff(output_path, FinalImage)
            
            print(f'  Saved: {output_filename}')
    
    print('\n' + '=' * 70)
    print(f'Reconstruction complete! Results saved to: {output_dir}')
    print('=' * 70)


if __name__ == '__main__':
    main()
