import numpy as np
from PIL import Image
import os
import argparse

MELTPOOL_THRESHOLD = 150


def process_layer(layer_num: int, input_dir_path: str, output_dir_path: str):
    """
    Processes all meltpool images for a given layer by extracting a 100x100 region around the
    primary meltpool.

    Args:
        layer_num: The layer number to process (int)
        input_dir_path: The directory containing the raw meltpool images (str)
        output_dir_path: The directory to save the processed images (str)

    Returns:
        None
    """
    print("Processing layer: ", layer_num)

    layer_dir = os.path.join(input_dir_path, f"MIA_L{layer_num:04d}")
    output_layer_dir = os.path.join(output_dir_path, f"Processed_L{layer_num:04d}")

    if not os.path.exists(output_layer_dir):
        os.makedirs(output_layer_dir)

    image_files = [f for f in os.listdir(layer_dir) if f.endswith('.bmp')]

    for image_file in image_files:
        image_path = os.path.join(layer_dir, image_file)
        processed_image = process_image(image_path)
        output_image_path = os.path.join(output_layer_dir, image_file.replace('.bmp', '.png'))
        Image.fromarray(processed_image).save(output_image_path)
    print(f"   ...processed {len(image_files)} images.")

def process_image(image_path):
    """
    Processes a single meltpool image by extracting a 100x100 region around the primary meltpool.
    The primary meltpool is identified as the region where pixel intensity exceeds a certain
    threshold (MELTPOOL_THRESHOLD). If the primary meltpool is near the edge of the image, the
    resulting 100x100 image is padded with zeros to maintain consistent dimensions.

    Args:
        image_path: The file path to the raw meltpool image (str)

    Returns:
        the processed 100x100 image as a numpy array
    """

    image = np.array(Image.open(image_path))  # Load image as numpy array (already grayscale)

    # Find the primary meltpool region
    primary_meltpool = image > MELTPOOL_THRESHOLD

    # Get 100x100 region around the primary meltpool
    coords = np.column_stack(np.where(primary_meltpool))
    if coords.size == 0:
        # No meltpool detected, return a blank image
        processed_image = np.zeros((100, 100), dtype=image.dtype)
        return processed_image

    # Calculate center of meltpool
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    center_y = (y_min + y_max) // 2
    center_x = (x_min + x_max) // 2

    # Define cropping boundaries
    start_y = max(center_y - 50, 0)
    end_y = min(center_y + 50, image.shape[0])
    start_x = max(center_x - 50, 0)
    end_x = min(center_x + 50, image.shape[1])

    cropped_image = image[start_y:end_y, start_x:end_x]

    # Determine if we need to pad and by how much to make it 100x100
    if (end_y - start_y) < 100:
        if start_y == 0:
            pad_y_beginning = 50 - center_y
            pad_y_end = 0
        else:
            pad_y_beginning = 0
            pad_y_end = 50 - (image.shape[0] - center_y)
    else:
        pad_y_beginning = 0
        pad_y_end = 0

    if (end_x - start_x) < 100:
        if start_x == 0:
            pad_x_beginning = 50 - center_x
            pad_x_end = 0
        else:
            pad_x_beginning = 0
            pad_x_end = 50 - (image.shape[1] - center_x)
    else:
        pad_x_beginning = 0
        pad_x_end = 0

    # Actually pad the image
    processed_image = np.pad(cropped_image,
                          ((pad_y_beginning, pad_y_end), (pad_x_beginning, pad_x_end)),
                          mode='constant', constant_values=0)
    return processed_image

if __name__ == "__main__":
    """
    This script processes the raw meltpool images from the MIA dataset. The raw images are grayscale 
    images. We want to extract a 100x100 region around the primary meltpool for 
    each image and save it as a .png file. The primary meltpool is identified as the region where 
    pixel intensity exceeds a certain threshold (MELTPOOL_THRESHOLD). If the primary meltpool is 
    near the edge of the image, we will pad the resulting 100x100 image with zeros to maintain 
    consistent dimensions. The processed images will be saved in a new directory structure under the 
    specified output directory.
    """

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Process meltpool images.")
    parser.add_argument('--input_dir', type=str, help='Directory containing input images', default="../85196AB9232E7202E053245706813DFA2044/In-situ Meas Data/Melt Pool Camera")
    parser.add_argument('--output_dir', type=str, help='Directory to save processed images', default="../processed_images")
    parser.add_argument('--operation', type=str, choices=['layer', 'all'], default='all', help='Operation to perform: process a specific layer or all images')
    parser.add_argument('--layer_num', type=int, help='Layer number to process (required if operation is "layer")')
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    operation = args.operation

    # Get the directories in the input directory
    layer_dirs = os.listdir(input_dir)  # These should be in format MIA_LXXXX

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if operation == 'layer':
        layers_to_process = [args.layer_num]
    elif operation == 'all':
        layers_to_process = []
        for dir_name in layer_dirs:
            if dir_name.startswith("MIA_L"):
                layer_num_to_process = int(dir_name.split("_L")[1])
                layers_to_process.append(layer_num_to_process)
    else:
        raise ValueError("Invalid operation. Must be 'layer' or 'all'.")

    for layer in layers_to_process:
        process_layer(layer, input_dir, output_dir)