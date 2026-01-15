import numpy as np
from PIL import Image
import os
import argparse

def process_layer(layer_num: int, input_dir: str, output_dir: str):
    layer_dir = os.path.join(input_dir, f"MIA_L{layer_num:04d}")
    output_layer_dir = os.path.join(output_dir, f"Processed_L{layer_num:04d}")

    if not os.path.exists(output_layer_dir):
        os.makedirs(output_layer_dir)

    image_files = [f for f in os.listdir(layer_dir) if f.endswith('.bmp')]

    print(len(image_files))


def process_image():
    pass

if __name__ == "__main__":

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Process meltpool images.")
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing input images', default="../85196AB9232E7202E053245706813DFA2044/In-situ Meas Data/Melt Pool Camera")
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save processed images', default="../processed_images")
    parser.add_argument('--operation', type=str, required=True, choices=['layer', 'all'], default='all', help='Operation to perform: process a specific layer or all images')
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
                layer_num = int(dir_name.split("_L")[1])
                layers_to_process.append(layer_num)

    for layer in layers_to_process:
        process_layer(layer)