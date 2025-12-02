import numpy as np
from PIL import Image
import os
import pandas as pd

def generate_ground_truth(meltpool_dir, ground_truth_dir):
    """
    Gets the area of the meltpool images (as a fraction of the total image size)
    and saves them as ground truth CSV files.

    Args:
        meltpool_dir: Directory containing meltpool images
        ground_truth_dir: Directory to save ground truth CSV files

    Returns:
        None
    """
    if not os.path.exists(ground_truth_dir):
        os.makedirs(ground_truth_dir)

    meltpool_files = os.listdir(meltpool_dir)

    ground_truth_data = []
    for file in meltpool_files:
        image_number = int(file.split('_')[-1].split('.')[0])  # assuming filename format 'meltpool_layerxxxx_yyy.png'
        image_path = os.path.join(meltpool_dir, file)
        image = Image.open(image_path)
        image_array = np.array(image)

        # Binarize the image: meltpool pixels are assumed to be brighter than a threshold
        threshold = 64
        binary_image = (image_array > threshold).astype(np.uint8)

        # Calculate meltpool area as a fraction of total image size
        meltpool_area = np.sum(binary_image)
        total_area = binary_image.size
        meltpool_fraction = meltpool_area / total_area

        ground_truth_data.append((image_number, meltpool_fraction))

    # Save ground truth data to CSV
    ground_truth_data = np.array(sorted(ground_truth_data, key=lambda x: x[0]))[:, 1]  # sort by image number
    ground_truth_df = pd.DataFrame(ground_truth_data, columns=['meltpool_fraction'])

    layer_num = meltpool_dir.strip('/').split('/')[-1]
    ground_truth_file = os.path.join(ground_truth_dir, f'ground_truth_{layer_num}.csv')
    ground_truth_df.to_csv(ground_truth_file, index=False)
    print("Saved ground truth to:", ground_truth_file)

if __name__ == '__main__':

    images_dir = "meltpool_images/"
    for layer_folder in os.listdir(images_dir):
        if os.path.isdir(os.path.join(images_dir, layer_folder)):
            meltpool_layer_dir = os.path.join(images_dir, layer_folder)
            ground_truth_output_dir = "ground_truth"
            generate_ground_truth(meltpool_layer_dir, ground_truth_output_dir)