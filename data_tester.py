import unittest
from meltpool_predictor import MachineParameterDataset
import pickle
import pandas as pd
import numpy as np
from PIL import Image
import torch
from unet import ConvAutoencoder
from utils import load_model
import matplotlib.pyplot as plt

PP_TO_USE = ['P', 'dX', 'dY', 'VX', 'VY', 'V', 'AX', 'AY', 'A', 'ED']  # Process parameters to use

class TestProcessParameters(unittest.TestCase):

    def setUp(self) -> None:
        self.dataset = MachineParameterDataset(
            mmap_location="./process_parameters/train_data.mmap",
            index_location="./process_parameters/train_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/train_latent_vectors.pt"
            )

        self.valdataset = MachineParameterDataset(
            mmap_location="./process_parameters/val_data.mmap",
            index_location="./process_parameters/val_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/val_latent_vectors.pt"
        )

        self.testdataset = MachineParameterDataset(
            mmap_location="./process_parameters/test_data.mmap",
            index_location="./process_parameters/test_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/test_latent_vectors.pt"
        )

        with open("./process_parameters/pp_min_max_values.pkl", "rb") as f:
            pp_min_max = pickle.load(f)
        self.pp_min = pp_min_max['min_values']
        self.pp_max = pp_min_max['max_values']

        with open("./process_parameters/train_data_index_map.pkl", "rb") as f:
            self.index_map = pickle.load(f)
        with open("./process_parameters/val_data_index_map.pkl", "rb") as f:
            self.val_index_map = pickle.load(f)
        with open("./process_parameters/test_data_index_map.pkl", "rb") as f:
            self.test_index_map = pickle.load(f)

        self.decoder = ConvAutoencoder(in_channels=1, latent_dim=512)
        load_model(self.decoder, "models/autoencoder_best_BCE512.pth")

    def test_datapoint0(self):
        pp, latent = self.dataset.__getitem__(0)
        layer, img_num, indx = self.index_map[0]

        # Open the corresponding process parameter data file
        xypt_file = f"./process_parameters/XYPT_commands/T500_3D_Scan_Strategies_fused_layer{layer:04d}.csv"
        pp_data = pd.read_csv(xypt_file, names=['X', 'Y', 'P', 'T'])

        # Compute the position change
        pp_data['dX'] = pp_data['X'].diff().fillna(0)
        pp_data['dY'] = pp_data['Y'].diff().fillna(0)

        dt = 0.00001  # time interval between data points in seconds
        pp_data['VX'] = pp_data['dX'] / dt
        pp_data['VY'] = pp_data['dY'] / dt
        pp_data['V'] = np.sqrt(pp_data['VX'] ** 2 + pp_data['VY'] ** 2)

        # Compute the acceleration at each time step
        pp_data['AX'] = pp_data['VX'].diff().fillna(0) / dt
        pp_data['AY'] = pp_data['VY'].diff().fillna(0) / dt
        pp_data['A'] = np.sqrt(pp_data['AX'] ** 2 + pp_data['AY'] ** 2)

        # Compute the energy density at each time step (P/V)
        pp_data['ED'] = pp_data['P'] / pp_data['V'].replace(0, np.nan)  # Avoid division by zero
        pp_data['ED'] = pp_data['ED'].fillna(0)  # Replace NaN values with 0

        # get index of rows with T != 0 (i.e. column 4)
        trigger_index = pp_data.index[pp_data['T'] != 0].tolist()[img_num]

        # Get the process parameters at that index and the previous 49 indices
        if trigger_index < 49:
            relevant_pp = pp_data.iloc[0:trigger_index + 1]
        else:
            relevant_pp = pp_data.iloc[trigger_index - 49:trigger_index + 1]
        relevant_pp = relevant_pp[PP_TO_USE]

        # Now verify that the pp values and relevant_pp values match after normalization
        for i, param in enumerate(PP_TO_USE):
            for j in range(len(relevant_pp)):
                expected_value = (relevant_pp.iloc[j][param] - self.pp_min[param]) / (self.pp_max[param] - self.pp_min[param])
                self.assertAlmostEqual(pp[j][i].item(), expected_value, delta=0.0001,
                                       msg=f"Mismatch in parameter {param} at index {j} for data point 0")

        # Now check the image for datapoint 0
        # Load the image from ../processed_images/frame00001.png
        expected_image = Image.open("./processed_images/frame00001.png")

        # Convert the latent image to a full image using the decoder
        self.decoder.eval()
        with torch.no_grad():
            latent = latent.unsqueeze(0)  # add batch and channel dimensions
            reconstructed_image = self.decoder.decode(latent)
            reconstructed_image = reconstructed_image.squeeze().numpy()  # remove batch and channel dimensions

        # Convert reconstructed_image to PIL Image for comparison
        reconstructed_image_pil = Image.fromarray((reconstructed_image * 255).astype(np.uint8))

        # Plot both images to visually inspect
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(expected_image, cmap='gray')
        axs[0].set_title('Expected Image')
        axs[1].imshow(reconstructed_image_pil, cmap='gray')
        axs[1].set_title('Reconstructed Image from Latent')
        plt.show()

        is_same = input("Do the images look the same? (y/n): ")
        self.assertEqual(is_same.lower(), 'y', "The reconstructed image does not match the expected image.")

    def test_datapoint86521(self):
        pp, latent = self.dataset.__getitem__(86521)
        layer, img_num, indx = self.index_map[86521]

        print(layer, img_num)

        # Open the corresponding process parameter data file
        xypt_file = f"./process_parameters/XYPT_commands/T500_3D_Scan_Strategies_fused_layer{layer:04d}.csv"
        pp_data = pd.read_csv(xypt_file, names=['X', 'Y', 'P', 'T'])

        # Compute the position change
        pp_data['dX'] = pp_data['X'].diff().fillna(0)
        pp_data['dY'] = pp_data['Y'].diff().fillna(0)

        dt = 0.00001  # time interval between data points in seconds
        pp_data['VX'] = pp_data['dX'] / dt
        pp_data['VY'] = pp_data['dY'] / dt
        pp_data['V'] = np.sqrt(pp_data['VX'] ** 2 + pp_data['VY'] ** 2)

        # Compute the acceleration at each time step
        pp_data['AX'] = pp_data['VX'].diff().fillna(0) / dt
        pp_data['AY'] = pp_data['VY'].diff().fillna(0) / dt
        pp_data['A'] = np.sqrt(pp_data['AX'] ** 2 + pp_data['AY'] ** 2)

        # Compute the energy density at each time step (P/V)
        pp_data['ED'] = pp_data['P'] / pp_data['V'].replace(0, np.nan)  # Avoid division by zero
        pp_data['ED'] = pp_data['ED'].fillna(0)  # Replace NaN values with 0

        # get index of rows with T != 0 (i.e. column 4)
        trigger_index = pp_data.index[pp_data['T'] != 0].tolist()[img_num ]

        # Get the process parameters at that index and the previous 49 indices
        if trigger_index < 49:
            relevant_pp = pp_data.iloc[0:trigger_index + 1]
        else:
            relevant_pp = pp_data.iloc[trigger_index - 49:trigger_index + 1]
        relevant_pp = relevant_pp[PP_TO_USE]

        # Now verify that the pp values and relevant_pp values match after normalization
        for i, param in enumerate(PP_TO_USE):
            for j in range(len(relevant_pp)):
                expected_value = (relevant_pp.iloc[j][param] - self.pp_min[param]) / (self.pp_max[param] - self.pp_min[param])
                self.assertAlmostEqual(pp[j][i].item(), expected_value, delta=0.0001,
                                       msg=f"Mismatch in parameter {param} at index {j} for data point 0")

        # Now check the image for datapoint 0
        # Load the image from ../processed_images/frame01631.png
        expected_image = Image.open("./processed_images/frame01631.png")

        # Convert the latent image to a full image using the decoder
        self.decoder.eval()
        with torch.no_grad():
            latent = latent.unsqueeze(0)  # add batch and channel dimensions
            reconstructed_image = self.decoder.decode(latent)
            reconstructed_image = reconstructed_image.squeeze().numpy()  # remove batch and channel dimensions

        # Convert reconstructed_image to PIL Image for comparison
        reconstructed_image_pil = Image.fromarray((reconstructed_image * 255).astype(np.uint8))

        # Plot both images to visually inspect
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(expected_image, cmap='gray')
        axs[0].set_title('Expected Image')
        axs[1].imshow(reconstructed_image_pil, cmap='gray')
        axs[1].set_title('Reconstructed Image from Latent')
        plt.show()

        is_same = input("Do the images look the same? (y/n): ")
        self.assertEqual(is_same.lower(), 'y', "The reconstructed image does not match the expected image.")

    def test_valdatapoint2782(self):
        pp, latent = self.valdataset.__getitem__(2782)
        layer, img_num, indx = self.val_index_map[2782]

        print(layer, img_num)

        # Open the corresponding process parameter data file
        xypt_file = f"./process_parameters/XYPT_commands/T500_3D_Scan_Strategies_fused_layer{layer:04d}.csv"
        pp_data = pd.read_csv(xypt_file, names=['X', 'Y', 'P', 'T'])

        # Compute the position change
        pp_data['dX'] = pp_data['X'].diff().fillna(0)
        pp_data['dY'] = pp_data['Y'].diff().fillna(0)

        dt = 0.00001  # time interval between data points in seconds
        pp_data['VX'] = pp_data['dX'] / dt
        pp_data['VY'] = pp_data['dY'] / dt
        pp_data['V'] = np.sqrt(pp_data['VX'] ** 2 + pp_data['VY'] ** 2)

        # Compute the acceleration at each time step
        pp_data['AX'] = pp_data['VX'].diff().fillna(0) / dt
        pp_data['AY'] = pp_data['VY'].diff().fillna(0) / dt
        pp_data['A'] = np.sqrt(pp_data['AX'] ** 2 + pp_data['AY'] ** 2)

        # Compute the energy density at each time step (P/V)
        pp_data['ED'] = pp_data['P'] / pp_data['V'].replace(0, np.nan)  # Avoid division by zero
        pp_data['ED'] = pp_data['ED'].fillna(0)  # Replace NaN values with 0

        # get index of rows with T != 0 (i.e. column 4)
        trigger_index = pp_data.index[pp_data['T'] != 0].tolist()[img_num]

        # Get the process parameters at that index and the previous 49 indices
        if trigger_index < 49:
            relevant_pp = pp_data.iloc[0:trigger_index + 1]
        else:
            relevant_pp = pp_data.iloc[trigger_index - 49:trigger_index + 1]
        relevant_pp = relevant_pp[PP_TO_USE]

        # Now verify that the pp values and relevant_pp values match after normalization
        for i, param in enumerate(PP_TO_USE):
            for j in range(len(relevant_pp)):
                expected_value = (relevant_pp.iloc[j][param] - self.pp_min[param]) / (self.pp_max[param] - self.pp_min[param])
                self.assertAlmostEqual(pp[j][i].item(), expected_value, delta=0.0001,
                                       msg=f"Mismatch in parameter {param} at index {j} for data point 0")

        # Now check the image for datapoint 0
        # Load the image from ../processed_images/frame00001.png
        expected_image = Image.open("./processed_images/frame02306.png")

        # Convert the latent image to a full image using the decoder
        self.decoder.eval()
        with torch.no_grad():
            latent = latent.unsqueeze(0)  # add batch and channel dimensions
            reconstructed_image = self.decoder.decode(latent)
            reconstructed_image = reconstructed_image.squeeze().numpy()  # remove batch and channel dimensions

        # Convert reconstructed_image to PIL Image for comparison
        reconstructed_image_pil = Image.fromarray((reconstructed_image * 255).astype(np.uint8))

        # Plot both images to visually inspect
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(expected_image, cmap='gray')
        axs[0].set_title('Expected Image')
        axs[1].imshow(reconstructed_image_pil, cmap='gray')
        axs[1].set_title('Reconstructed Image from Latent')
        plt.show()

        is_same = input("Do the images look the same? (y/n): ")
        self.assertEqual(is_same.lower(), 'y', "The reconstructed image does not match the expected image.")

    def test_testdatapoint18862(self):
        pp, latent = self.testdataset.__getitem__(18862)
        layer, img_num, indx = self.test_index_map[18862]

        print(layer, img_num)

        # Open the corresponding process parameter data file
        xypt_file = f"./process_parameters/XYPT_commands/T500_3D_Scan_Strategies_fused_layer{layer:04d}.csv"
        pp_data = pd.read_csv(xypt_file, names=['X', 'Y', 'P', 'T'])

        # Compute the position change
        pp_data['dX'] = pp_data['X'].diff().fillna(0)
        pp_data['dY'] = pp_data['Y'].diff().fillna(0)

        dt = 0.00001  # time interval between data points in seconds
        pp_data['VX'] = pp_data['dX'] / dt
        pp_data['VY'] = pp_data['dY'] / dt
        pp_data['V'] = np.sqrt(pp_data['VX'] ** 2 + pp_data['VY'] ** 2)

        # Compute the acceleration at each time step
        pp_data['AX'] = pp_data['VX'].diff().fillna(0) / dt
        pp_data['AY'] = pp_data['VY'].diff().fillna(0) / dt
        pp_data['A'] = np.sqrt(pp_data['AX'] ** 2 + pp_data['AY'] ** 2)

        # Compute the energy density at each time step (P/V)
        pp_data['ED'] = pp_data['P'] / pp_data['V'].replace(0, np.nan)  # Avoid division by zero
        pp_data['ED'] = pp_data['ED'].fillna(0)  # Replace NaN values with 0

        # get index of rows with T != 0 (i.e. column 4)
        trigger_index = pp_data.index[pp_data['T'] != 0].tolist()[img_num]

        # Get the process parameters at that index and the previous 49 indices
        if trigger_index < 49:
            relevant_pp = pp_data.iloc[0:trigger_index + 1]
        else:
            relevant_pp = pp_data.iloc[trigger_index - 49:trigger_index + 1]
        relevant_pp = relevant_pp[PP_TO_USE]

        # Now verify that the pp values and relevant_pp values match after normalization
        for i, param in enumerate(PP_TO_USE):
            for j in range(len(relevant_pp)):
                expected_value = (relevant_pp.iloc[j][param] - self.pp_min[param]) / (self.pp_max[param] - self.pp_min[param])
                self.assertAlmostEqual(pp[j][i].item(), expected_value, delta=0.0001,
                                       msg=f"Mismatch in parameter {param} at index {j} for data point 0")

        # Now check the image for datapoint 0
        # Load the image from ../processed_images/frame00001.png
        expected_image = Image.open("./processed_images/frame01809.png")

        # Convert the latent image to a full image using the decoder
        self.decoder.eval()
        with torch.no_grad():
            latent = latent.unsqueeze(0)  # add batch and channel dimensions
            reconstructed_image = self.decoder.decode(latent)
            reconstructed_image = reconstructed_image.squeeze().numpy()  # remove batch and channel dimensions

        # Convert reconstructed_image to PIL Image for comparison
        reconstructed_image_pil = Image.fromarray((reconstructed_image * 255).astype(np.uint8))

        # Plot both images to visually inspect
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(expected_image, cmap='gray')
        axs[0].set_title('Expected Image')
        axs[1].imshow(reconstructed_image_pil, cmap='gray')
        axs[1].set_title('Reconstructed Image from Latent')
        plt.show()

        is_same = input("Do the images look the same? (y/n): ")
        self.assertEqual(is_same.lower(), 'y', "The reconstructed image does not match the expected image.")

class TestLatentVectors(unittest.TestCase):

    def setUp(self):
        self.model = ConvAutoencoder(in_channels=1, latent_dim=512)
        load_model(self.model, "models/autoencoder_best_BCE512.pth")

    def test_latent_vector_dimensions(self):
        latent_vectors = torch.load("./process_parameters/train_latent_vectors.pt")
        dataset = MachineParameterDataset(
            mmap_location="./process_parameters/train_data.mmap",
            index_location="./process_parameters/train_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/train_latent_vectors.pt"
            )
        num_latent_vectors = latent_vectors.shape[0]
        num_dataset_points = len(dataset)
        self.assertEqual(num_latent_vectors, num_dataset_points,
                         f"Number of train latent vectors ({num_latent_vectors}) does not match number of dataset points ({num_dataset_points})")

        latent_vectors = torch.load("./process_parameters/val_latent_vectors.pt")
        dataset = MachineParameterDataset(
            mmap_location="./process_parameters/val_data.mmap",
            index_location="./process_parameters/val_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/val_latent_vectors.pt"
        )
        num_latent_vectors = latent_vectors.shape[0]
        num_dataset_points = len(dataset)
        self.assertEqual(num_latent_vectors, num_dataset_points,
                         f"Number of val latent vectors ({num_latent_vectors}) does not match number of dataset points ({num_dataset_points})")

        latent_vectors = torch.load("./process_parameters/test_latent_vectors.pt")
        dataset = MachineParameterDataset(
            mmap_location="./process_parameters/test_data.mmap",
            index_location="./process_parameters/test_data_index_map.pkl",
            target_latent_vectors_location="./process_parameters/test_latent_vectors.pt"
        )
        num_latent_vectors = latent_vectors.shape[0]
        num_dataset_points = len(dataset)
        self.assertEqual(num_latent_vectors, num_dataset_points,
                         f"Number of test latent vectors ({num_latent_vectors}) does not match number of dataset points ({num_dataset_points})")

    def test_latent_vector_decodings(self):
        latent_vectors = torch.load("./process_parameters/train_latent_vectors.pt")

        # Choose 10 random indices to test and plot
        test_indices = np.random.choice(latent_vectors.shape[0], size=10, replace=False)

        # Plot the reconstructed images for the selected latent vectors
        fig, axs = plt.subplots(2, 5, figsize=(15, 6))
        axs = axs.flatten()

        for idx in test_indices:
            latent_vector = latent_vectors[idx]
            latent_vector = latent_vector.unsqueeze(0)
            with torch.no_grad():
                reconstructed_image = self.model.decode(latent_vector)
            reconstructed_image = reconstructed_image.squeeze().numpy()
            ax = axs[np.where(test_indices == idx)[0][0]]
            ax.imshow(reconstructed_image, cmap='gray')
            ax.set_title(f'Latent Index: {idx}')
            ax.axis('off')
        plt.tight_layout()
        plt.show()

        self.assertEqual(True, True)


if __name__ == '__main__':
    unittest.main()
