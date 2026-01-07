import numpy as np
import pandas as pd
import pickle
import os

dt = 0.00001  # Time step between each point in seconds, i.e., 10 microseconds

class PP_Processor:

    def __init__(self, pp_directory: str, processed_pp_directory: str = "./process_parameters/processed_pp_files",
                 normalized_pp_directory: str = "./process_parameters/normalized_processed_pp_files"):
        """
        Initialize the PP_Processor with the directory containing PP files.

        Args:
            pp_directory: Directory path where PP files are stored (str)
        """
        self.pp_directory = pp_directory
        self.pp_files = [f for f in os.listdir(pp_directory) if f.endswith('.csv')]
        self.num_files = len(self.pp_files)

        self.max_vals = None
        self.min_vals = None

        self.processed_pp_directory = processed_pp_directory
        self.normalized_pp_directory = normalized_pp_directory
        if not os.path.exists(self.processed_pp_directory):
            os.makedirs(self.processed_pp_directory)
        if not os.path.exists(self.normalized_pp_directory):
            os.makedirs(self.normalized_pp_directory)

    def compute_max_min_pp_values(self, parameters=['P', 'V', 'ED']):
        """
        Computes the maximum/minimum values of the process parameters across all files
        so that the computed process parameters can be normalized across all files.

        # Saves the max/min values as a .pkl file

        Returns:
            None

        """
        max_vals = {}
        min_vals = {}

        for file_name in self.pp_files:
            processed_data = self.process_pp_file(file_name)
            for pp in parameters:
                max_val = processed_data[pp].max()
                if pp not in max_vals or max_vals[pp] > max_val:
                    max_vals[pp] = max_val

                min_val = processed_data[pp].min()
                if pp not in min_vals or min_vals[pp] < min_val:
                    min_vals[pp] = min_val

            # Separately check VX/VY together
            max_vxvy_val = max(processed_data['VX'].max(), processed_data['VY'].max())
            if 'VXVY' not in max_vals or max_vxvy_val > max_vals['VXVY']:
                max_vals['VXVY'] = max_vxvy_val

            min_vxvy_val = min(processed_data['VX'].min(), processed_data['VY'].min())
            if 'VXVY' not in min_vals or min_vxvy_val < min_vals['VXVY']:
                min_vals['VXVY'] = min_vxvy_val

        # Now save the dictionary to be used later
        with open('./process_parameters/max_values.pkl', 'wb') as f:
            pickle.dump(max_vals, f)
        with open('./process_parameters/min_values.pkl', 'wb') as f:
            pickle.dump(min_vals, f)
    
    def compute_mean_std_pp_values(self, parameters=['P', 'V', 'ED']):
        """
        Computes the mean and standard deviation of the process parameters across all files
        so that the computed process parameters can be normalized across all files.

        # Saves the mean/std values as a .pkl file

        Returns:
            None

        """
        mean_vals = {}
        std_vals = {}

        file_counts = {}
        for file_name in self.pp_files:
            processed_data = self.process_pp_file(file_name)
            file_counts[file_name] = len(processed_data)

            for pp in parameters:
                if pp not in mean_vals:
                    mean_vals[pp] = {}
                if pp not in std_vals:
                    std_vals[pp] = {}

                mean_val = processed_data[pp].mean()
                std_val = processed_data[pp].std()
                mean_vals[pp][file_name] = mean_val
                std_vals[pp][file_name] = std_val
                
            # Separately check VX/VY together
            
            if 'VXVY' not in mean_vals:
                mean_vals['VXVY'] = {}
            mean_vals['VXVY'][file_name] = processed_data[['VX', 'VY']].stack().mean()

            if 'VXVY' not in std_vals:
                std_vals['VXVY'] = {}
            std_vals['VXVY'][file_name] = processed_data[['VX', 'VY']].stack().std()

        # Now process to get overall mean and std
        for pp in parameters + ['VXVY']:
            total_count = sum(file_counts[file_name] for file_name in self.pp_files)
            overall_mean = sum(mean_vals[pp][file_name] * file_counts[file_name] for file_name in self.pp_files) / total_count
            overall_std = np.sqrt(sum((std_vals[pp][file_name]**2 + (mean_vals[pp][file_name] - overall_mean)**2) * file_counts[file_name] for file_name in self.pp_files) / total_count)

            mean_vals[pp] = overall_mean
            std_vals[pp] = overall_std
        
        # Now save the dictionary to be used later
        with open('./process_parameters/mean_values.pkl', 'wb') as f:
            pickle.dump(mean_vals, f)
        with open('./process_parameters/std_values.pkl', 'wb') as f:
            pickle.dump(std_vals, f)

    def load_max_min_values(self):
        with open('./process_parameters/max_values.pkl', 'rb') as f:
            self.max_vals = pickle.load(f)
        with open('./process_parameters/min_values.pkl', 'rb') as f:
            self.min_vals = pickle.load(f)

    def load_mean_std_values(self):
        with open('./process_parameters/mean_values.pkl', 'rb') as f:
            self.mean_vals = pickle.load(f)
        with open('./process_parameters/std_values.pkl', 'rb') as f:
            self.std_vals = pickle.load(f)

    def process_pp_file(self, file_name: str):
        """
        Process a single PP file.

        Args:
            file_name: Name of the PP file to process (str)

        Returns:
            np.ndarray: Processed data from the PP file
        """
        file_path = os.path.join(self.pp_directory, file_name)
        print(f"Processing file: {file_path}")

        # Read the csv file containing the XYPT data (X position, Y position, Laser Power, Camera Trigger)
        data = pd.read_csv(file_path, names=['X', 'Y', 'P', 'T'])

        # Compute the velocity at each time step
        data['dX'] = data['X'].diff().fillna(0)
        data['dY'] = data['Y'].diff().fillna(0)

        data['VX'] = data['dX'] / dt
        data['VY'] = data['dY'] / dt
        data['V'] = np.sqrt(data['VX']**2 + data['VY']**2)

        # Compute the energy density at each time step (P/V)
        data['ED'] = data['P'] / data['V'].replace(0, np.nan)  # Avoid division by zero
        data['ED'] = data['ED'].fillna(0)  # Replace NaN values with 0

        return data


    def normalize_data(self, data: pd.DataFrame):
        """
        Normalize the data to a 0-1 range.

        Args:
            data: DataFrame containing the data to normalize (pd.DataFrame)

        Returns:
            pd.DataFrame: Normalized data
        """
        normalized_data = data
        for column in ['P', 'V', 'ED']:
            # min_val = self.min_vals[column]
            # max_val = self.max_vals[column]
            # if max_val - min_val != 0:
            #     normalized_data[column] = (normalized_data[column] - min_val) / (max_val - min_val)
            # else:
            #     normalized_data[column] = 0.0  # If all values are the same, set to 0
            mean_val = self.mean_vals[column]
            std_val = self.std_vals[column]
            if std_val != 0:
                normalized_data[column] = 2*np.pi * np.tanh((normalized_data[column] - mean_val) / std_val / 3)
            else:
                normalized_data[column] = 0.0

        # Normalize VX and VY based on joint VX
        # max_val = self.max_vals['VXVY']
        # min_val = self.min_vals['VXVY']
        # for column in ['VX', 'VY']:
        #     if max_val - min_val != 0:
        #         normalized_data[column] = (normalized_data[column] - min_val) / (max_val - min_val)
        #     else:
        #         normalized_data[column] = 0.0
        mean_val = self.mean_vals['VXVY']
        std_val = self.std_vals['VXVY']
        if std_val != 0:
            normalized_data['VX'] = 2*np.pi * np.tanh((normalized_data['VX'] - mean_val) / std_val / 3)
            normalized_data['VY'] = 2*np.pi * np.tanh((normalized_data['VY'] - mean_val) / std_val / 3)
        else:
            normalized_data['VX'] = 0.0
            normalized_data['VY'] = 0.0

        return normalized_data

    def save_data(self, data: pd.DataFrame, output_file: str):
        """
        Save the processed data to a CSV file.

        Args:
            data: DataFrame containing the processed data (pd.DataFrame)
            output_file: Name of the output CSV file (str)

        Returns:
            None
        """
        # Only keep rows where Trigger (T) is > 0
        data = data[data['T'] > 0].copy()

        # Create lag features for the previous 10 timesteps for P, VX, VY, V, and ED
        lag_params = ['P', 'VX', 'VY', 'V', 'ED']
        max_lag = 10
        for param in lag_params:
            for lag in range(1, max_lag + 1):
                data[f'{param}_prev_{lag}'] = data[param].shift(lag)

        # Repalce NaN values (from lagging) with 0
        data.fillna(0, inplace=True)

        data.to_csv(output_file, index=False)
        print(f"Processed data saved to: {output_file}")

    def process_all_pp_files(self):
        """
        Process all PP files in the directory.

        Returns:
            None
        """
        try:
            self.load_mean_std_values()
        except FileNotFoundError:
            print("Mean/std values not found. Please compute them first using compute_mean_std_pp_values().")
            return

        processed_data = {}
        for file_name in self.pp_files:
            processed_data = self.process_pp_file(file_name)
            output_file = os.path.join(self.processed_pp_directory, f"{file_name}")
            self.save_data(processed_data, output_file)

            normalized_data = self.normalize_data(processed_data)
            normalized_output_file = os.path.join(self.normalized_pp_directory, f"normalized_{file_name}")
            self.save_data(normalized_data, normalized_output_file)
        return

class PP_Input_Creator:

    def __init__(self,
                 normalized_pp_directory="./process_parameters/normalized_processed_pp_files",
                 input_directory="./process_parameters/classical_pp_inputs"):
        """
        Initialize the PP_Input_Creator with the directory containing normalized PP files.

        Args:
            normalized_pp_directory: Directory path where normalized PP files are stored (str)
            input_directory: Directory path to save the classical PP inputs (str)
        """
        self.normalized_pp_directory = normalized_pp_directory
        self.pp_files = [f for f in os.listdir(normalized_pp_directory) if f.endswith('.csv')]
        self.input_directory = input_directory
        if not os.path.exists(self.input_directory):
            os.makedirs(self.input_directory)

    def create_classical_inputs(self):
        # Load each normalized PP file and save the relevant columns as numpy arrays
        for file_name in self.pp_files:
            file_path = os.path.join(self.normalized_pp_directory, file_name)
            data = pd.read_csv(file_path)

            # Select relevant columns (all columns except X, Y, T)
            relevant_columns = [col for col in data.columns if col not in ['X', 'Y', 'T']]
            pp_data = data[relevant_columns]

            # Now save the data to a csv file
            output_file = os.path.join(self.input_directory, f"{file_name}")
            pp_data.to_csv(output_file, index=False)
            print(f"Classical input data saved to: {output_file}")

if __name__ == "__main__":
    processor = PP_Processor(pp_directory="./process_parameters/XYPT_commands")
    processor.compute_mean_std_pp_values()
    processor.process_all_pp_files()

    input_creator = PP_Input_Creator()
    input_creator.create_classical_inputs()