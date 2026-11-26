#!/usr/bin/env python
# coding: utf-8

# In[2]:


import os
import pandas as pd
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Get file paths
file_path = input("Enter the file path (Excel): ")

# Check if the file exists
if not os.path.exists(file_path):
    print("Error: File not found. Please enter a valid file path.")
    exit()  

# Check if it's an Excel file
if file_path.lower().endswith('.xlsx'):
    print("File found and valid.")
    
    # Check if the model exists
    model_path = input("Enter the model path (.pth): ")
    if not os.path.exists(model_path):
        print("Error: Model file not found. Please enter a valid model path.")
        exit()
    
    if not model_path.lower().endswith('.pth'):
        print("Error: The model file must be an .pth file.")
        exit()

    # Load Excel data
    data = pd.read_excel(file_path)
    
    # Extract first column as sample names
    sample_name = data.iloc[:, 0]  # First column is sample name
    sample_ref = data.iloc[:, 1:]  # Remaining columns are spectral data
    
    sample_ref_np = sample_ref.to_numpy()

    # Ensure the number of rows matches the dataset
    num_rows, num_features = sample_ref_np.shape

    if num_features < 22:
        print(f"Error: Expected at least 22 columns for normalization, but found {num_features}.")
        exit()

    sample_norm_ref = np.zeros((num_rows, 216))

    for i in range(num_rows):  
        if sample_ref_np[i, 21] == 0:  # Avoid division by zero
            print(f"Warning: Zero found in column 21 for row {i}. Skipping normalization.")
            continue
        sample_sp = sample_ref_np[i] / sample_ref_np[i, 21]
        sample_norm_ref[i] = np.nan_to_num(sample_sp)  # Replace NaN with zero

    # Normalize new data
    new_normalised_sp = np.array([(spec - np.mean(spec)) / np.std(spec) for spec in sample_norm_ref])

    # Define FeedForwardNN model
    class FeedForwardNN(nn.Module):
        def __init__(self):
            super(FeedForwardNN, self).__init__()
            self.fc1 = nn.Linear(216, 342)
            self.dropout = nn.Dropout(0.183784)
            self.fc2 = nn.Linear(342, 246)
            self.fc3 = nn.Linear(246, 126)
            self.fc4 = nn.Linear(126, 9)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = F.relu(self.fc2(x))
            x = self.dropout(x)
            x = F.relu(self.fc3(x))
            x = self.dropout(x)
            return self.fc4(x)

    # Label encoding dictionary
    label_encoder = {
        'ACA/LOD': 0, 'AUB': 1, 'BRAC/CK/R': 2, 'CM/CR/C2': 3, 'CO/CV': 4, 
        'EH/EL': 5, 'HED': 6, 'IAB/IIAB': 7, 'LL/L/H/URE': 8
    }

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    loaded_model = FeedForwardNN()
    loaded_model.load_state_dict(torch.load(model_path, map_location=device))
    loaded_model.to(device)  # Ensure the model is on the correct device
    loaded_model.eval()

    # Convert data to tensor and move to device
    new_data = torch.tensor(new_normalised_sp, dtype=torch.float32).to(device)

    # Perform inference
    with torch.no_grad():
        new_outputs = loaded_model(new_data)
        _, new_preds = torch.max(new_outputs, 1)

    # Decode labels
    label_decoder = {v: k for k, v in label_encoder.items()}
    predicted = [label_decoder[pred.item()] for pred in new_preds]

    # Add predictions to DataFrame
    data['Predicted Category'] = predicted

    # Display results
    print(data[['Sample','Predicted Category']])
else:
    print("Error: The file must be an Excel file.")


# In[ ]:





# In[ ]:




