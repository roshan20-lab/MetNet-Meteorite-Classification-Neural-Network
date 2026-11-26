# MetNet - Meteorite Classification Neural Network

## Overview
This project involves developing and training a **Feedforward Neural Network (FNN)** to classify meteorite samples based on their spectral data. 
The project leverages PyTorch for deep learning, with data preprocessing and visualization tools such as NumPy, pandas, and Matplotlib.

The model predicts meteorite groups, assisting in the categorization of unknown samples based on their spectral reflectance data.


## Requirements
To run this project, ensure you have the following:

-Python version: 3.11.5

-Pytorch version: 2.4.1+cu124

-scikit-learn version: 1.3.0

-Pandas version: 2.0.3

-NumPy version: 1.24.3

-Matplotlib version: 3.7.2

-Seaborn version: 0.12.2



## Dataset
The dataset consists of spectral reflectance data for various meteorite samples, provided in an Excel file (`Met_Dat.xlsx`). 
Data is preprocessed to normalize reflectance values and encode labels for the classification task.



## How to Run
1. Run the Met_Class_Program.py
2. Give the Path of your excel file with spectra data.
3. Give the Path of your model pth file.

For Example You have to keep the Format of Excel as given in Samples.xlsx

## Acknowledgements
- Spectral data provided by RELAB, C-TAPE, PSRL(PRL).
- Tutorials and resources on PyTorch and deep learning.
- Planertary Remote Sensing Lab, Physical Research Laboratory, Ahmedabad

Please cite my paper if you are using this model and information-

Nath, R., Mali, S., Denesh, K., Panwar, N., Verma, A. J., Kumar, A., Mahajan, R. R., Basu Sarbadhikari, A., Varela,
M. E., Ehgamberdiev, S. A., Kapadia, T., and Srivastava, N. (2025). Classifying meteorites with MetNet: A deep
learning approach using reflectance spectroscopy. Meteoritics & Planetary Science, 60(5), 1063–1072. Wiley.
https://doi.org/10.1111/maps.14342.

It's is reccomended to create a virtual environment to run the code to avoid conflict with your base versions of python packages.
