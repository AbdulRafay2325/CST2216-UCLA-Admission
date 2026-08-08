# UCLA Admission Chance Classification

This project is a modularized version of the Week 12 UCLA Neural Networks notebook for the CST2216 Individual Term Project.

The application uses a neural-network classifier to predict whether an applicant's admission chance belongs to the 80% or greater admission-chance class.

The positive classification follows the notebook rule:

`Admit_Chance >= 0.80`

> This application is for educational purposes only and is not an admissions decision system.

## Features

- Loads the Week 12 `Admission.csv` dataset
- Validates required input data
- Converts admission chance into a binary classification target
- Scales numeric features
- Encodes categorical features
- Trains an MLP neural-network classifier
- Uses an 80/20 train/test split
- Reports holdout accuracy
- Estimates admission-class probability
- Includes logging and error handling
- Includes automated tests