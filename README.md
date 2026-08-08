# UCLA Admission Chance Classification

This project is a modularized version of the Week 12 UCLA Neural Networks notebook for the CST2216 Individual Term Project.

The application uses a neural-network classification model to predict whether an applicant belongs to the 80% or greater admission-chance class. Streamlit provides an interactive interface for entering applicant information, reviewing model performance, and estimating the probability of the positive admission-chance class.

The positive classification follows the notebook rule:

```text
Admit_Chance >= 0.80
```

> This application is intended for educational purposes only and is not an admissions decision system.

## Features

- Loads the Week 12 `Admission.csv` dataset
- Validates required columns and applicant input values
- Converts admission chance into a binary classification target
- Uses `Admit_Chance >= 0.80` as the positive class
- Scales numeric features using MinMaxScaler
- One-hot encodes categorical features
- Trains an MLP neural-network classifier
- Uses a reproducible train/test split
- Uses stratification to preserve class distribution
- Reports holdout accuracy
- Displays the number of test records
- Accepts applicant information through a Streamlit form
- Estimates the probability of the positive admission-chance class
- Supports uploading another compatible CSV dataset
- Includes logging and user-friendly error handling
- Includes automated model tests

## Project Structure

```text
ucla-admission-app/
│
├── data/
│   └── Admission.csv
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
│
├── tests/
│   └── test_model.py
│
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

## Dataset

The application uses the Week 12 `Admission.csv` dataset.

The original target variable is:

- `Admit_Chance`

The application converts this continuous admission-chance value into a binary classification target.

Applicants with:

```text
Admit_Chance >= 0.80
```

are assigned to the positive class.

The model uses the following features:

- `GRE_Score`
- `TOEFL_Score`
- `University_Rating`
- `SOP`
- `LOR`
- `CGPA`
- `Research`

The dataset is stored at:

```text
data/Admission.csv
```

A compatible CSV file can also be uploaded through the Streamlit application.

## Model

The application uses an MLPClassifier neural network from scikit-learn.

The preprocessing steps and neural-network classifier are combined into a single scikit-learn Pipeline.

### Numeric Features

The following features are treated as numeric:

- `GRE_Score`
- `TOEFL_Score`
- `SOP`
- `LOR`
- `CGPA`

Numeric features are scaled using:

```text
MinMaxScaler
```

Scaling helps place the numeric variables on comparable ranges before they are passed to the neural network.

### Categorical Features

The following features are treated as categorical:

- `University_Rating`
- `Research`

Categorical variables are processed using:

```text
OneHotEncoder
```

The encoder is configured to handle previously unseen categories without causing the application to fail.

### Neural Network

The classification model uses:

```text
MLPClassifier
```

The neural network contains two hidden layers:

```text
8 neurons
4 neurons
```

The model also uses:

- Batch size of 32
- Maximum of 800 training iterations
- Early stopping
- Fixed random state for reproducibility

## Training and Evaluation

The dataset is divided into:

- 80% training data
- 20% testing data

The split is stratified so that the positive and negative admission classes are represented proportionally in both training and testing datasets.

A fixed random state is used to make the experiment reproducible.

The model is evaluated using:

- Holdout Accuracy

The application also displays:

- Number of test records

The trained model produces a probability for the positive admission-chance class.

## Installation

Follow these steps from the `ucla-admission-app` folder.

### 1. Open the project in VS Code

Open the `ucla-admission-app` folder in Visual Studio Code.

### 2. Open a terminal

In VS Code, select:

**Terminal → New Terminal**

Check the current location with:

```powershell
Get-Location
```

The path should end with:

```text
ucla-admission-app
```

If necessary, move into the project folder:

```powershell
cd .\ucla-admission-app
```

### 3. Create a virtual environment

Run:

```powershell
python -m venv .venv
```

This creates an isolated Python environment for the project.

### 4. Activate the virtual environment

On Windows PowerShell, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, the terminal should look similar to:

```text
(.venv) PS C:\...\ucla-admission-app>
```

### 5. Install the required packages

Run:

```powershell
python -m pip install -r requirements.txt
```

The required packages include:

- Streamlit
- pandas
- scikit-learn
- pytest

## Run the Tests

The project includes automated tests for model training and prediction.

From the `ucla-admission-app` folder, run:

```powershell
python -m pytest -v
```

A successful test run should display:

```text
PASSED
```

The tests verify that:

- The real `Admission.csv` dataset can be used for training
- The neural-network model trains successfully
- The prediction belongs to a valid classification class
- The predicted probability remains between 0 and 1
- Holdout accuracy remains within a valid range
- Test records are successfully generated

## Run the Application

Make sure the dataset exists at:

```text
data/Admission.csv
```

Then start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Streamlit will start a local web server.

The application will normally open automatically at:

```text
http://localhost:8501
```

If the browser does not open automatically, copy the local URL displayed in the terminal and open it manually.

To stop the application, return to the terminal and press:

```text
Ctrl + C
```

## How to Use

1. Start the Streamlit application.
2. The bundled Week 12 `Admission.csv` dataset loads automatically.
3. Review the displayed:
   - Holdout Accuracy
   - Number of Test Records
4. Enter applicant information in the form.
5. Provide values for:
   - GRE score
   - TOEFL score
   - University rating
   - Statement of Purpose rating
   - Recommendation rating
   - CGPA
   - Research experience
6. Click **Estimate Admission Class**.
7. The application displays the estimated probability of belonging to the 80% or greater admission-chance class.

A different compatible `Admission.csv` file can also be uploaded using the CSV uploader.

## Input Validation

The application validates the dataset before training and prediction.

Validation includes:

- Checking for all required columns
- Ensuring feature values are numeric
- Rejecting missing required values
- Validating GRE score ranges
- Validating university ratings
- Validating CGPA values
- Ensuring research experience is represented using valid binary values
- Ensuring the target produces both classification classes

If invalid data is provided, the application displays a user-friendly error message instead of terminating unexpectedly.

## Error Handling and Logging

The application uses Python logging to record model-training information and application errors.

If an unexpected problem occurs, Streamlit displays an understandable error message to the user instead of exposing an uncontrolled application failure.

This helps make the application more robust and maintainable.

## Deployment

This project is designed to be deployed using Streamlit Community Cloud.

To deploy the application:

1. Publish the project to a GitHub repository.
2. Make sure the repository contains:
   - `app.py`
   - `requirements.txt`
   - `data/Admission.csv`
   - `src/`
   - `tests/`
   - `README.md`
3. Open Streamlit Community Cloud.
4. Connect your GitHub account.
5. Select the GitHub repository for this project.
6. Select the `main` branch.
7. Use the following file as the Streamlit application entry point:

```text
app.py
```

8. Deploy the application.
9. Open the public Streamlit URL.
10. Test the application in a signed-out or private browser window to confirm that it is publicly accessible and functioning correctly.

## Educational Use

This project was developed for the CST2216 Individual Term Project.

The model output represents an educational machine-learning classification exercise. The predicted admission-class probability should not be interpreted as an actual UCLA admission decision or used for real admissions decisions.
