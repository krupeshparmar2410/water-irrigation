# Smart Irrigation & Water Optimization

A machine-learning project that predicts the irrigation requirement of a crop using soil and weather information. The project includes data understanding, exploratory data analysis (EDA), preprocessing, feature engineering, model training, model evaluation, and a Streamlit dashboard.

## Project objective

The application accepts the following inputs and predicts the irrigation requirement:

- Soil moisture
- Crop growth stage
- Crop type
- Rainfall (mm)
- Temperature (°C)
- Wind speed (km/h)
- Whether mulching is used

The prediction classes used by the project are **Low**, **Medium**, and **High**.

## Project structure

```text
Smart-Irrigation/
│
├── datasets/
│   └── irrigation_prediction.csv
│
├── models/
│   ├── random_forest_model.joblib
│   ├── scaler.pkl
│   ├── features.pkl
│   ├── label_encoder.pkl
│   └── onehot_encoding.pkl
│
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
│
├── dashboard/
│   └── app/
│       └── streamlit
│           └── app.py
│
├── requirements.txt
└── README.md
```

> Update the folder or file names in this tree if your actual project uses a different layout.

## Technologies and libraries

- Python
- Pandas and NumPy for data handling
- Matplotlib and Seaborn for data visualization
- Scikit-learn for preprocessing, model training, and prediction
- Joblib for saving and loading model artifacts
- Streamlit for the interactive dashboard
- Jupyter Notebook for project experiments

## Setup instructions

### 1. Clone or download the project

If the project is stored in Git, clone it:

```bash
git clone <https://github.com/krupeshparmar2410/water-irrigation.git>
cd Smart-Irrigation
```

Otherwise, open a terminal in your project folder.

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

** macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Model and dataset files

Before running the dashboard, make sure these files exist in the locations expected by your application:

- `datasets/irrigation_prediction.csv`
- `models/random_forest_model.joblib`
- `models/scaler.pkl`
- `models/features.pkl`
- `models/label_encoder.pkl`
- `models/onehot_encoding.pkl`

The model and preprocessing files are generated and saved during your notebook/model-training workflow. They are not created by installing `requirements.txt`.

## Run the Streamlit dashboard

Run the command from the project root, adjusting the path if your `app.py` is located elsewhere:

```bash
streamlit run dashboard/app/streamlit/app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

## Dashboard sections

- **Overview:** displays the total number of records, irrigation-class counts, and descriptive statistics.
- **EDA:** displays irrigation distribution, soil-moisture and rainfall distributions, a scatter plot, a box plot, and a correlation heatmap.
- **Prediction:** collects soil and weather inputs, applies the saved encoders and feature ordering, and displays the predicted irrigation class, class probabilities, and feature importance.

## Important configuration note

Avoid hard-coding computer-specific paths such as `D:\BrainyBeam\Smart water\...` in the application. Prefer paths built relative to the project directory so the project can run on another computer. Also ensure that the feature names and preprocessing steps used by the dashboard exactly match those used when training the saved model.

## Author

Add your name, course/institution, internship or project details, and contact links here if you want them included in the project documentation.
