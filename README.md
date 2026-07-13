# Credit Card Approval Prediction

A machine learning project that predicts whether a credit card transaction should be **approved** or **rejected** based on transaction features.

## Dataset
- **Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Records:** 284,807 transactions (492 fraudulent)
- **Features:** V1-V28 (PCA), Time, Amount
- **Target:** Class (0 = Approved, 1 = Rejected)

## Project Structure
```
credit-card-approval-prediction/
├── data/                          # Dataset (creditcard.csv)
├── notebooks/
│   ├── 01_data_collection.py      # Download & load data
│   ├── 02_eda_visualization.py    # EDA & visualization
│   ├── 03_data_preprocessing.py   # Cleaning & feature engineering
│   └── 04_model_building.py       # Train & compare models
├── models/                        # Saved models & scaler
├── plots/                         # Generated visualizations
├── app/
│   ├── app.py                     # Flask web application
│   ├── templates/
│   │   ├── index.html             # Input form
│   │   └── result.html            # Prediction result
│   └── static/
│       └── style.css              # Styling
├── requirements.txt
└── README.md
```

## Models Used
1. **Logistic Regression**
2. **Random Forest**
3. **Decision Tree**

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/` folder.

### 3. Run Scripts (in order)
```bash
python notebooks/01_data_collection.py
python notebooks/02_eda_visualization.py
python notebooks/03_data_preprocessing.py
python notebooks/04_model_building.py
```

### 4. Run Flask App
```bash
python app/app.py
```
Open http://127.0.0.1:5000 in your browser.

## Tech Stack
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, Imbalanced-learn
- Flask

## Author
Munish Velluru
