# 📈 Stock Price Prediction Dashboard

An interactive Machine Learning project that predicts the next day's **Apple Inc. (AAPL)** stock closing price using multiple regression models. The project compares the performance of different Machine Learning and Deep Learning algorithms through an interactive Streamlit dashboard.

---

## 🚀 Project Overview

This project uses historical Apple stock price data to predict the next day's closing price based on the previous **5 days' closing prices**.

The goal is to compare the prediction accuracy of four different models:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
- Long Short-Term Memory (LSTM)

The project also includes a Streamlit web dashboard for visualization, model comparison, and manual prediction.

---

## 📂 Project Structure

```
stock-price-prediction/
│
├── data/
│   └── AAPL.csv
│
├── models/
│   ├── linear.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── lstm_model.h5
│
├── src/
│   ├── app.py
│   ├── preprocess.py
│   ├── evaluate.py
│   ├── train_linear.py
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   └── train_lstm.py
│
├── requirements.txt
├── Procfile
├── .gitignore
└── README.md
```

---

## 📊 Dataset

- **Dataset:** Historical Apple (AAPL) Stock Data
- **Source:** Yahoo Finance
- **Records:** ~9,900+
- **Features Used:** Closing Price

The dataset contains historical stock prices from **1980 to the present**.

---

## ⚙️ Feature Engineering

The dataset is converted into a supervised learning problem using a **sliding window** approach.

Example:

```
Input:
Day1 Day2 Day3 Day4 Day5

Output:
Day6
```

Each model learns to predict the next day's closing price from the previous five days.

---

## 🤖 Machine Learning Models

### 1. Linear Regression
- Simple baseline regression model.
- Fastest to train.
- Best performing model in this project.

### 2. Random Forest Regressor
- Ensemble learning algorithm.
- Uses multiple decision trees.

### 3. XGBoost Regressor
- Gradient Boosting model.
- Efficient for structured datasets.

### 4. LSTM (Deep Learning)
- Recurrent Neural Network.
- Designed for sequential and time-series data.

---

## 📈 Model Performance

| Model | RMSE |
|--------|------|
| Linear Regression | **2.95** |
| LSTM | **4.55** |
| Random Forest | **73.24** |
| XGBoost | **77.39** |

> Lower RMSE indicates better prediction accuracy.

---

## 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit
- Matplotlib
- Joblib

---

## ✨ Dashboard Features

The Streamlit dashboard provides:

- Historical stock price visualization
- Actual vs Predicted graph
- RMSE comparison chart
- Model selection dropdown
- Manual next-day stock price prediction
- Interactive user interface

---

## 🛠 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Vedantt-k/stock-price-prediction.git
```

### 2. Navigate to the project

```bash
cd stock-price-prediction
```

### 3. Create virtual environment

```bash
python3 -m venv venv
```

### 4. Activate virtual environment

macOS/Linux

```bash
source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Create models folder

```bash
mkdir models
```

---

## ▶️ Train Models

Run each training script individually.

```bash
cd src

python train_linear.py
python train_random_forest.py
python train_xgboost.py
python train_lstm.py
```

The trained models will be saved inside the `models/` folder.

---

## 📊 Evaluate Models

```bash
cd src

python evaluate.py
```

---

## 🚀 Run the Dashboard

From the project root directory:

```bash
streamlit run src/app.py
```

Open your browser and visit:

```
http://localhost:8501
```

---

## 📷 Dashboard Preview

Add screenshots here after running the application.

Example:

```
images/dashboard.png
```

---

## 🎯 Future Improvements

- Predict multiple future days
- Support multiple stock symbols
- Hyperparameter tuning
- Real-time stock price integration
- Additional ML models
- Deploy on Streamlit Cloud

---

## 👨‍💻 Author

**Vedant Kurlekar**

Computer Science Student  
Vellore Institute of Technology (VIT), Vellore

GitHub:
https://github.com/Vedantt-k

---

## ⭐ If you found this project useful, consider giving it a star!