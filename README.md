# 🌫️ PM2.5 Prediction Using RNN

## 📌 Overview

This project focuses on predicting **PM2.5 (Fine Particulate Matter) concentrations** using Recurrent Neural Networks (RNNs) and time-series forecasting techniques.

The project includes a machine learning pipeline for processing air quality data, training a prediction model, and deploying it through an interactive **Streamlit web application**.

The application allows users to provide recent observations and obtain a prediction of the next PM2.5 concentration value.

## 🎯 Project Objectives

- Analyze historical air quality data.
- Apply preprocessing techniques to prepare time-series data.
- Develop an RNN-based model for PM2.5 prediction.
- Use previous observations to forecast future PM2.5 concentrations.
- Build an interactive web application using Streamlit.

## 🧠 Model & Prediction Approach

The project uses a Recurrent Neural Network (RNN) to capture temporal patterns in historical PM2.5 measurements.

**Look-back Window:** 24 observations.

The model uses 24 consecutive observations as input to predict the next observation (the 25th value).

This approach allows the model to learn from recent historical patterns and use them to forecast future air quality levels.

## 🖥️ Web Application

A Streamlit application was developed to make the trained model accessible through a simple interactive interface.

**Main functionality:**
- Input recent PM2.5 observations.
- Process the input using the saved preprocessing objects.
- Generate the next PM2.5 concentration prediction.
- Display the predicted value through the application.

## 🛠️ Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – Deep learning model development.
- **Pandas & NumPy** – Data manipulation and numerical operations.
- **Scikit-learn** – Data preprocessing and scaling.
- **Matplotlib & Seaborn** – Data visualization.
- **Streamlit** – Interactive web application.

## 📊 Results & Evaluation

The RNN model was evaluated using appropriate regression metrics to measure its ability to predict future PM2.5 concentrations.

| Evaluation Metric | Value |
|---|---|
| MAE |  11.96 |
| RMSE | 21.21 |
| R² Score | 0.947 |

### Prediction Visualization

The following visualization compares the actual PM2.5 values with the model's predicted values on the test dataset.

![Actual vs Predicted PM2.5](results.png)


## 📂 Repository Structure

```text
PM2.5-Prediction/
│
├── app.py                  # Streamlit application
├── model.keras              # Trained prediction model
├── scaler.pkl               # Saved scaler
├── pca.pkl                  # Saved PCA transformer
├── requirements.txt         # Project dependencies
├── README.md              # Project documentation
├── pm25_rnn.ipynb  # Model development and experiments
├── results.png
```


## 🔄 Project Workflow

1. Data collection and exploration.
2. Data preprocessing and preparation.
3. Time-series sequence generation using a look-back window.
4. RNN model development and training.
5. Model evaluation.
6. Saving the trained model and preprocessing objects.
7. Developing and running the Streamlit application.



## 👥 Contributors
1- Tasnim Adel
2- Salma Hazem
3- Susanna Samy
4- Marina Youssef
