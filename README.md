# 🌸 Iris Flower Prediction API

## 📌 Problem Description
This project builds a **Machine Learning model** to predict the species of an Iris flower 
based on its measurements:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

The model predicts one of three classes:
- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

---
### project structure

iris_fastapi_project
│── train.ipynb       # Jupyter Notebook for training
│── main.py           # FastAPI app
│── Iris.csv          # Dataset
│── model.pkl         # Trained ML model (generated)
│── encoder.pkl       # Label encoder (generated)
│── requirements.txt  # Dependencies
│── README.md         # Documentation


## ⚙️ Model Information
- **Algorithm:** Logistic Regression (simple, fast, accurate)
- **Dataset:** Iris.csv (classic dataset in ML, 150 samples)
- **Features used:** sepal_length, sepal_width, petal_length, petal_width
- **Target classes:** Setosa, Versicolor, Virginica
- **Accuracy:** ~90%+ depending on the train/test split

---

## 🛠️ Project Setup

1️⃣ Install dependencies 
```bash
pip install -r requirements.txt

2️⃣ Install dependencies
Open the notebook: train.ipynb
Run all cells → This will:
Load the dataset
Train a Logistic Regression model
Save the model as model.pkl
Save the label encoder as encoder.pkl

3️⃣ Train the model

Open train.ipynb in VS Code (Jupyter extension) or Jupyter Notebook

Run all cells → This will:

Load Iris.csv

Train a Logistic Regression model

Save the model as model.pkl

Save the label encoder as encoder.pkl


4️⃣ Run the FastAPI app

uvicorn main:app --reload

The API will be available at:
👉 http://localhost:8000

👉 API docs at: http://localhost:8000/docs
