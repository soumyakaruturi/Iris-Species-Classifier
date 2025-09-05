
# 🌸 Iris Species Classifier

A Machine Learning powered **web application** built with **Streamlit** to classify Iris flower species (Setosa, Versicolor, Virginica) based on user input features.

---

## 🚀 Features

* **Interactive Web App** built with Streamlit
* **Random Forest Classifier** trained on the Iris dataset using scikit-learn
* **Real-time Predictions** with saved model (`joblib`)
* **User-friendly UI** with sliders for feature inputs
* **Prediction Probabilities** displayed in a table
* **Visualizations** using Seaborn & Matplotlib (scatter plot comparison with dataset)

---

## 🛠️ Tech Stack

* **Frontend/UI**: Streamlit
* **Backend/ML**: scikit-learn, joblib
* **Data Handling**: pandas, numpy
* **Visualization**: seaborn, matplotlib

---

## 📂 Project Structure

```
Iris Species Classifier/
│── app.py              # Streamlit app
│── train_model.py      # Script to train and save Random Forest model
│── model.pkl           # Saved ML model
│── requirements.txt    # Project dependencies
│── README.md           # Project documentation
```

---

## ⚙️ Installation & Setup

1. Clone the repository:

```bash
git clone https://github.com/your-username/iris-species-classifier.git
cd iris-species-classifier
```

2. Create & activate virtual environment:

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. (Optional) Retrain the model:

```bash
python train_model.py
```

5. Run the Streamlit app:

```bash
streamlit run app.py
```

6. Open in browser: [http://localhost:8501](http://localhost:8501)

---

## 📊 Example

* Input flower measurements using sliders
* Get predicted species + probability table
* See scatter plot with your input compared to dataset

---

## ✨ Future Improvements

* Deploy on Streamlit Cloud / Heroku
* Add more datasets & models
* Improve UI with advanced visualizations

---
