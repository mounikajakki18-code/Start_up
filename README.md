# 🚀 Prosperity Prognosticator
## Machine Learning for Startup Success Prediction

### Project Structure
```
startup_pred/
├── app.py                              # Flask web application
├── random_forest_model.pkl             # Trained ML model
├── startup data.csv                    # Dataset
├── startup-prediction-eda-model.ipynb  # Jupyter notebook (EDA + Model)
├── templates/
│   ├── index.html                      # Home / Input page
│   └── result.html                     # Prediction results page
└── README.md
```

### Setup & Run

1. **Install dependencies:**
   ```bash
   pip install flask scikit-learn pandas numpy matplotlib seaborn jupyter
   ```

2. **Run the Flask app:**
   ```bash
   python app.py
   ```
   Visit: http://127.0.0.1:5000

3. **Run the Notebook (EDA + Model Building):**
   ```bash
   jupyter notebook startup-prediction-eda-model.ipynb
   ```

### Model Performance
- **Algorithm:** Random Forest Classifier (tuned)
- **Accuracy:** ~77.3%
- **Features:** 31 startup characteristics

### Tech Stack
- Python, Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn (visualization)
- Flask (web framework)
- Pickle (model serialization)
