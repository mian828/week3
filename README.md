# Week-03 Sentiment Analysis

A beginner-friendly AI-powered sentiment analysis project built with Python, Pandas, Scikit-learn, TF-IDF, Logistic Regression, and Streamlit.

## Project contents
- `data/reviews.csv` — 1,200 labeled reviews (600 positive, 600 negative).
- `src/preprocessing.py` — lowercase conversion, punctuation removal, whitespace cleanup, tokenization, stop-word removal.
- `src/train_model.py` — stratified train/test split, TF-IDF + Logistic Regression training, evaluation, and model saving.
- `models/sentiment_pipeline.joblib` — trained model pipeline.
- `app.py` — interactive Streamlit sentiment analyzer.
- `notebook.ipynb` — notebook covering dataset inspection, preprocessing, TF-IDF, training, evaluation, and sample predictions.
- `reports/evaluation.txt` — evaluation output from the included training run.

## Important dataset note
The included CSV is a **sample experimentation dataset** created from labeled review templates to meet the assignment's minimum 500-row requirement and keep the project self-contained. It is not a naturally collected public review dataset. For a stronger real-world project, replace it with a public review dataset while keeping the same three columns: `review_id`, `review_text`, and `sentiment`.

## Setup (Windows)
1. Extract the ZIP.
2. Open the extracted `Week-03-Sentiment-Analysis` folder in VS Code.
3. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use:
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. Install packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
5. Train (or retrain) the model:
   ```powershell
   python -m src.train_model
   ```
6. Start the app:
   ```powershell
   python -m streamlit run app.py
   ```

## Notebook
Open `notebook.ipynb` in Jupyter or VS Code and run cells from top to bottom. The notebook uses paths relative to the project folder.

## Example tests
- Positive: `I absolutely love this product. The quality is excellent!`
- Negative: `The product was disappointing and I am not satisfied.`
- Empty: leave the input blank; the app displays a warning.
- Punctuation: `Amazing!!! Fast delivery, great quality.`
- Unseen: try a sentence that is not present in the CSV.

## Limitations
The model learns patterns from the supplied sample templates. Sarcasm, mixed opinions, slang, spelling mistakes, and context can lead to incorrect predictions. Confidence is a model probability, not a guarantee that the prediction is correct. The model classifies text; it does not understand human emotions perfectly.

## Assignment checklist
- [x] At least 500 labeled reviews; positive and negative classes
- [x] Review ID, review text, sentiment label
- [x] Lowercase, punctuation removal, extra-space cleanup, tokenization, stop-word removal, missing-text handling
- [x] TF-IDF vectorization
- [x] Logistic Regression
- [x] Separate stratified training/testing sets
- [x] Accuracy, precision, recall, F1-score, confusion matrix
- [x] Streamlit interface with text input, analyze button, result, reset, confidence
- [x] Sentiment distribution chart
- [ ] Screenshots and short video demonstration — capture these locally after launching the app
- [ ] GitHub repository link — create/push your own repository
