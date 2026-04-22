# Spam Mail Detector

## Project Overview
This project is an end-to-end Machine Learning solution designed to classify text messages as either "spam" or "ham" (non-spam). It processes raw text data, performs feature engineering using TF-IDF, and trains two different models: Multinomial Naive Bayes and Logistic Regression. 

The project structure is clean, modular, and designed to resemble a production-ready system.

## Folder Structure
```text
spam_mail_detector/
│
├── data/
│   ├── raw/                  # Contains the raw SMSSpamCollection dataset
│   ├── processed/            # Contains preprocessed and cleaned data
│
├── notebooks/                # Jupyter notebooks for Exploratory Data Analysis (EDA)
│   └── eda.ipynb
│
├── src/                      # Source code modules
│   ├── __init__.py           
│   ├── data_loader.py        # Module for loading raw data
│   ├── preprocessing.py      # Module for text cleaning (lowercasing, stopword removal, etc.)
│   ├── feature_engineering.py# Module for converting text to TF-IDF features
│   ├── model.py              # Module containing model training functions
│   ├── evaluate.py           # Module for evaluating models and generating reports
│   ├── utils.py              # Helper functions (logging, saving/loading models)
│
├── models/                   # Directory where trained models and vectorizers are saved
│
├── outputs/                  
│   ├── figures/              # Directory for generated plots (e.g., confusion matrix)
│   ├── reports/              # Directory for evaluation metrics in JSON format
│
├── main.py                   # The main pipeline orchestrator
├── requirements.txt          # Python dependencies required to run the project
├── README.md                 # Project documentation
```

## How to Run the Project

1. **Install Dependencies**
   It's recommended to use a virtual environment. Install the required libraries using:
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute the Pipeline**
   Run the `main.py` script from the root directory of the project:
   ```bash
   python main.py
   ```
   This will execute the full pipeline:
   - Load and clean the data.
   - Extract TF-IDF features.
   - Train the Naive Bayes and Logistic Regression models.
   - Save the models in the `models/` folder.
   - Generate evaluation reports and confusion matrices in the `outputs/` folder.

3. **Explore Data**
   You can view the Exploratory Data Analysis by opening the Jupyter notebook:
   ```bash
   jupyter notebook notebooks/eda.ipynb
   ```

## Sample Output
When you run `python main.py`, the console will display logging information detailing the progress of each step:

```text
2026-04-22 16:30:00,000 - main - INFO - Starting Spam Mail Detector Pipeline
2026-04-22 16:30:00,005 - data_loader - INFO - Loading data from data\raw\SMSSpamCollection...
2026-04-22 16:30:00,050 - data_loader - INFO - Successfully loaded 5572 records.
2026-04-22 16:30:00,052 - preprocessing - INFO - Starting text preprocessing...
2026-04-22 16:30:02,500 - preprocessing - INFO - Text preprocessing completed.
...
2026-04-22 16:30:05,000 - evaluate - INFO - Evaluating Naive_Bayes...
2026-04-22 16:30:05,010 - evaluate - INFO - [Naive_Bayes] Accuracy: 0.9758
...
2026-04-22 16:30:07,000 - main - INFO - Pipeline execution completed successfully.
```
