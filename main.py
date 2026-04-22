import os
from sklearn.model_selection import train_test_split

from src.utils import get_logger, save_model
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import extract_features
from src.model import train_naive_bayes, train_logistic_regression
from src.evaluate import evaluate_model, save_evaluation_report, plot_confusion_matrix

logger = get_logger("main")

def main():
    logger.info("Starting Spam Mail Detector Pipeline")
    
    # 1. Load data
    data_path = os.path.join("data", "raw", "SMSSpamCollection")
    df = load_data(data_path)
    
    # 2. Preprocess
    df_clean = preprocess_data(df)
    
    # Save processed data (optional but good practice)
    processed_path = os.path.join("data", "processed", "cleaned_data.csv")
    df_clean.to_csv(processed_path, index=False)
    logger.info(f"Saved processed data to {processed_path}")
    
    # Train-test split before feature extraction to avoid data leakage
    X_text_train, X_text_test, y_train, y_test = train_test_split(
        df_clean[['clean_message']], 
        df_clean['label'], 
        test_size=0.2, 
        random_state=42, 
        stratify=df_clean['label']
    )
    
    # 3. Feature Engineering
    # Fit vectorizer on training data, transform both train and test
    from sklearn.feature_extraction.text import TfidfVectorizer
    logger.info("Applying TF-IDF vectorization...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 1))
    X_train = vectorizer.fit_transform(X_text_train['clean_message'])
    X_test = vectorizer.transform(X_text_test['clean_message'])
    logger.info(f"Train features shape: {X_train.shape}, Test features shape: {X_test.shape}")
    
    # Save vectorizer
    vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")
    save_model(vectorizer, vectorizer_path)
    
    # 4. Train Models
    # Naive Bayes
    nb_model = train_naive_bayes(X_train, y_train)
    nb_model_path = os.path.join("models", "naive_bayes_model.pkl")
    save_model(nb_model, nb_model_path)
    
    # Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    lr_model_path = os.path.join("models", "logistic_regression_model.pkl")
    save_model(lr_model, lr_model_path)
    
    # 5. Evaluate
    # Evaluate Naive Bayes
    nb_metrics, nb_preds = evaluate_model(nb_model, X_test, y_test, model_name="Naive_Bayes")
    save_evaluation_report(nb_metrics, os.path.join("outputs", "reports", "naive_bayes_report.json"))
    plot_confusion_matrix(y_test, nb_preds, os.path.join("outputs", "figures", "naive_bayes_cm.png"), model_name="Naive Bayes")
    
    # Evaluate Logistic Regression
    lr_metrics, lr_preds = evaluate_model(lr_model, X_test, y_test, model_name="Logistic_Regression")
    save_evaluation_report(lr_metrics, os.path.join("outputs", "reports", "logistic_regression_report.json"))
    plot_confusion_matrix(y_test, lr_preds, os.path.join("outputs", "figures", "logistic_regression_cm.png"), model_name="Logistic Regression")
    
    logger.info("Pipeline execution completed successfully.")

if __name__ == "__main__":
    main()
