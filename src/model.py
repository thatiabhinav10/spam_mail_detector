from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from src.utils import get_logger

logger = get_logger("model")

def train_naive_bayes(X_train, y_train):
    """
    Trains a Multinomial Naive Bayes model.
    """
    logger.info("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    logger.info("Naive Bayes model training completed.")
    return model

def train_logistic_regression(X_train, y_train):
    """
    Trains a Logistic Regression model.
    """
    logger.info("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    logger.info("Logistic Regression model training completed.")
    return model
