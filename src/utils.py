import logging
import os
import joblib

def get_logger(name: str) -> logging.Logger:
    """
    Creates and returns a logger with the specified name.
    """
    logger = logging.getLogger(name)
    if not logger.hasHandlers():
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

def save_model(model, filepath: str):
    """
    Saves a trained model to the specified filepath.
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        logging.getLogger("utils").info(f"Model saved successfully at {filepath}")
    except Exception as e:
        logging.getLogger("utils").error(f"Error saving model to {filepath}: {e}")

def load_model(filepath: str):
    """
    Loads a model from the specified filepath.
    """
    try:
        model = joblib.load(filepath)
        logging.getLogger("utils").info(f"Model loaded successfully from {filepath}")
        return model
    except Exception as e:
        logging.getLogger("utils").error(f"Error loading model from {filepath}: {e}")
        return None
