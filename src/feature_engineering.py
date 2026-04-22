from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from typing import Tuple, Any
from src.utils import get_logger

logger = get_logger("feature_engineering")

def extract_features(df: pd.DataFrame, text_column: str = 'clean_message', max_features: int = 3000) -> Tuple[Any, Any]:
    """
    Converts text data into numerical features using TF-IDF.
    
    Args:
        df (pd.DataFrame): Dataframe containing the text data.
        text_column (str): The name of the column containing the cleaned text.
        max_features (int): Maximum number of features to extract.
        
    Returns:
        Tuple[Any, Any]: A tuple containing the feature matrix (X) and the fitted TfidfVectorizer object.
    """
    logger.info(f"Extracting TF-IDF features with max_features={max_features}...")
    
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 1))
    
    # Fit and transform the text data
    X = vectorizer.fit_transform(df[text_column])
    
    logger.info(f"Feature extraction completed. Shape of feature matrix: {X.shape}")
    return X, vectorizer
