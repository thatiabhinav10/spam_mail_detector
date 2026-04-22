import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pandas as pd
from src.utils import get_logger

logger = get_logger("preprocessing")

# Ensure required NLTK resources are available
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt')
except LookupError:
    logger.info("Downloading required NLTK data...")
    nltk.download('stopwords')
    nltk.download('punkt')

def clean_text(text: str) -> str:
    """
    Cleans a given text by lowercasing, removing punctuation, 
    and removing stopwords. Returns a single string of cleaned words.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Removing punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Tokenization
    tokens = word_tokenize(text)
    
    # 4. Removing stopwords
    stop_words = set(stopwords.words('english'))
    cleaned_tokens = [word for word in tokens if word not in stop_words]
    
    # Return as a joined string
    return " ".join(cleaned_tokens)

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesses the dataframe by handling missing data and cleaning text.
    
    Args:
        df (pd.DataFrame): Raw dataframe with 'label' and 'message' columns.
        
    Returns:
        pd.DataFrame: Processed dataframe with an additional 'clean_message' column.
    """
    logger.info("Starting text preprocessing...")
    
    # Handle missing data gracefully
    if df.isnull().values.any():
        logger.warning(f"Found {df.isnull().sum().sum()} missing values. Dropping them.")
        df = df.dropna().copy()
    else:
        df = df.copy()

    # Apply text cleaning
    df['clean_message'] = df['message'].apply(clean_text)
    
    logger.info("Text preprocessing completed.")
    return df
