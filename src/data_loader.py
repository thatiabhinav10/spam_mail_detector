import pandas as pd
from src.utils import get_logger

logger = get_logger("data_loader")

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads the raw spam mail dataset from the specified filepath.
    
    Args:
        filepath (str): Path to the raw dataset file.
        
    Returns:
        pd.DataFrame: A DataFrame with columns ['label', 'message'].
    """
    logger.info(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath, sep='\t', header=None, names=['label', 'message'])
        logger.info(f"Successfully loaded {len(df)} records.")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}. Please ensure the dataset exists.")
        raise
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise
