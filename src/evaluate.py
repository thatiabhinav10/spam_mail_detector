from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from src.utils import get_logger

logger = get_logger("evaluate")

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluates a model and logs its performance metrics.
    
    Returns:
        dict: A dictionary containing accuracy, precision, recall, and f1_score.
    """
    logger.info(f"Evaluating {model_name}...")
    
    y_pred = model.predict(X_test)
    
    # We will map 'ham' to 0 and 'spam' to 1 if y_test contains strings, 
    # but scikit-learn metrics handle string classes fine by specifying pos_label
    # Assuming standard classification report for simplicity
    
    acc = accuracy_score(y_test, y_pred)
    # Using pos_label='spam' to focus on spam detection metrics
    precision = precision_score(y_test, y_pred, pos_label='spam', zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label='spam', zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label='spam', zero_division=0)
    
    logger.info(f"[{model_name}] Accuracy: {acc:.4f}")
    logger.info(f"[{model_name}] Precision: {precision:.4f}")
    logger.info(f"[{model_name}] Recall: {recall:.4f}")
    logger.info(f"[{model_name}] F1 Score: {f1:.4f}")
    
    metrics = {
        "model_name": model_name,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
    
    return metrics, y_pred

def save_evaluation_report(metrics: dict, output_path: str):
    """
    Saves the evaluation metrics to a JSON report.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Evaluation report saved to {output_path}")

def plot_confusion_matrix(y_test, y_pred, output_path: str, model_name: str = "Model"):
    """
    Plots and saves the confusion matrix.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Confusion matrix plot saved to {output_path}")
