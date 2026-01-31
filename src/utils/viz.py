"""Visualization utilities for fraud detection."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_transaction_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Plot transaction amount distribution.
    
    Args:
        df: Transaction dataframe
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(df['amount'], bins=50)
    plt.title('Transaction Amount Distribution')
    plt.xlabel('Amount')
    plt.ylabel('Frequency')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def plot_fraud_by_category(df: pd.DataFrame, save_path: str = None):
    """
    Plot fraud rate by category.
    
    Args:
        df: Transaction dataframe with 'category' and 'is_fraud' columns
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 6))
    fraud_by_category = df.groupby('category')['is_fraud'].mean()
    fraud_by_category.plot(kind='bar')
    plt.title('Fraud Rate by Category')
    plt.xlabel('Category')
    plt.ylabel('Fraud Rate')
    plt.xticks(rotation=45)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()

