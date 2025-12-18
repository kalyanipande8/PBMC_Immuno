import pandas as pd
import numpy as np
from scipy import stats
import os
import sys

# Add the current directory to the path so we can import visualization
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import visualization as viz

def load_data(filepath):
    """
    Loads data from a CSV file.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully from {filepath}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def perform_ttest(df, marker, group_col='Group', group1='Control', group2='Treatment'):
    """
    Performs an independent t-test between two groups for a specific marker.
    """
    group1_data = df[df[group_col] == group1][marker]
    group2_data = df[df[group_col] == group2][marker]
    
    t_stat, p_val = stats.ttest_ind(group1_data, group2_data)
    return t_stat, p_val

def main():
    # Define file path (assuming running from project root)
    data_path = os.path.join('data', 'sample_data.csv')
    
    # Load data
    df = load_data(data_path)
    
    if df is not None:
        print("Data Head:")
        print(df.head())
        
        # Define markers (excluding ID and Group)
        markers = [col for col in df.columns if col not in ['Sample_ID', 'Group']]
        
        print("\n--- Statistical Analysis (T-test: Control vs Treatment) ---")
        results = []
        for marker in markers:
            t_stat, p_val = perform_ttest(df, marker)
            results.append({'Marker': marker, 'T-statistic': t_stat, 'P-value': p_val})
            if p_val < 0.05:
                print(f"{marker}: Significant difference (p={p_val:.4f})")
        
        results_df = pd.DataFrame(results)
        print("\nFull Statistical Results:")
        print(results_df)

        # Visualizations
        print("\nGenerating Visualizations...")
        
        # 1. Boxplot for a significant marker (example: CD4)
        if 'CD4' in markers:
            viz.plot_marker_distribution(df, 'CD4')
            
        # 2. Correlation Heatmap
        viz.plot_correlation_heatmap(df, markers)
        
        # 3. PCA
        viz.plot_pca(df, markers)

if __name__ == "__main__":
    main()
