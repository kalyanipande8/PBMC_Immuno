import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_marker_distribution(df, marker, group_col='Group'):
    """
    Plots the distribution of a specific marker across groups.
    """
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=group_col, y=marker, data=df)
    sns.stripplot(x=group_col, y=marker, data=df, color='black', alpha=0.5)
    plt.title(f'Distribution of {marker} by {group_col}')
    plt.ylabel(f'{marker} Intensity/Count')
    plt.xlabel(group_col)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

def plot_correlation_heatmap(df, markers):
    """
    Plots a correlation heatmap for the selected markers.
    """
    plt.figure(figsize=(12, 10))
    corr = df[markers].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix of Biomarkers')
    plt.show()

def plot_pca(df, markers, group_col='Group'):
    """
    Performs PCA and plots the first two principal components.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    x = df[markers].values
    x = StandardScaler().fit_transform(x)

    pca = PCA(n_components=2)
    principalComponents = pca.fit_transform(x)
    principalDf = pd.DataFrame(data=principalComponents, columns=['PC1', 'PC2'])
    finalDf = pd.concat([principalDf, df[[group_col]].reset_index(drop=True)], axis=1)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='PC1', y='PC2', hue=group_col, data=finalDf, s=100)
    plt.title('PCA of Immune Profile')
    plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} Variance)')
    plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} Variance)')
    plt.grid(True)
    plt.show()
