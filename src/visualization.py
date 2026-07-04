import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

def reduce_dimensions(embeddings, method='tsne', n_components=2):
    """
    Reduces embeddings to 2D for visualization.
    Supports 'pca', 'tsne', and 'umap' with automatic fallbacks for Windows environment robustness.
    """
    # Force conversion to float32 to prevent issues
    embeddings = np.array(embeddings).astype('float32')
    
    if method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components, random_state=42, n_neighbors=15, min_dist=0.1)
            reduced = reducer.fit_transform(embeddings)
            return reduced
        except (ImportError, Exception) as e:
            print(f"UMAP could not be loaded ({e}). Falling back to t-SNE.")
            method = 'tsne'
            
    if method == 'tsne':
        # Limit perplexity if dataset is very small
        perplexity = min(30, max(5, len(embeddings) // 3))
        reducer = TSNE(n_components=n_components, random_state=42, perplexity=perplexity)
        reduced = reducer.fit_transform(embeddings)
        return reduced
        
    elif method == 'pca':
        reducer = PCA(n_components=n_components, random_state=42)
        reduced = reducer.fit_transform(embeddings)
        return reduced
        
    else:
        raise ValueError(f"Unsupported reduction method: {method}")

def plot_embedding_space(reduced_embeddings, genres, title, save_path=None):
    """
    Plots the 2D reduced embeddings, coloring points by genre label.
    Saves the plot to disk if save_path is provided.
    """
    plt.figure(figsize=(10, 8), dpi=150)
    sns.set_theme(style="whitegrid")
    
    # Palette with 10 distinct, curated colors for GTZAN genres
    unique_genres = sorted(list(set(genres)))
    palette = sns.color_palette("husl", len(unique_genres))
    
    scatter = sns.scatterplot(
        x=reduced_embeddings[:, 0],
        y=reduced_embeddings[:, 1],
        hue=genres,
        palette=palette,
        alpha=0.75,
        edgecolor='w',
        linewidth=0.5,
        s=45
    )
    
    # Style customization
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Component 1', fontsize=11)
    plt.ylabel('Component 2', fontsize=11)
    plt.legend(title='Genres', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
        plt.close()
    else:
        plt.show()
