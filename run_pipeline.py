import os
import sys
import numpy as np
import pandas as pd

# Add the project root to path to ensure clean relative imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.prepare_dataset import prepare_data
from src.visualization import reduce_dimensions, plot_embedding_space
from src.similarity_search import run_scaling_benchmark
from src.recommender import evaluate_genre_overlap

def main():
    print("===============================================")
    # 1. Run Data Preparation (downloads CSV, scales audio, embeds text)
    print("STEP 1: Preparing dataset and generating embeddings...")
    prepare_data()
    
    # Verify files were created
    processed_csv = "data/processed_tracks.csv"
    audio_feat_path = "data/audio_features.npy"
    meta_feat_path = "data/metadata_embeddings.npy"
    
    if not (os.path.exists(processed_csv) and os.path.exists(audio_feat_path) and os.path.exists(meta_feat_path)):
        print("Error: Dataset preparation failed. Missing processed files. Exiting.")
        return
        
    # Load processed data
    df_meta = pd.read_csv(processed_csv)
    audio_feats = np.load(audio_feat_path)
    meta_feats = np.load(meta_feat_path)
    genres = df_meta['label'].tolist()
    
    # 2. Run Dimensionality Reduction & Visualization
    print("\nSTEP 2: Running dimensionality reduction & generating cluster plots...")
    
    # Reduce audio features (57d -> 2d)
    print("Reducing Audio features to 2D...")
    audio_reduced = reduce_dimensions(audio_feats, method='tsne')
    plot_embedding_space(
        audio_reduced, 
        genres, 
        title="GTZAN Audio Feature Space (t-SNE Projection)", 
        save_path="data/audio_clusters.png"
    )
    
    # Reduce metadata features (384d -> 2d)
    print("Reducing Metadata features to 2D...")
    meta_reduced = reduce_dimensions(meta_feats, method='tsne')
    plot_embedding_space(
        meta_reduced, 
        genres, 
        title="Metadata Description Embedding Space (t-SNE Projection)", 
        save_path="data/metadata_clusters.png"
    )
    
    # 3. Run Similarity Search Benchmarks
    print("\nSTEP 3: Benchmarking NumPy brute-force vs FAISS-CPU search times...")
    benchmark_df = run_scaling_benchmark(
        dimensions=[57, 384], 
        database_sizes=[100, 1000, 10000], # Up to 10k tracks using tiled data
        num_queries=20, 
        k=5
    )
    benchmark_df.to_csv("data/search_benchmark_results.csv", index=False)
    print("Saved benchmark results to data/search_benchmark_results.csv")
    
    # 4. Run Genre-Overlap Evaluation
    print("\nSTEP 4: Evaluating recommendation quality (Genre-Overlap@k)...")
    eval_results = evaluate_genre_overlap(
        audio_embeddings=audio_feats, 
        metadata_embeddings=meta_feats, 
        df_meta=df_meta, 
        k=5, 
        w_values=[1.0, 0.0, 0.5]
    )
    
    # Save evaluation results as a text file for Streamlit / README reference
    with open("data/evaluation_results.txt", "w") as f:
        f.write("=== Music Recommender Evaluation Results ===\n")
        f.write("Metric: Genre-Overlap@5 (Average % of top-5 matches in same genre)\n\n")
        for strategy, score in eval_results.items():
            f.write(f"{strategy}: {score * 100:.2f}%\n")
    print("Saved evaluation results to data/evaluation_results.txt")
    
    print("\n===============================================")
    print("Pipeline Execution Completed Successfully!")
    print("You can now run the Streamlit app with: streamlit run app.py")
    print("===============================================")

if __name__ == '__main__':
    main()
