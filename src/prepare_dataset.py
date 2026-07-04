import os
import urllib.request
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from src.metadata_pipeline import generate_mock_metadata, embed_descriptions

def download_file(url, dest_path):
    """
    Downloads a file from a URL to a local destination path.
    """
    print(f"Downloading dataset from: {url}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    try:
        # Standard urllib request
        urllib.request.urlretrieve(url, dest_path)
        print(f"Successfully downloaded to: {dest_path}")
        return True
    except Exception as e:
        print(f"Error downloading file: {e}")
        return False

def prepare_data():
    """
    Downloads the pre-extracted GTZAN features, enriches it with metadata,
    generates text embeddings, scales audio features, and saves processing artifacts.
    """
    csv_url = "https://raw.githubusercontent.com/sanchitkadwe/fml-project/master/features_30_sec.csv"
    data_dir = "data"
    raw_csv_path = os.path.join(data_dir, "features_30_sec.csv")
    
    # 1. Download the GTZAN pre-extracted CSV if not already present
    if not os.path.exists(raw_csv_path):
        success = download_file(csv_url, raw_csv_path)
        if not success:
            print("Failed to download raw CSV dataset. Exiting data prep.")
            return
            
    # 2. Load the CSV
    print("Loading raw features CSV...")
    df = pd.read_csv(raw_csv_path)
    print(f"Loaded {df.shape[0]} tracks with {df.shape[1]} columns.")
    
    # Clean file names or duplicates if any
    df = df.drop_duplicates(subset=['filename']).reset_index(drop=True)
    
    # 3. Generate mock metadata (artists, titles, description sentences)
    print("Enriching dataset with metadata...")
    df_meta = generate_mock_metadata(df)
    
    # 4. Generate Sentence-Transformers Text Embeddings for descriptions
    descriptions = df_meta['description'].tolist()
    metadata_embeddings = embed_descriptions(descriptions)
    
    # 5. Extract and Scale Audio Features
    # Exclude non-feature columns
    metadata_cols = ['filename', 'length', 'label', 'artist', 'title', 'description']
    feature_cols = [col for col in df.columns if col not in ['filename', 'length', 'label']]
    
    # Save the feature columns list for reference
    with open(os.path.join(data_dir, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)
        
    print(f"Scaling {len(feature_cols)} audio features...")
    audio_features_raw = df_meta[feature_cols].values
    
    scaler = StandardScaler()
    audio_features_scaled = scaler.fit_transform(audio_features_raw)
    
    # Save the scaler to disk
    with open(os.path.join(data_dir, "audio_scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print("Saved audio scaler to data/audio_scaler.pkl")
    
    # 6. Save final artifacts
    df_meta.to_csv(os.path.join(data_dir, "processed_tracks.csv"), index=False)
    np.save(os.path.join(data_dir, "metadata_embeddings.npy"), metadata_embeddings)
    np.save(os.path.join(data_dir, "audio_features.npy"), audio_features_scaled)
    
    print("\n=== Data Preparation Complete! ===")
    print(f"Processed Tracks Saved: {os.path.join(data_dir, 'processed_tracks.csv')}")
    print(f"Audio Embeddings Shape (scaled): {audio_features_scaled.shape}")
    print(f"Metadata Embeddings Shape (Dense): {metadata_embeddings.shape}")

if __name__ == '__main__':
    prepare_data()
