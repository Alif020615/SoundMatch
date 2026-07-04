import numpy as np
import pandas as pd
from src.similarity_search import cosine_similarity_brute_force

def get_hybrid_recommendations(seed_idx, audio_embeddings, metadata_embeddings, df_meta, k=5, w=0.5, apply_diversity=True, max_per_artist=1):
    """
    Given a seed track index, returns the top-k recommendations.
    
    Parameters:
    - seed_idx (int): Index of the seed track.
    - audio_embeddings (np.ndarray): Audio content embeddings (shape: [N, D_audio]).
    - metadata_embeddings (np.ndarray): Metadata text embeddings (shape: [N, D_meta]).
    - df_meta (pd.DataFrame): Metadata DataFrame containing 'artist', 'title', 'label' (genre), and 'filename'.
    - k (int): Number of recommendations to return.
    - w (float): Weight for audio similarity (between 0.0 and 1.0). Metadata weight is 1.0 - w.
    - apply_diversity (bool): If True, filters recommendations to avoid artist fatigue.
    - max_per_artist (int): Maximum recommendations allowed from a single artist.
    
    Returns:
    - recommendations (pd.DataFrame): DataFrame containing recommended tracks and their similarity scores.
    """
    N = len(df_meta)
    
    # 1. Compute audio similarity for the seed track against all tracks
    seed_audio = audio_embeddings[seed_idx].reshape(1, -1)
    _, audio_sims = cosine_similarity_brute_force(seed_audio, audio_embeddings, k=N)
    # Re-align similarity values with their original indices
    # cosine_similarity_brute_force sorts by similarity, so we need to map back to original indices
    # To do this simply, we calculate similarities directly:
    audio_norms = np.linalg.norm(audio_embeddings, axis=1)
    seed_audio_norm = np.linalg.norm(seed_audio)
    raw_audio_sims = np.dot(audio_embeddings, seed_audio.T).flatten() / (audio_norms * seed_audio_norm + 1e-10)
    
    # 2. Compute metadata similarity
    seed_meta = metadata_embeddings[seed_idx].reshape(1, -1)
    meta_norms = np.linalg.norm(metadata_embeddings, axis=1)
    seed_meta_norm = np.linalg.norm(seed_meta)
    raw_meta_sims = np.dot(metadata_embeddings, seed_meta.T).flatten() / (meta_norms * seed_meta_norm + 1e-10)
    
    # 3. Hybrid Combination
    combined_sims = w * raw_audio_sims + (1 - w) * raw_meta_sims
    
    # Create temporary df to sort and filter
    temp_df = df_meta.copy()
    temp_df['audio_similarity'] = raw_audio_sims
    temp_df['metadata_similarity'] = raw_meta_sims
    temp_df['hybrid_similarity'] = combined_sims
    temp_df['original_index'] = temp_df.index
    
    # Exclude seed track itself
    temp_df = temp_df.drop(seed_idx)
    
    # Sort by hybrid similarity descending
    sorted_df = temp_df.sort_values(by='hybrid_similarity', ascending=False)
    
    # 4. Apply Diversity Constraint
    if apply_diversity:
        filtered_recs = []
        artist_counts = {}
        
        for idx, row in sorted_df.iterrows():
            artist = row['artist']
            count = artist_counts.get(artist, 0)
            
            if count < max_per_artist:
                filtered_recs.append(row)
                artist_counts[artist] = count + 1
                
            if len(filtered_recs) == k:
                break
        recs_df = pd.DataFrame(filtered_recs)
    else:
        recs_df = sorted_df.head(k)
        
    return recs_df

def calculate_diversity_metric(recommended_df):
    """
    Calculates the diversity score of recommendations.
    Score = (Number of unique artists) / (Total recommended tracks)
    """
    if len(recommended_df) == 0:
        return 0.0
    unique_artists = recommended_df['artist'].nunique()
    return unique_artists / len(recommended_df)

def evaluate_genre_overlap(audio_embeddings, metadata_embeddings, df_meta, k=5, w_values=[1.0, 0.0, 0.5]):
    """
    Evaluates the genre-overlap@k proxy metric for different recommendation configurations.
    genre-overlap@k is the fraction of recommended tracks that share the same genre label as the seed track.
    """
    N = len(df_meta)
    # To run evaluations efficiently, we can evaluate on all tracks
    results = {}
    
    print("\n=== Evaluating Genre-Overlap @ K ===")
    
    for w in w_values:
        strategy_name = "Audio-Only (w=1.0)" if w == 1.0 else "Metadata-Only (w=0.0)" if w == 0.0 else f"Hybrid (w={w})"
        overlap_scores = []
        
        for i in range(N):
            seed_genre = df_meta.loc[i, 'label']
            
            # Get recommendations (without diversity constraints for raw similarity eval)
            recs = get_hybrid_recommendations(
                seed_idx=i, 
                audio_embeddings=audio_embeddings, 
                metadata_embeddings=metadata_embeddings, 
                df_meta=df_meta, 
                k=k, 
                w=w, 
                apply_diversity=False
            )
            
            # Calculate overlap fraction
            matching_genres = (recs['label'] == seed_genre).sum()
            overlap_fraction = matching_genres / k
            overlap_scores.append(overlap_fraction)
            
        mean_overlap = np.mean(overlap_scores)
        results[strategy_name] = mean_overlap
        print(f"Strategy: {strategy_name:25s} | Genre-Overlap@{k}: {mean_overlap*100:6.2f}%")
        
    return results
