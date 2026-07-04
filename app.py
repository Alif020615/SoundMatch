import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from src.recommender import get_hybrid_recommendations, calculate_diversity_metric
from src.visualization import reduce_dimensions
from src.audio_pipeline import extract_features

# Set page configuration
st.set_page_config(
    page_title="SoundMatch | Embedding Music Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium Zinc design
st.markdown("""
<style>
    /* Main body background & font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    code, pre, [class*="mono"] {
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Premium Headers */
    .app-title {
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(135deg, #18181b, #71717a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .app-subtitle {
        color: #71717a;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Card layouts */
    .track-card {
        background-color: #f4f4f5;
        border-radius: 12px;
        padding: 1.25rem;
        border: 1px solid #e4e4e7;
        transition: transform 0.2s, box-shadow 0.2s;
        margin-bottom: 1rem;
    }
    
    .track-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border-color: #a1a1aa;
    }
    
    .seed-card {
        background: linear-gradient(135deg, #18181b, #27272a);
        color: #ffffff;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #3f3f46;
        margin-bottom: 1.5rem;
    }
    
    .genre-badge {
        display: inline-block;
        background-color: #e4e4e7;
        color: #27272a;
        border-radius: 9999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.5rem;
        text-transform: uppercase;
    }
    
    .genre-badge-seed {
        display: inline-block;
        background-color: #3f3f46;
        color: #f4f4f5;
        border-radius: 9999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.5rem;
        text-transform: uppercase;
    }
    
    .similarity-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.1rem;
        font-weight: 600;
        color: #18181b;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data
@st.cache_data
def load_project_data():
    processed_csv = "data/processed_tracks.csv"
    audio_feat_path = "data/audio_features.npy"
    meta_feat_path = "data/metadata_embeddings.npy"
    scaler_path = "data/audio_scaler.pkl"
    col_path = "data/feature_cols.pkl"
    
    if not (os.path.exists(processed_csv) and os.path.exists(audio_feat_path) and os.path.exists(meta_feat_path)):
        return None, None, None, None, None
        
    df = pd.read_csv(processed_csv)
    audio_feats = np.load(audio_feat_path)
    meta_feats = np.load(meta_feat_path)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
        
    with open(col_path, 'rb') as f:
        feature_cols = pickle.load(f)
        
    return df, audio_feats, meta_feats, scaler, feature_cols

# Cache dimension reductions to keep the UI snappy
@st.cache_data
def get_reduced_coordinates(embeddings, method='tsne'):
    return reduce_dimensions(embeddings, method=method)

df, audio_feats, meta_feats, scaler, feature_cols = load_project_data()

# Render Title
st.markdown("<div class='app-title'>🎵 SoundMatch</div>", unsafe_allow_html=True)
st.markdown("<div class='app-subtitle'>A content-based & metadata hybrid music recommendation engine using FAISS similarity search.</div>", unsafe_allow_html=True)

if df is None:
    st.warning("⚠️ **Data files not found.** Please run the pipeline script first to prepare the dataset:")
    st.code("python run_pipeline.py")
    st.stop()

# --- Sidebar Controls ---
st.sidebar.header("🎛️ Recommender Config")

w = st.sidebar.slider(
    "Hybrid Similarity Weight",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="1.0 = Pure Audio Features. 0.0 = Pure Metadata Descriptions. 0.5 = Balanced Hybrid."
)

st.sidebar.markdown(f"**Audio Weight:** `{w:.2f}`  \n**Metadata Weight:** `{1.0 - w:.2f}`")

k = st.sidebar.slider("Number of Recommendations", min_value=3, max_value=20, value=6)

apply_diversity = st.sidebar.toggle("Apply Diversity Constraint", value=True)
max_per_artist = 1
if apply_diversity:
    max_per_artist = st.sidebar.slider("Max tracks per artist", min_value=1, max_value=3, value=1)

st.sidebar.header("📊 Visualization Settings")
reduction_method = st.sidebar.selectbox("Dimension Reduction Method", options=['tsne', 'pca'], index=0)
space_to_show = st.sidebar.radio("Embedding Space to Plot", options=['Audio Features', 'Metadata Descriptions'])

# --- Search & Selection ---
st.write("### 🔍 Select Seed Song")
search_query = st.text_input("Search by track title, artist name, or genre...", "")

# Filter available tracks based on search
if search_query:
    filtered_df = df[
        df['title'].str.contains(search_query, case=False) |
        df['artist'].str.contains(search_query, case=False) |
        df['label'].str.contains(search_query, case=False)
    ]
else:
    filtered_df = df

if filtered_df.empty:
    st.info("No matching tracks found. Showing all options.")
    filtered_df = df

# Create select option list: "Title - Artist (Genre)"
option_list = [f"{row['title']} — {row['artist']} ({row['label']})" for _, row in filtered_df.iterrows()]
selected_option = st.selectbox("Choose a track:", option_list)

# Find corresponding seed index in original dataframe
selected_title = selected_option.split(" — ")[0]
seed_idx = df[df['title'] == selected_title].index[0]
seed_row = df.loc[seed_idx]

# --- Main Columns ---
col_left, col_right = st.columns([1, 1])

with col_left:
    st.write("### 💿 Seed Track")
    st.markdown(f"""
    <div class='seed-card'>
        <div style='font-size: 0.9rem; text-transform: uppercase; color: #a1a1aa;'>Currently Playing</div>
        <div style='font-size: 1.8rem; font-weight: 800; margin: 0.25rem 0;'>{seed_row['title']}</div>
        <div style='font-size: 1.1rem; color: #e4e4e7;'>{seed_row['artist']}</div>
        <span class='genre-badge-seed'>{seed_row['label']}</span>
        <div style='margin-top: 1rem; border-top: 1px solid #3f3f46; padding-top: 1rem; font-size: 0.9rem; color: #a1a1aa;'>
            <b>Tempo:</b> {seed_row['tempo']:.1f} BPM &nbsp;|&nbsp; 
            <b>Sample Length:</b> {seed_row['length']} samples
        </div>
        <div style='margin-top: 0.5rem; font-style: italic; color: #d4d4d8;'>
            "{seed_row['description']}"
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 3. Audio File Uploader (inference on new files)
    st.write("### 📤 Upload New Track (.wav) to Search Similarity")
    uploaded_file = st.file_uploader("Upload a WAV audio file to extract features and search similar tracks in the GTZAN database.", type=["wav"])
    
    if uploaded_file is not None:
        st.info("Processing uploaded track... extracting audio features using Librosa...")
        
        # Save temp file
        temp_path = "temp_uploaded_track.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        # Extract features
        new_features = extract_features(temp_path)
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        if new_features is not None:
            # Scale features
            new_feats_raw = np.array([new_features[col] for col in feature_cols]).reshape(1, -1)
            new_feats_scaled = scaler.transform(new_feats_raw)
            
            # Since we don't have metadata for the uploaded song, we recommend based on pure content (w=1.0)
            st.success("Audio features successfully extracted!")
            st.write("#### Extracted features summary:")
            st.json({
                "tempo": round(new_features['tempo'], 1),
                "chroma_stft_mean": round(new_features['chroma_stft_mean'], 3),
                "rms_mean": round(new_features['rms_mean'], 3),
                "spectral_centroid_mean": round(new_features['spectral_centroid_mean'], 1),
                "spectral_rolloff_mean": round(new_features['rolloff_mean'], 1)
            })
            
            st.write("### 🎯 Recommendations for Uploaded Track (Audio-Only, w=1.0)")
            
            # Recommending using audio content similarity only
            raw_audio_sims = np.dot(audio_feats, new_feats_scaled.T).flatten() / (
                np.linalg.norm(audio_feats, axis=1) * np.linalg.norm(new_feats_scaled) + 1e-10
            )
            
            temp_df_upload = df.copy()
            temp_df_upload['audio_similarity'] = raw_audio_sims
            temp_df_upload['hybrid_similarity'] = raw_audio_sims
            temp_df_upload['original_index'] = temp_df_upload.index
            
            sorted_upload = temp_df_upload.sort_values(by='audio_similarity', ascending=False)
            
            # Apply diversity
            if apply_diversity:
                filtered_recs_u = []
                artist_counts_u = {}
                for idx, row in sorted_upload.iterrows():
                    art = row['artist']
                    cnt = artist_counts_u.get(art, 0)
                    if cnt < max_per_artist:
                        filtered_recs_u.append(row)
                        artist_counts_u[art] = cnt + 1
                    if len(filtered_recs_u) == k:
                        break
                recs_df_u = pd.DataFrame(filtered_recs_u)
            else:
                recs_df_u = sorted_upload.head(k)
                
            for idx, row in recs_df_u.iterrows():
                st.markdown(f"""
                <div class='track-card'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div>
                            <div style='font-size: 1.15rem; font-weight: 600;'>{row['title']}</div>
                            <div style='color: #71717a;'>{row['artist']}</div>
                            <span class='genre-badge'>{row['label']}</span>
                        </div>
                        <div style='text-align: right;'>
                            <div style='font-size: 0.8rem; color: #a1a1aa;'>Audio Similarity</div>
                            <div class='similarity-val'>{row['audio_similarity'] * 100:.1f}%</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

with col_right:
    st.write("### 🎚️ Recommendations")
    
    # Run the hybrid recommendation engine
    recs_df = get_hybrid_recommendations(
        seed_idx=seed_idx,
        audio_embeddings=audio_feats,
        metadata_embeddings=meta_feats,
        df_meta=df,
        k=k,
        w=w,
        apply_diversity=apply_diversity,
        max_per_artist=max_per_artist
    )
    
    # Compute before/after diversity comparisons
    raw_recs_no_diversity = get_hybrid_recommendations(
        seed_idx=seed_idx,
        audio_embeddings=audio_feats,
        metadata_embeddings=meta_feats,
        df_meta=df,
        k=k,
        w=w,
        apply_diversity=False
    )
    
    div_before = calculate_diversity_metric(raw_recs_no_diversity)
    div_after = calculate_diversity_metric(recs_df)
    
    # Render recommendations
    for rank, (idx, row) in enumerate(recs_df.iterrows(), 1):
        st.markdown(f"""
        <div class='track-card'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <div style='display: flex; align-items: center;'>
                    <div style='font-size: 1.5rem; font-weight: 800; color: #a1a1aa; margin-right: 1rem;'>#{rank}</div>
                    <div>
                        <div style='font-size: 1.15rem; font-weight: 600; color: #18181b;'>{row['title']}</div>
                        <div style='color: #71717a;'>{row['artist']}</div>
                        <span class='genre-badge'>{row['label']}</span>
                    </div>
                </div>
                <div style='text-align: right;'>
                    <div style='font-size: 0.8rem; color: #a1a1aa;'>Match Score</div>
                    <div class='similarity-val'>{row['hybrid_similarity'] * 100:.1f}%</div>
                    <div style='font-size: 0.7rem; color: #71717a;'>
                        Audio: {row['audio_similarity']*100:.0f}% | Meta: {row['metadata_similarity']*100:.0f}%
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    # Render diversity stats
    st.write("#### 📊 Recommendation Diversity Score")
    col_div1, col_div2 = st.columns(2)
    with col_div1:
        st.metric("Raw Recommendation Diversity", f"{div_before * 100:.0f}%", 
                  help="Ratio of unique artists in the top-N recommended songs without filters.")
    with col_div2:
        st.metric("With Diversity Filter (Max 1-2 per Artist)", f"{div_after * 100:.0f}%", 
                  delta=f"+{(div_after - div_before)*100:.0f}%" if div_after > div_before else "No Change",
                  help="Ratio of unique artists in the top-N recommended songs after applying filters.")

# --- Embedding Visualization section ---
st.write("---")
st.write("### 🧭 Interactive 2D Embedding Space Map")
st.write("This scatter plot visualizes the dataset. The **yellow star** is your selected seed track. The **red circles** are the top recommended tracks. Notice how the recommendations group together or locate inside the respective genre cluster!")

# Determine which embeddings to load and plot
if space_to_show == 'Audio Features':
    active_embeddings = audio_feats
    plot_title = f"GTZAN Audio feature space ({reduction_method.upper()} Projection)"
else:
    active_embeddings = meta_feats
    plot_title = f"Metadata Description Embedding space ({reduction_method.upper()} Projection)"

# Calculate reduced coordinates
coords = get_reduced_coordinates(active_embeddings, method=reduction_method)

# Dynamic Matplotlib plotting
fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
sns.set_theme(style="white")

# Plot all points as translucent dots colored by genre
genres_arr = df['label'].values
unique_genres = sorted(list(set(genres_arr)))
palette = sns.color_palette("husl", len(unique_genres))

for i, genre_name in enumerate(unique_genres):
    mask = genres_arr == genre_name
    ax.scatter(
        coords[mask, 0], 
        coords[mask, 1], 
        label=genre_name, 
        alpha=0.18, 
        s=30, 
        color=palette[i],
        edgecolor='none'
    )

# Highlight recommended tracks
rec_indices = recs_df['original_index'].values.astype(int)
ax.scatter(
    coords[rec_indices, 0], 
    coords[rec_indices, 1], 
    color='#ef4444', 
    edgecolor='black', 
    s=100, 
    marker='o', 
    label='Recommended', 
    zorder=5
)

# Number the recommendations
for rank, idx in enumerate(rec_indices, 1):
    ax.annotate(
        str(rank), 
        (coords[idx, 0], coords[idx, 1]),
        textcoords="offset points", 
        xytext=(0, 6), 
        ha='center', 
        fontsize=10, 
        fontweight='bold', 
        color='#991b1b',
        bbox=dict(boxstyle="round,pad=0.1", fc="yellow", alpha=0.8, ec="none")
    )

# Highlight the seed track as a large star
ax.scatter(
    coords[seed_idx, 0], 
    coords[seed_idx, 1], 
    color='#eab308', 
    edgecolor='black', 
    s=350, 
    marker='*', 
    label='Seed Track', 
    zorder=10
)

ax.set_title(plot_title, fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Component 1", fontsize=11)
ax.set_ylabel("Component 2", fontsize=11)
ax.legend(title='Legend', bbox_to_anchor=(1.04, 1), loc='upper left', frameon=True)
plt.tight_layout()

# Render plot in streamlit
st.pyplot(fig)
