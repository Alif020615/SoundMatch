import numpy as np
import pandas as pd
import os
from sentence_transformers import SentenceTransformer

def generate_mock_metadata(df):
    """
    Generates mock artist names, track titles, and descriptive text for the GTZAN dataset.
    The mock data is generated deterministically using filename fields.
    """
    mock_artists = {
        'blues': ['Muddy Waters Tribute', 'BB King Inspired', 'The Delta Stompers', 'Chicago Blue Band', 'Memphis Groove', 'Blind Boy & Friends', 'Stevie Ray Fan Club', 'Albert King Group', 'Robert Johnson Disciple', 'Harmonica Slim'],
        'classical': ['Vienna Philharmonic Ensemble', 'Amadeus Chamber Players', 'Bach Baroque Group', 'Ludwig Piano Trio', 'Chopin Nocturnes Project', 'Tchaikovsky Symphony Club', 'Mozart Sonata Players', 'The Cello Collective', 'Debussy Impressionists', 'London Symphony Solos'],
        'country': ['Nashville Skyline', 'Dolly Parton Fanatics', 'The Outlaw Bandits', 'Bluegrass Pickers', 'Johnny Cash Echoes', 'The Rodeo Stars', 'Texas Troubadours', 'Alabama Highway', 'Grand Ole Players', 'Banjo Bill'],
        'disco': ['Studio 54 Echoes', 'Donna Summer Tribute', 'Bee Gees Groove', 'Funky Town Players', 'The Glitter Kings', 'Disco Inferno Band', 'Saturdays Night Fever', 'Mirror Ball Symphony', 'Synth Wave Disco', 'The Brass Funkers'],
        'hiphop': ['DJ Scratch Master', 'The Bronx Beats', 'Golden Era Syndicate', 'Lo-Fi Lounge', 'Rhyme & Reason', 'West Coast Collective', 'Trap Star Beats', 'East Coast BoomBap', '808 Sub Bass', 'Flow Masters'],
        'jazz': ['Miles Davis Tribute', 'The Coltrane Quartet', 'Bebop Giants', 'Blue Note Collective', 'Smooth Jazz Project', 'New Orleans Dixieland', 'Ella Vocals Group', 'The Swing Kings', 'Vibraphone Sessions', 'Cool Jazz Quintet'],
        'metal': ['Black Sabbath Disciples', 'Iron Maiden Echoes', 'Thrash Metal Syndicate', 'Doom Metal Masters', 'Death Growl Ensemble', 'Power Metal Shredders', 'Symphonic Metal Group', 'Progressive Riffs', 'The Headbangers', 'Heavy Metal Thunder'],
        'pop': ['Synthesized Dreams', 'The Chart Toppers', 'Teen Idol Project', 'Dance Pop Syndicate', 'Acoustic Pop Duet', 'Chameleon Melodies', 'Electro Pop Crew', 'Vocal Harmony Club', 'Glitch Pop Beats', 'Summer Anthems'],
        'reggae': ['Bob Marley Echoes', 'Dub Roots Syndicate', 'Kingston Ska Club', 'Rastafarian Rhythms', 'The Rocksteady Players', 'Dancehall Kings', 'Sunsplash Band', 'One Love Orchestra', 'The Dubmasters', 'Stepping Razor Fanatics'],
        'rock': ['Led Zeppelin Echoes', 'The Grunge Rebels', 'Classic Rock Revival', 'Indie Garage Band', 'Psychedelic Voyage', 'Arena Rock Giants', 'Punk Rock Riot', 'Alternative Echo', 'The Guitar Heroes', 'Southern Rock Stars']
    }
    
    artists = []
    titles = []
    descriptions = []
    
    for idx, row in df.iterrows():
        filename = row['filename']
        genre = row['label']
        tempo = row['tempo']
        
        # Extract track index from filename (e.g. blues.00045.wav -> 45)
        try:
            track_num = int(filename.split('.')[1])
        except Exception:
            track_num = idx
            
        # Select artist deterministically
        artist_list = mock_artists.get(genre, ['Generic Artist'])
        artist_idx = track_num % len(artist_list)
        artist = artist_list[artist_idx]
        
        # Creative title
        title = f"{genre.capitalize()} Track {track_num}"
        
        # Generate description text using audio features to make it content-aware
        tempo_str = "moderate"
        if tempo > 130:
            tempo_str = "fast-paced"
        elif tempo < 90:
            tempo_str = "slow and expressive"
            
        brightness = "bright and crisp" if row['spectral_centroid_mean'] > 2200 else "warm and mellow"
        energy = "energetic" if row['rms_mean'] > 0.12 else "calm and intimate"
        
        description = (
            f"A {energy}, {tempo_str} {genre} song by {artist}. "
            f"This piece features a {brightness} timbre with a tempo of {tempo:.1f} BPM, "
            f"showcasing key characteristics of the {genre} genre."
        )
        
        artists.append(artist)
        titles.append(title)
        descriptions.append(description)
        
    df_meta = df.copy()
    df_meta['artist'] = artists
    df_meta['title'] = titles
    df_meta['description'] = descriptions
    
    return df_meta

def embed_descriptions(descriptions, model_name='all-MiniLM-L6-v2'):
    """
    Generates text embeddings for track descriptions using sentence-transformers.
    """
    print(f"Loading sentence-transformers model: {model_name}...")
    model = SentenceTransformer(model_name)
    print("Generating metadata embeddings...")
    embeddings = model.encode(descriptions, show_progress_bar=True)
    return embeddings
