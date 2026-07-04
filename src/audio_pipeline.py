import librosa
import numpy as np
import os

def extract_features(file_path):
    """
    Extracts 30 seconds of audio features from a WAV/MP3 file.
    Aggregates features using mean and variance, outputting a dictionary
    that matches the GTZAN features_30_sec.csv column names and structure.
    """
    try:
        # Load audio (downsample to 22050 Hz and convert to mono by default)
        y, sr = librosa.load(file_path, duration=30.0)
        
        # Length in samples
        length = len(y)
        
        # 1. Chroma STFT
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_stft_mean = float(np.mean(chroma))
        chroma_stft_var = float(np.var(chroma))
        
        # 2. RMS
        rms = librosa.feature.rms(y=y)
        rms_mean = float(np.mean(rms))
        rms_var = float(np.var(rms))
        
        # 3. Spectral Centroid
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_centroid_mean = float(np.mean(spec_cent))
        spectral_centroid_var = float(np.var(spec_cent))
        
        # 4. Spectral Bandwidth
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spectral_bandwidth_mean = float(np.mean(spec_bw))
        spectral_bandwidth_var = float(np.var(spec_bw))
        
        # 5. Rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        rolloff_mean = float(np.mean(rolloff))
        rolloff_var = float(np.var(rolloff))
        
        # 6. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        zero_crossing_rate_mean = float(np.mean(zcr))
        zero_crossing_rate_var = float(np.var(zcr))
        
        # 7. Harmony & Perceptual (HPSS decomposition)
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        harmony_mean = float(np.mean(y_harmonic))
        harmony_var = float(np.var(y_harmonic))
        perceptr_mean = float(np.mean(y_percussive))
        perceptr_var = float(np.var(y_percussive))
        
        # 8. Tempo (handling newer librosa API return formats)
        tempo_arr = librosa.feature.tempo(y=y, sr=sr)
        tempo = float(tempo_arr[0]) if hasattr(tempo_arr, '__len__') else float(tempo_arr)
        
        features = {
            'filename': os.path.basename(file_path),
            'length': length,
            'chroma_stft_mean': chroma_stft_mean,
            'chroma_stft_var': chroma_stft_var,
            'rms_mean': rms_mean,
            'rms_var': rms_var,
            'spectral_centroid_mean': spectral_centroid_mean,
            'spectral_centroid_var': spectral_centroid_var,
            'spectral_bandwidth_mean': spectral_bandwidth_mean,
            'spectral_bandwidth_var': spectral_bandwidth_var,
            'rolloff_mean': rolloff_mean,
            'rolloff_var': rolloff_var,
            'zero_crossing_rate_mean': zero_crossing_rate_mean,
            'zero_crossing_rate_var': zero_crossing_rate_var,
            'harmony_mean': harmony_mean,
            'harmony_var': harmony_var,
            'perceptr_mean': perceptr_mean,
            'perceptr_var': perceptr_var,
            'tempo': tempo
        }
        
        # 9. MFCCs (1 to 20)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(1, 21):
            features[f'mfcc{i}_mean'] = float(np.mean(mfccs[i-1]))
            features[f'mfcc{i}_var'] = float(np.var(mfccs[i-1]))
            
        return features
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

if __name__ == '__main__':
    # Simple test run on a synthesized sine wave if run directly
    import soundfile as sf
    test_wav = 'test_sine.wav'
    sr = 22050
    t = np.linspace(0, 3, sr * 3) # 3 seconds
    y = np.sin(2 * np.pi * 440 * t) # 440Hz A tone
    
    # Save test wav
    sf.write(test_wav, y, sr)
    print("Synthesized 3-second 440Hz test sine wave.")
    
    feats = extract_features(test_wav)
    if feats:
        print("Feature extraction successful!")
        print(f"Extracted {len(feats)} features. Keys include: {list(feats.keys())[:10]}...")
        print(f"Tempo: {feats['tempo']:.2f}")
    else:
        print("Feature extraction failed.")
        
    if os.path.exists(test_wav):
        os.remove(test_wav)
