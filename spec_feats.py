import librosa
import numpy as np

def get_spec_feats(fn, env_fn, **kwargs):
    feats = []
    format_str = "{:.3f}"
    y, sr = librosa.load(fn, sr=None)

    hop_size = kwargs['hop_size']
    win_length = kwargs['win_length']
    n_fft = kwargs['n_fft']

    s_cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_size, win_length=win_length)
    s_cont = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_size, win_length=win_length)
    s_flat = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_size, win_length=win_length)
    
    avg_s_cent = np.average(s_cent)
    avg_s_cont = np.average(s_cont)
    avg_s_flat = np.average(s_flat)

    feats.append(avg_s_cent)
    feats.append(avg_s_cont)
    feats.append(avg_s_flat)
    #feats.append(format_str.format(stats.mode(tempos).mode))
    #feats.append(format_str.format(max_db))

    return feats
