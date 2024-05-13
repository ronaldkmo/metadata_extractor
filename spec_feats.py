import librosa
import numpy as np
from os import makedirs
import matplotlib.pyplot as plt
from os.path import join

def gen_spectrogram(y, sr, n_fft, hop_length, log_spec):
    s = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)

    if log_spec:
        s = librosa.power_to_db(s, ref=np.max)

    return s

def get_spec_feats(fn, env_fn, **kwargs):
    feats = []
    format_str = "{:.3f}"
    y, sr = librosa.load(fn, sr=None)

    hop_size = kwargs['hop_size']
    n_fft = kwargs['n_fft']
    log_spec = kwargs['log_spec']
    result_path = kwargs['result_path']
    out_fn = kwargs['out_fn']

    s_cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_size)
    s_cont = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_size)
    s_flat = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_size)
    
    avg_s_cent = np.average(s_cent)
    avg_s_cont = np.average(s_cont)
    avg_s_flat = np.average(s_flat)

    feats.append(avg_s_cent)
    feats.append(avg_s_cont)
    feats.append(avg_s_flat)

    makedirs(join(result_path, 'spectrogram'), exist_ok=True)

    s = gen_spectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_size, log_spec=log_spec)

    fig, ax = plt.subplots()
    img = librosa.display.specshow(s, x_axis='time',
                                   y_axis='mel', sr=sr,
                                   fmax=8000, ax=ax)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')

    title = 'Mel Spectrogram'
    if log_spec:
        title = 'Log-Mel Spectrogram'

    ax.set(title=title)
    plt.savefig(join(result_path, 'spectrogram', out_fn))
    plt.close()



    #feats.append(format_str.format(stats.mode(tempos).mode))
    #feats.append(format_str.format(max_db))

    return feats
