import librosa


def get_samples(fn):
    y, sr = librosa.load(fn, sr=None)
    return y, sr

