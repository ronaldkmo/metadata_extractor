import librosa


class FeatExtractor:
    def __init__(self, result_path, hop_size, win_length, fig_width, fig_height):
        self.y = None
        self.sr = None
        self.result_path = result_path
        self.fig_width = fig_width
        self.fig_height = fig_height
        self.hop_size = hop_size
        self.win_length = win_length
        

    def get_samples(self, audio_fn):
        self.y, self.sr = librosa.load(audio_fn, sr=None)
