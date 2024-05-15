import librosa
import numpy as np
from os import makedirs
import matplotlib.pyplot as plt
from os.path import join
from extractor.feat_extractor import FeatExtractor


class FDFeatExtractor(FeatExtractor):
    def __init__(self, n_fft, hop_size, win_length, fig_width, fig_height, result_path, font_size, log_spec=True):
        super().__init__(result_path, hop_size, win_length, fig_width, fig_height)
        self.n_fft = n_fft
        self.log_spec = log_spec
        self.format_str = "{:.3f}"
        makedirs(join(self.result_path, 'spectrogram'), exist_ok=True)        
        plt.rcParams.update({'font.size': font_size})
        
    def gen_spectrogram(self, spec_out_fn):
        s = librosa.feature.melspectrogram(y=self.y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_size)

        if self.log_spec:
            s = librosa.power_to_db(s, ref=np.max)

        fig, ax = plt.subplots()
        fig.set_size_inches(self.fig_width, self.fig_height)
        img = librosa.display.specshow(s, x_axis='time',
                                       y_axis='mel', sr=self.sr,
                                       fmax=8000, ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')

        title = 'Mel Spectrogram'
        if self.log_spec:
            title = 'Log-Mel Spectrogram'

        ax.set(title=title)
        plt.savefig(join(self.result_path, 'spectrogram', spec_out_fn))
        plt.close()

    def check(self):
        print(self.y.shape, self.sr)

    def get_spec_feats(self):
        feats = []

        s_cent = librosa.feature.spectral_centroid(y=self.y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_size)
        s_cont = librosa.feature.spectral_contrast(y=self.y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_size)
        s_flat = librosa.feature.spectral_flatness(y=self.y, n_fft=self.n_fft, hop_length=self.hop_size)

        avg_s_cent = np.average(s_cent)
        avg_s_cont = np.average(s_cont)
        avg_s_flat = np.average(s_flat)

        feats.append(avg_s_cent)
        feats.append(avg_s_cont)
        feats.append(avg_s_flat)

        # feats.append(format_str.format(stats.mode(tempos).mode))
        # feats.append(format_str.format(max_db))

        return feats


if __name__ == '__main__':
    pass
