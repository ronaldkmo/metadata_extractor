from basic_pitch.inference import predict
import librosa
import numpy as np
from os.path import join
from os import makedirs
import matplotlib.pyplot as plt
from scipy import stats
from pyin import pyin
import pretty_midi
from extractor.feat_extractor import FeatExtractor
import logging
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings("ignore")

class TDFeatExtractor(FeatExtractor):
    def __init__(self, hop_size, win_length, result_path, start_pitch, end_pitch, fig_width, fig_height, font_size):
        super().__init__(result_path, hop_size, win_length, fig_width, fig_height)
        self.start_pitch = start_pitch
        self.end_pitch = end_pitch
        

        makedirs(join(self.result_path, 'amp_env'), exist_ok=True)
        makedirs(join(self.result_path, 'pitch_contour'), exist_ok=True)
        
        plt.rcParams.update({'font.size': font_size})


    def gen_amp_env(self, env_out_fn, export=True):
        amin = 1e-10
        amp_env = []
        format_str = "{:.2f}"

        dbs = 20 * np.log10(np.maximum(np.abs(self.y), amin))
        max_db = max(dbs)

        # calculate amplitude envelope for each frame
        for i in range(0, len(dbs), self.hop_size):
            amp_env_current_frame = max(dbs[i:i + self.win_length])
            amp_env.append(amp_env_current_frame)

        if export:
            frames = range(len(amp_env))
            t = librosa.frames_to_time(frames, sr=self.sr, hop_length=self.hop_size)
            plt.figure(figsize=(self.fig_width, self.fig_height))
            plt.plot(t, amp_env, color="r")
            plt.ylim((-100, 0))
            plt.ylabel('dB')
            plt.xlabel('Time (s)')
            plt.title('Amplitude Envelope')
            plt.savefig(join(self.result_path, 'amp_env', env_out_fn))
            plt.close()

        return np.array(amp_env), format_str.format(max_db)

    def get_bpm(self):
        onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        dtempo = librosa.feature.tempo(onset_envelope=onset_env, sr=self.sr, aggregate=None)

        return dtempo

    def get_metadata(self):
        metadata = []
        format_str = "{:.2f}"

        tempos = self.get_bpm()

        metadata.append(self.sr)
        metadata.append(format_str.format(librosa.get_duration(y=self.y, sr=self.sr)))
        metadata.append(True if len(self.y.shape) == 1 else False)
        metadata.append(format_str.format(stats.mode(tempos).mode))

        return metadata

    def gen_pitch_contour(self, audio_fn, out_fn):
        pitch, _ = pyin(audio_fn, inputSampleRate=None, frame_length=self.win_length, hop_length=self.hop_size)
        pitch[pitch < 0] = 0

        notes = []
        for p in pitch:
            if p == 0:
                notes.append(np.nan)
            else:
                notes.append(librosa.hz_to_midi(p)[0])
                
        plt.figure(figsize=(self.fig_width, self.fig_height))
      
        try:
            highest_note = librosa.midi_to_note(np.nanmax(notes), unicode=False)
            lowest_note = librosa.midi_to_note(np.nanmin(notes), unicode=False)
            title = 'Pitch Contour'
            
            max_pitch = int(np.nanmax(notes)) + 5
            min_pitch = int(np.nanmin(notes)) - 5
            
            self.y_labels = librosa.midi_to_note(np.arange(min_pitch, max_pitch))
            self.y_values = np.arange(min_pitch, max_pitch)
            plt.yticks(self.y_values, self.y_labels)      
        except ValueError:
            highest_note = '-'
            lowest_note = '-'
            logger.error('\n')
            logger.error(f'Non-singing voice detected: {audio_fn}')
            title = 'Pitch Contour: Non-singing voice'

        times = librosa.frames_to_time(range(len(notes)), sr=self.sr, hop_length=self.hop_size)
        
        plt.plot(times, notes, color="r")
        plt.ylabel('Note')
        plt.xlabel('Time (s)')
        plt.title(title)

        plt.savefig(join(self.result_path, 'pitch_contour', out_fn))
        plt.close()

        return highest_note, lowest_note

    def gen_posteriorgram(self, audio_fn, out_fn):
        model_output, midi_data, note_events = predict(audio_fn)
        
        piano_roll = midi_data.get_piano_roll(self.sr)[self.start_pitch:self.end_pitch]

        makedirs(join(self.result_path, 'posteriorgram'), exist_ok=True)
        plt.figure(figsize=(self.fig_width, self.fig_height))

        try:
            # Use librosa's specshow function for displaying the piano roll
            librosa.display.specshow(piano_roll, hop_length=1, sr=self.sr, x_axis='time', y_axis='cqt_note',
                                     fmin=pretty_midi.note_number_to_hz(self.start_pitch),)

            plt.title('Posteriorgram')

        except Exception:
            logger.error('\n')
            logger.error(f'No MIDI event detected: {audio_fn}')
            plt.title('Posteriorgram - No MIDI event detected.')

        plt.ylabel('Note')
        plt.xlabel('Time (s)')

        plt.savefig(join(self.result_path, 'posteriorgram', out_fn))
        plt.close()

