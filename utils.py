from basic_pitch.inference import predict, Model
import librosa
import numpy as np
from os.path import join, exists
from os import makedirs
import matplotlib.pyplot as plt
from scipy import stats
from pyin import pyin
import pretty_midi

import logging
logger = logging.getLogger(__name__)

def get_amp_env(y, sr, out_fn, export=True, **kwargs):
    amin = 1e-10
    hop_size = kwargs['hop_size']
    result_path = kwargs['result_path']
    win_length = kwargs['win_length']
    fig_width = kwargs['fig_width']
    fig_height = kwargs['fig_height']

    amp_env = []

    dbs = 20 * np.log10(np.maximum(np.abs(y), amin))
    max_db = max(dbs)

    # calculate amplitude envelope for each frame
    for i in range(0, len(dbs), hop_size):
        amp_env_current_frame = max(dbs[i:i + win_length])
        amp_env.append(amp_env_current_frame)

    if export:
        makedirs(join(result_path, 'amp_env'), exist_ok=True)

        frames = range(len(amp_env))
        t = librosa.frames_to_time(frames, sr=sr, hop_length=hop_size)
        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(t, amp_env, color="r")
        plt.ylim((-100, 0))
        plt.ylabel('dB')
        plt.xlabel('Time (s)')
        plt.title('Amplitude Envelope')
        plt.savefig(join(result_path, 'amp_env', out_fn))
        plt.close()

    return np.array(amp_env), max_db

def get_bpm(y, sr):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    dtempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)

    return dtempo

def get_metadata(fn, env_fn, **kwargs):
    metadata = []
    format_str = "{:.2f}"
    y, sr = librosa.load(fn, sr=None)
    tempos = get_bpm(y, sr)
    amp_env, max_db = get_amp_env(y, sr, env_fn, **kwargs)

    metadata.append(fn)
    metadata.append(sr)
    metadata.append(format_str.format(librosa.get_duration(y=y, sr=sr)))
    metadata.append(True if len(y.shape) == 1 else False)
    metadata.append(format_str.format(stats.mode(tempos).mode))
    metadata.append(format_str.format(max_db))

    return metadata

def get_pitch_contour(audio_fn, sr, out_fn, **kwargs):
    hop_size = kwargs['hop_size']
    win_length = kwargs['win_length']
    result_path = kwargs['result_path']
    fig_width = kwargs['fig_width']
    fig_height = kwargs['fig_height']

    pitch, _ = pyin(audio_fn, inputSampleRate=None, frame_length=win_length, hop_length=hop_size)
    pitch[pitch < 0] = 0

    notes = []
    for p in pitch:
        if p == 0:
            notes.append(np.nan)
        else:
            notes.append(librosa.hz_to_midi(p)[0])

    try:
        highest_note = librosa.midi_to_note(np.nanmax(notes), unicode=False)
        lowest_note = librosa.midi_to_note(np.nanmin(notes), unicode=False)

    except ValueError as e:
        highest_note = '-'
        lowest_note = '-'
        logger.error('Non-singing voice detected: {}'.format(audio_fn))

    times = librosa.frames_to_time(range(len(notes)), sr=sr, hop_length=hop_size)
  
    plt.figure(figsize=(fig_width, fig_height))
    plt.plot(times, notes, color="r")
    plt.ylabel('MIDI Note (C4=60)')
    plt.xlabel('Time (s)')
    plt.title('Pitch Contour')

    makedirs(join(result_path, 'pitch_contour'), exist_ok=True)

    plt.savefig(join(result_path, 'pitch_contour', out_fn))
    plt.close()

    return highest_note, lowest_note


def save_piano_roll(audio_fn, start_pitch, end_pitch, out_fn, result_path, sr=22050, fig_width=6, fig_height=4):
    model_output, midi_data, note_events = predict(audio_fn)
    piano_roll = midi_data.get_piano_roll(sr)[start_pitch:end_pitch]
    makedirs(join(result_path, 'posteriorgram'), exist_ok=True)
    plt.figure(figsize=(fig_width, fig_height))
    plt.ylabel('Note')
    plt.xlabel('Time (s)')

    try:
        # Use librosa's specshow function for displaying the piano roll
        librosa.display.specshow(piano_roll,
                hop_length=1, sr=sr, x_axis='time', y_axis='cqt_note',
                fmin=pretty_midi.note_number_to_hz(start_pitch),
                )


        plt.title('Posteriorgram')

        plt.savefig(join(result_path, 'posteriorgram', out_fn))
        plt.close()

    except Exception as e:
        logger.error('No MIDI event detected: {}'.format(audio_fn))

        plt.ylabel('Note')
        plt.xlabel('Time (s)')
        plt.title('Error - No MIDI event detected.')

        plt.savefig(join(result_path, 'posteriorgram', out_fn))
        plt.close()

