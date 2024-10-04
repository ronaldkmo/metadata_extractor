import os, sys
dir = os.path.dirname(os.path.realpath(__file__))
srcpath = dir + '/src'
sys.path.append(srcpath)

import pYINmain
import numpy as np
from YinUtil import RMS
import librosa
import matplotlib.pyplot as plt
from os.path import join

def pyin(filename, inputSampleRate=44100, channels=1, frame_length=2048, hop_length=256, lowAmp=0.25, onsetSensitivity=0.7, pruneThresh=0.1):
    audio, fs = librosa.load(filename, sr=inputSampleRate)
    pYinInst = pYINmain.PyinMain()
    pYinInst.initialise(channels = channels, inputSampleRate = inputSampleRate, stepSize = hop_length, blockSize = frame_length,
                   lowAmp = lowAmp, onsetSensitivity = onsetSensitivity, pruneThresh = pruneThresh)
    
    pYinInst.m_yin.m_yinBufferSize = int(frame_length/2)
    all_frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    rmslist = []
    
    for frame in all_frames.T:
        fs, rms = pYinInst.process(frame)
        rmslist.append(rms)
    
    monoPitch = pYinInst.getSmoothedPitchTrack()
    pitchlist = [ii.values for ii in fs.m_oSmoothedPitchTrack]
    
    return np.array(pitchlist), np.array(rmslist)

if __name__ == "__main__":
    root_dir = '/Users/ronaldmo/Downloads/project/CASBI/CASBI_DS/Short Sample/Bounces/Male/Male UK/'
    output_dir = 'pyin_out'
    fns = ['Male_Uk_81.wav', 'Male_Uk_84.wav']

    for fn in fns:
        audio_fn = join(root_dir, fn)
        pitch, _ = pyin(audio_fn)
        pitch = pitch.ravel()

        np.savetxt(join(output_dir, fn.split('.')[0] + '.txt'), pitch, delimiter=',')
        pitch[pitch <= 0] = float("0")
        index = range(pitch.shape[0])
        time_idx = librosa.frames_to_time(index, sr=44100, hop_length=256)

        plt.plot(time_idx, pitch)
        plt.savefig(join(output_dir, fn.split('.')[0] + '.png'))
        plt.close()