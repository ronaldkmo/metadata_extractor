import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import yaml
from omegaconf import DictConfig, OmegaConf
import hydra
import csv
from tqdm import tqdm
import glob
from os.path import join
import utils

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg : DictConfig) -> None:

    audio_path = cfg.input.audio_path
    csv_path = cfg.output.csv_path
    result_path = cfg.output.result_path

    hop_size = cfg.transform.hop_size
    win_length = cfg.transform.win_length

    audios = sorted(glob.glob(join(audio_path, '*')))
    '''
    audios = ['../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_81.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_82.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_83.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_84.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_85.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_86.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_87.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_88.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_89.wav',
            '../data/voice_dataset/audio/Short Sample/Bounces/Male/Male UK/Male_Uk_90.wav',
            ]
    '''

    with open(csv_path, 'w') as csv_file:
        writer = csv.writer(csv_file)
        cols = ["filename", "sample_rate", "duration", "is_mono", 'bpm', 'max_db', 'high_note', 'low_note']
        writer.writerow(cols)

        for audio in tqdm(audios):
            fn = audio.split('/')[-1]
            fn_no_ext = fn.split('.')[0]

            metadata = utils.get_metadata(audio, csv_path, fn_no_ext, hop_size=hop_size, win_length=win_length, result_path=result_path)
            highest, lowest = utils.get_pitch_contour(audio, metadata[1], fn_no_ext, hop_size=hop_size, win_length=win_length, result_path=result_path)

            # midi posteriorgram
            utils.save_piano_roll(audio,0,127,fn_no_ext, result_path, metadata[1])

            metadata.append(highest)
            metadata.append(lowest)

            writer.writerow(metadata)
if __name__ == '__main__':
    main()
