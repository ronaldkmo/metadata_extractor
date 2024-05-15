import glob
import logging
import os
from os import makedirs
from os.path import join
import csv
import librosa

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

import spec_feats
import utils

logger = logging.getLogger(__name__)

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    audio_path = cfg.input.audio_path

    audio_folders = glob.glob(join(audio_path, "*"))

    for audio_folder in audio_folders:
        process_audio(audio_folder, cfg)

    logger.info('Done')


def get_audio_list(audio_folder):
    audios = []

    audios += glob.iglob(join(audio_folder, '*.wav'), recursive=True)
    audios += glob.iglob(join(audio_folder, '*.mp3'), recursive=True)
    audios += glob.iglob(join(audio_folder, '*.aif'), recursive=True)
    audios = sorted(audios)

    return audios


def process_audio(audio_folder, cfg):
    csv_fn = cfg.output.csv_fn
    hop_size = cfg.transform.hop_size
    n_fft = cfg.transform.n_fft
    log_spec = cfg.transform.log_spec
    win_length = n_fft
    start_pitch = cfg.transform.start_pitch
    end_pitch = cfg.transform.end_pitch

    result_base_path = cfg.output.result_base_path
    fig_width = cfg.output.fig_width
    fig_height = cfg.output.fig_height

    extract_metadata = cfg.extract_metadata
    extract_spec_feats = cfg.extract_spec_feats
    extract_posteriorgram = cfg.extract_posteriorgram
    extract_pitch_contour = cfg.extract_pitch_contour

    out_folder_name = audio_folder.split('/')[-1].replace(' ', '_').lower()
    result_path = join(result_base_path, out_folder_name)
    makedirs(result_path, exist_ok=True)

    audios = get_audio_list(audio_folder)

    metadata_list = []
    pbar = tqdm(audios)

    for audio in pbar:
        fn = audio.split('/')[-1]
        fn_no_ext = fn.split('.')[0]
        folder_name = audio.split('/')[-2]

        metadata = []

        _, sr = librosa.load(audio, sr=None)

        if extract_metadata:
            pbar.set_description('Extracting metadata: {}'.format(join(folder_name, fn)))
            metadata = utils.get_metadata(audio, fn_no_ext, n_fft=n_fft, hop_size=hop_size, result_path=result_path,
                                          win_length=win_length, fig_width=fig_width, fig_height=fig_height)

        if extract_spec_feats:
            pbar.set_description('Extracting spectral feats: {}'.format(join(folder_name, fn)))
            feats = spec_feats.get_spec_feats(audio, fn_no_ext, n_fft=n_fft, hop_size=hop_size,
                                              result_path=result_path, out_fn=fn_no_ext, log_spec=log_spec)
            metadata.extend(feats)

        if extract_pitch_contour:
            pbar.set_description('Extracting pitch contour: {}'.format(join(folder_name, fn)))
            highest, lowest = utils.get_pitch_contour(audio, sr, fn_no_ext, hop_size=hop_size,
                                                      result_path=result_path, win_length=win_length,
                                                      fig_width=fig_width, fig_height=fig_height)
            metadata.append(highest)
            metadata.append(lowest)

        if extract_posteriorgram:
            pbar.set_description('Extracting posteriorgram: {}'.format(join(folder_name, fn)))
            # midi posteriorgram
            utils.save_piano_roll(audio, start_pitch, end_pitch, fn_no_ext, result_path, sr,
                                  fig_width=fig_width, fig_height=fig_height)

        metadata_list.append(metadata)

    if extract_metadata:
        with open(join(str(result_path), csv_fn), 'w') as csv_file:
            writer = csv.writer(csv_file)
            cols = ["filename", "sample_rate", "duration", "is_mono", 'bpm', 'max_db', 'high_note', 'low_note',
                    'avg_spec_cent', 'avg_spec_cont', 'avg_spec_flat']
            writer.writerow(cols)

            pbar = tqdm(metadata_list)
            for metadata in pbar:
                pbar.set_description('Exporting metadata...')
                writer.writerow(metadata)


if __name__ == '__main__':
    main()
