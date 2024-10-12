import glob
import logging
import os
from os import makedirs
from os.path import join
import csv
import hydra
from omegaconf import DictConfig
from tqdm import tqdm
import dotenv

logger = logging.getLogger(__name__)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Load environment variables from `.env`.
dotenv.load_dotenv(override=True)
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="conf", config_name="casbi")
def main(cfg: DictConfig) -> None:
    audio_path = cfg.input.audio_path

    # traverse over all sub-folders
    for path, d_names, f_names in os.walk(audio_path):
        # if the current folder is at the deepest level
        if d_names == []:
            print(path)
            process_audio(path, cfg)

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
    result_base_path = cfg.output.result_base_path

    extract_metadata = cfg.extract_metadata
    extract_spec_feats = cfg.extract_spec_feats
    extract_spectrograms = cfg.extract_spectrograms
    extract_posteriorgrams = cfg.extract_posteriorgrams
    extract_pitch_contour = cfg.extract_pitch_contour
    extract_amp_env = cfg.extract_amp_env

    out_folder_name = audio_folder.split('/')[-1].replace(' ', '_').lower()
    result_path = join(result_base_path, out_folder_name)
    makedirs(result_path, exist_ok=True)

    audios = get_audio_list(audio_folder)

    metadata_list = []
    pbar = tqdm(audios)

    for audio in pbar:
        fd_extractor = hydra.utils.instantiate(cfg.fd_feat_extract, result_path=result_path, _convert_="partial")
        td_extractor = hydra.utils.instantiate(cfg.td_feat_extract, result_path=result_path, _convert_="partial")

        out_fn = audio.split('/')[-1]
        out_fn_no_ext = out_fn.split('.')[0]
        folder_name = audio.split('/')[-2]

        metadata = []

        td_extractor.get_samples(audio)
        fd_extractor.get_samples(audio)

        if extract_metadata:
            pbar.set_description('Extracting metadata: {}'.format(join(folder_name, out_fn)))
            metadata.append(audio.split('/')[-1])
            metadata.extend(td_extractor.get_metadata())

        if extract_amp_env:
            pbar.set_description('Generating amplitude envelope: {}'.format(join(folder_name, out_fn)))
            amp_env, max_db = td_extractor.gen_amp_env(out_fn_no_ext)
            metadata.append(max_db)

        if extract_pitch_contour:
            pbar.set_description('Extracting pitch contour: {}'.format(join(folder_name, out_fn)))
            highest, lowest, voice_type = td_extractor.gen_pitch_contour(audio, out_fn_no_ext)
            metadata.append(highest)
            metadata.append(lowest)
            metadata.append(voice_type)

        if extract_spec_feats:
            pbar.set_description('Extracting spectral feats: {}'.format(join(folder_name, out_fn)))
            feats = fd_extractor.get_spec_feats()
            metadata.extend(feats)

        if extract_spectrograms:
            pbar.set_description('Generating spectrogram: {}'.format(join(folder_name, out_fn)))
            fd_extractor.gen_spectrogram(out_fn_no_ext)

        if extract_posteriorgrams:
            pbar.set_description('Extracting posteriorgram: {}'.format(join(folder_name, out_fn)))
            # midi posteriorgram
            td_extractor.gen_posteriorgram(audio, out_fn_no_ext)

        metadata_list.append(metadata)

    if extract_metadata:
        with open(join(str(result_path), csv_fn), 'w') as csv_file:
            writer = csv.writer(csv_file)
            cols = ["filename", "sample_rate", "duration", "is_mono", 'bpm', 'max_db', 'high_note', 'low_note', 'voice_type',
                    'avg_spec_cent', 'avg_spec_cont', 'avg_spec_flat']
            writer.writerow(cols)

            pbar = tqdm(metadata_list)
            for metadata in pbar:
                pbar.set_description('Exporting metadata...')
                writer.writerow(metadata)


if __name__ == '__main__':
    main()
