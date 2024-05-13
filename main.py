import os
from omegaconf import DictConfig, OmegaConf
import hydra
import csv
from tqdm import tqdm
import glob
from os.path import join
from os import makedirs
import utils 
import spec_feats

import logging
logger = logging.getLogger(__name__)

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg : DictConfig) -> None:
    audio_path = cfg.input.audio_path
    csv_path = cfg.output.csv_path
    result_path = cfg.output.result_path
    makedirs(result_path, exist_ok=True)

    hop_size = cfg.transform.hop_size
    n_fft = cfg.transform.n_fft
    log_spec = cfg.transform.log_spec
    win_length = n_fft

    audios = sorted(glob.glob(join(audio_path, '*')))

    with open(csv_path, 'w') as csv_file:
        writer = csv.writer(csv_file)
        cols = ["filename", "sample_rate", "duration", "is_mono", 'bpm', 'max_db', 'high_note', 'low_note', 'avg_spec_cent', 'avg_spec_cont', 'avg_spec_flat']
        writer.writerow(cols)

        for audio in tqdm(audios):
            fn = audio.split('/')[-1]
            fn_no_ext = fn.split('.')[0]

            metadata = utils.get_metadata(audio, fn_no_ext, n_fft=n_fft, hop_size=hop_size, result_path=result_path, win_length=win_length)
            feats = spec_feats.get_spec_feats(audio, fn_no_ext, n_fft=n_fft, hop_size=hop_size,
                                              result_path=result_path, out_fn=fn_no_ext, log_spec=log_spec)

            highest, lowest = utils.get_pitch_contour(audio, metadata[1], fn_no_ext, hop_size=hop_size, result_path=result_path, win_length=win_length)
            # midi posteriorgram
            utils.save_piano_roll(audio,0,127,fn_no_ext, result_path, metadata[1])

            metadata.append(highest)
            metadata.append(lowest)
            metadata.extend(feats)

            writer.writerow(metadata)

    logger.info('Done')


if __name__ == '__main__':
    main()
