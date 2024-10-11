import pandas as pd
import librosa
import os
from tqdm import tqdm

def note_to_midi(col: pd.Series):
    return col.apply(
        lambda x: librosa.note_to_midi(x)
        if x != '-'
        else -1
    )

def gen_satb(col_range):
    return col_range.apply(
        lambda x: satb([x['low_midi'], x['high_midi']])
        if x['low_midi'] != -1
        else '',
        axis =1
    )

def satb(v_range: list):
    vocal_types = ''
    max_overlap = -1

    for satb_range in satb_ranges:
        num_overlap = max(0, min(v_range[1], satb_range['range'][1]) - max(v_range[0], satb_range['range'][0]))
        # multiple labels
        '''
        if max_overlap == num_overlap:
            vocal_types += satb_range['type']
        elif max_overlap < num_overlap:
            vocal_types = satb_range['type']
            max_overlap = num_overlap
        '''
        if max_overlap < num_overlap:
            vocal_types = satb_range['type']
            max_overlap = num_overlap

    if vocal_types == '':
        vocal_types = 'N/A'

    return vocal_types

if __name__ == '__main__':
    root_path = '/Users/ronaldmo/Downloads/project/CASBI/CASBI_DS/Annotation/Short Sample/Bounces'
    folder_list = []

    for root, d_names, f_names in os.walk(root_path):
        if 'metadata' in d_names:
            folder_list.append(root)

    pbar = tqdm(folder_list)

    for folder in pbar:
        metadata_path = f'{folder}/metadata/metadata.csv'
        df = pd.read_csv(metadata_path)

        if 'satb_type' not in df.columns:
            pbar.set_description(f'Processing file {metadata_path}')

            satb_ranges = [{'type': 'B', 'range': ['E2', 'C4']},
                           {'type': 'T', 'range': ['C3', 'F4']},
                           {'type': 'A', 'range': ['G3', 'D5']},
                           {'type': 'S', 'range': ['C4', 'A5']}]

            satb_ranges = [{'type': satb_range['type'], 'range': [librosa.note_to_midi(r) for r in satb_range['range']]} for satb_range in satb_ranges]

            df['low_midi'] = note_to_midi(df['low_note'])
            df['high_midi'] = note_to_midi(df['high_note'])
            df['satb_type'] = gen_satb(df[['low_midi', 'high_midi']])
            df.drop(['low_midi', 'high_midi'], axis=1, inplace=True)

            df.to_csv(metadata_path, index=False)
        else:
            pbar.set_description(f'Skipped file {metadata_path}')