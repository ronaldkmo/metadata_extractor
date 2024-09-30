from os.path import join
from tqdm import tqdm
import glob
import itertools
import pandas as pd
import os

headers = ['pitch', 'rhythm', 'strain', 'glottal_atk', 'nasal',
           'expressiveness', 'vibrato', 'resonance', 'voice_type',
           'pronunciation', 'timbre', 'breathing_type',
           'breathing', 'roughness', 'voice_char',
           'articulation']

annotation_paths = ['../CASBI_DS/Annotation/Short Sample/Bounces/Child',
                    '../CASBI_DS/Annotation/Short Sample/Bounces/Female',
                    '../CASBI_DS/Annotation/Short Sample/Bounces/Male',
                    '../PVQD']

annotation_paths = [glob.glob(join(p, '*')) for p in annotation_paths]
annotation_paths = list(itertools.chain.from_iterable(annotation_paths))

files = [glob.glob(join(p, '*.csv')) for p in annotation_paths]
files = list(itertools.chain.from_iterable(files))

pbar = tqdm(files)

summary = {}

for header in headers:
    summary[header] = []

for file in pbar:
    df = pd.read_csv(file)

    for header in headers:
        count = df[header].value_counts().rename_axis(header).reset_index(name='count')
        count['fname'] = file.split('/')[-2]
        summary[header].append(count)

results_path = 'results'
os.makedirs('results_path', exist_ok=True)

for key in summary:
    summary[key] = pd.concat(summary[key], ignore_index=True)

    output_path = join(results_path, f'{key}.csv')
    summary[key].to_csv(output_path, index=False)