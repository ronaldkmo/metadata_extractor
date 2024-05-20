#!/bin/sh
nohup python main.py --config-name="pvqd" input.audio_path=../data/pvqd/audio output.result_base_path=metadata/pvqd > extract_pvqd.txt 2>&1 &
