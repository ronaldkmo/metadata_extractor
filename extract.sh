#!/bin/sh
nohup python main.py input.audio_path=../data/voice_dataset/audio/Short\ Sample/Bounces/Female output.result_base_path=metadata > extract.txt 2>&1 & 
