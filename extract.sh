#!/bin/sh
nohup python main.py input.audio_path=../data/voice_dataset/audio/Short\ Sample/Bounces/Male/Male\ Spain output.result_path=results/male_spain > extract.txt 2>&1 & 
