#!/bin/bash

current_date=$(date +"%Y-%m-%d")

#echo $current_date
git add .
git commit -m 'Updated on "$current_date" (v1.0)'
git push

