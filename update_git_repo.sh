#!/bin/bash

current_date=$(date +"%Y-%m-%d")
comment="Updated on $current_date (v1.0)"

git add .
git commit -m "$comment"
git push

