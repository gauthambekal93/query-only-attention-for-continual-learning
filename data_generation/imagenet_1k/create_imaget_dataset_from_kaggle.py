# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 19:41:46 2026

@author: gauthambekal93
"""

import os

os.environ["KAGGLEHUB_CACHE"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../datasets/imagenet_1k")

import kagglehub

# Download latest version
path = kagglehub.competition_download('imagenet-object-localization-challenge')

print("Path to competition files:", path)