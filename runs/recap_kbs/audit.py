from pathlib import Path
import csv,json,numpy as np
h=Path(__file__).resolve().parent
root=h.parents[1]
repo=root/'research/mobility_dynamics/impulse/orbit/public_eval/RECAP'
cities=['NYC','TKY','CA']
seeds=[3407,12050,2026]
