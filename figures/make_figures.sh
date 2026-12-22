#!/bin/bash
# Usage, from the root of the repository: bash figures/make_figures.sh <output folder>
R=tables/results
S=tables/summary
py() { uv run --no-project --python 3.12 --with matplotlib --with pandas --with numpy python "$@"; }
py figures/fig_1.py "$1"
py figures/fig_2.py $R "$1"
py figures/fig_3.py $S "$1"
py figures/fig_4.py $R "$1"
py figures/fig_5.py $S "$1" $R
py figures/fig_6.py $R "$1" ana
py figures/fig_6.py $R "$1" ek
