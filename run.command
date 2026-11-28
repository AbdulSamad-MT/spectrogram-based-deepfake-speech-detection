#!/bin/bash
# Double-click in Finder to run the full setup and experiments in Terminal.
cd "$(dirname "$0")"
bash run.sh
echo
read -n 1 -s -r -p "Press any key to close."
