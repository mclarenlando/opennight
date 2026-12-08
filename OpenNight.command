#!/bin/bash
# Double-click this file to open OpenNight.
cd "$(dirname "$0")"
if ! python3 -c "import numpy,pandas,sklearn,joblib" 2>/dev/null; then
  echo "Setting up for the first time. This takes a minute..."
  python3 -m pip install --user numpy pandas scikit-learn joblib
fi
python3 app.py
echo; echo "OpenNight has stopped. You can close this window."
