LOAN APPROVAL PREDICTION PROJECT - RUN GUIDE

1. Install Python 3.10-3.12 (recommended) and VS Code.
2. Extract this folder.
3. Double-click run_project.bat, OR open a terminal in this folder and run:
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
4. Open the Local URL printed in the terminal (usually http://localhost:8501).

The app loads loan_model.pkl from this folder. The training script now reads the CSV
from the same folder, rather than a fixed computer-specific path.

This is an educational demonstration, not a real lending decision system.
