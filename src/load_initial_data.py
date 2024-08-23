import pandas as pd
from pathlib import Path

current_dir = Path(__file__).parent
path = current_dir.parent / "datas" / "village_questions_answers_customs_25.csv"
df = pd.read_csv(path)
df = df.drop(columns=["id","name"])
