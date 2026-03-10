# evaluate.py
import sys
import pandas as pd
from src.inference import UrduASR

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')

CLIPS_DIR = r'C:\Users\omar_\Desktop\Deep Learning\asr_prod\data\raw\cv-corpus-24.0-2025-12-05-ur\cv-corpus-24.0-2025-12-05\ur\clips'
TSV_PATH  = r'C:\Users\omar_\Desktop\Deep Learning\asr_prod\data\raw\cv-corpus-24.0-2025-12-05-ur\cv-corpus-24.0-2025-12-05\ur\validated.tsv'

asr     = UrduASR()
df      = pd.read_csv(TSV_PATH, sep='\t')
samples = df.sample(20, random_state=42)

correct = 0
total   = 0

print("=" * 75)
print(f"{'ACTUAL':<30} {'PREDICTED':<30} {'MATCH'}")
print("=" * 75)

for _, row in samples.iterrows():
    clip_path = CLIPS_DIR + "\\" + row['path']
    try:
        predicted = asr.predict(clip_path)
        actual    = str(row['sentence'])
        match     = predicted.strip() == actual.strip()
        if match:
            correct += 1
        total += 1
        m = "OK" if match else "XX"
        print(f"{actual:<30} {predicted:<30} {m}")
    except Exception as e:
        print(f"Error on {row['path']}: {e}")

print("=" * 75)
print(f"Accuracy: {correct}/{total} ({correct/total*100:.1f}%)")
