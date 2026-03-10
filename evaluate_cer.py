# evaluate_cer.py
import sys
import pandas as pd
from src.inference import UrduASR

sys.stdout.reconfigure(encoding='utf-8')

CLIPS_DIR = r'C:\Users\omar_\Desktop\Deep Learning\asr_prod\data\raw\cv-corpus-24.0-2025-12-05-ur\cv-corpus-24.0-2025-12-05\ur\clips'
TSV_PATH  = r'C:\Users\omar_\Desktop\Deep Learning\asr_prod\data\raw\cv-corpus-24.0-2025-12-05-ur\cv-corpus-24.0-2025-12-05\ur\validated.tsv'


def cer(actual, predicted):
    """Character Error Rate using edit distance."""
    a, p  = list(actual), list(predicted)
    la, lp = len(a), len(p)

    # Build edit distance matrix
    dp = [[0] * (lp + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lp + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lp + 1):
            if a[i-1] == p[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    return dp[la][lp] / max(la, 1)


asr     = UrduASR()
df      = pd.read_csv(TSV_PATH, sep='\t')
samples = df.sample(20, random_state=42)

total_cer = 0.0
count     = 0

print("=" * 80)
print(f"{'ACTUAL':<32} {'PREDICTED':<32} {'CER':>6}")
print("=" * 80)

for _, row in samples.iterrows():
    clip_path = CLIPS_DIR + "\\" + row['path']
    try:
        predicted = asr.predict(clip_path)
        actual    = str(row['sentence'])
        c         = cer(actual, predicted)
        total_cer += c
        count     += 1
        print(f"{actual:<32} {predicted:<32} {c*100:>5.1f}%")
    except Exception as e:
        print(f"Error: {e}")

print("=" * 80)
avg_cer = (total_cer / count) * 100 if count > 0 else 0
avg_acc = 100 - avg_cer
print(f"Samples evaluated : {count}/20")
print(f"Average CER       : {avg_cer:.1f}%")
print(f"Character Accuracy: {avg_acc:.1f}%")
print("=" * 80)
print()
print("NOTE: Industry baseline for a well-trained from-scratch CTC model")
print("      on limited data is typically 40-60% CER.")
print("      Production models like Whisper achieve 10-20% CER.")
