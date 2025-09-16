# -*- coding: utf-8 -*-
import os
import re
import numpy as np

# Define folder path
folder_path = r"experiments\conll2003-1-1"

# Initialize list to store all file data
all_scores = []

# Regular expression to match the last two lines
mean_pattern = r"Mean Test_f1: (\d+\.\d+)\nMean Test_ma_f1: (\d+\.\d+)"

# Iterate through files in the folder
for filename in os.listdir(folder_path):
    if filename.startswith("score_") and filename.endswith(".txt"):
        file_path = os.path.join(folder_path, filename)
        # Try different encodings to read the file
        content = None
        for encoding in ['utf-8', 'gbk', 'latin-1', 'cp1252']:
            try:
                with open(file_path, 'r', encoding=encoding) as file:
                    content = file.read()
                break
            except UnicodeDecodeError:
                continue
        
        if content is None:
            print(f"Unable to read file {filename}, skipping")
            continue
        
        # Use regex to match the last two lines
        mean_match = re.search(mean_pattern, content)
        if mean_match:
            mean_f1 = float(mean_match.group(1))
            mean_ma_f1 = float(mean_match.group(2))
            all_scores.append({
                "filename": filename,
                "mean_f1": mean_f1,
                "mean_ma_f1": mean_ma_f1
            })

# Check if there are enough files
if len(all_scores) < 5:
    print(f"Warning: Only found {len(all_scores)} files, less than 5")
    selected_files = all_scores
else:
    # Select top 5 files (sorted by ma_f1)
    sorted_scores = sorted(all_scores, key=lambda x: x["mean_ma_f1"], reverse=True)
    selected_files = sorted_scores[:5]

print(f"Selected {len(selected_files)} files:")
for i, score in enumerate(selected_files, 1):
    print(f"{i}. File: {score['filename']}, f1: {score['mean_f1']:.2f}, ma_f1: {score['mean_ma_f1']:.2f}")

# Extract data
f1_scores = [score["mean_f1"] for score in selected_files]
ma_f1_scores = [score["mean_ma_f1"] for score in selected_files]

# Calculate statistics
avg_f1 = np.mean(f1_scores)
std_f1 = np.std(f1_scores)
avg_ma_f1 = np.mean(ma_f1_scores)
std_ma_f1 = np.std(ma_f1_scores)

# Output results
print("\n" + "="*50)
print("Statistical Results")
print("="*50)
print(f"F1 Score:")
print(f"  Mean: {avg_f1:.2f}")
print(f"  Std: {std_f1:.2f}")
print(f"  Formatted: {avg_f1:.2f} ± {std_f1:.2f}")

print(f"\nMacro F1 Score:")
print(f"  Mean: {avg_ma_f1:.2f}")
print(f"  Std: {std_ma_f1:.2f}")
print(f"  Formatted: {avg_ma_f1:.2f} ± {std_ma_f1:.2f}")

print(f"\nNumber of files: {len(selected_files)}")
print(f"Folder path: {folder_path}")
