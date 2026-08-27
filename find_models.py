# find_models.py
import os
from pathlib import Path

# Search for model files
search_paths = [
    Path.cwd(),  # Current directory
    Path.cwd() / 'outputs_optimized',
    Path.cwd() / 'models',
    Path.cwd().parent / 'outputs_optimized',
    Path.cwd().parent / 'models',
]

print("Searching for model files...")
found_models = []

for search_path in search_paths:
    if search_path.exists():
        for pattern in ['*.json', '*.model']:
            for file_path in search_path.rglob(pattern):
                if 'regime' in str(file_path).lower() or 'model' in str(file_path).lower():
                    found_models.append(file_path)
                    print(f"Found: {file_path}")

if not found_models:
    print("\n❌ No model files found!")
    print("Make sure you have run the training script first:")
    print("python train_regime_models.py --data outputs_optimized/market_model_ready_optimized.csv")
else:
    print(f"\n✅ Found {len(found_models)} model files")