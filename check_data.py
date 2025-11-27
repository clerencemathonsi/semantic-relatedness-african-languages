"""
Diagnostic script to check the SemRel2024 data structure.
"""

import pandas as pd
import os
import numpy as np

def check_data_structure():
    print("🔍 Checking SemRel2024 data structure...")
    
    languages = ['hau', 'kin']
    
    for lang in languages:
        print(f"\n{'='*50}")
        print(f"Checking {lang} data...")
        print(f"{'='*50}")
        
        lang_dir = f"SemRel2024/{lang}"
        
        for split in ['train', 'dev', 'test']:
            pattern = f"{lang_dir}/{split}-*.parquet"
            import glob
            files = glob.glob(pattern)
            
            if files:
                file_path = files[0]
                print(f"\n📁 {split} file: {file_path}")
                
                # Load the parquet file
                df = pd.read_parquet(file_path)
                
                print(f"  Columns: {list(df.columns)}")
                print(f"  Shape: {df.shape}")
                
                # Check for score-related columns
                score_columns = [col for col in df.columns if 'score' in col.lower() or 'label' in col.lower()]
                print(f"  Score-related columns: {score_columns}")
                
                if score_columns:
                    for col in score_columns:
                        unique_vals = df[col].unique()
                        print(f"  Unique values in '{col}': {unique_vals[:10]}")  # Show first 10 unique values
                        print(f"  Value counts in '{col}':")
                        print(df[col].value_counts().head())
                
                # Show first few rows
                print(f"  First 3 rows:")
                for i in range(min(3, len(df))):
                    row = df.iloc[i]
                    print(f"    Row {i}:")
                    for col in df.columns:
                        if 'sentence' in col:
                            print(f"      {col}: {str(row[col])[:80]}...")
                        elif 'score' in col.lower() or 'label' in col.lower():
                            print(f"      {col}: {row[col]} (type: {type(row[col])})")

if __name__ == "__main__":
    check_data_structure()