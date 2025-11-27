import pandas as pd
import numpy as np
from datasets import Dataset, concatenate_datasets
import os
from glob import glob

class SemRelDataLoader:
    """
    Handles loading and preprocessing of SemRel dataset for African languages.
    """
    
    def __init__(self, data_dir="SemRel2024", languages=["hau", "kin"]):
        """
        Initialize the data loader.
        """
        self.data_dir = data_dir
        self.languages = languages
        self.datasets = {}
        
    def load_semrel_data(self):

        print("Loading SemRel datasets from SemRel2024 structure...")
        
        for lang in self.languages:
            lang_dir = os.path.join(self.data_dir, lang)
            
            if not os.path.exists(lang_dir):
                print(f"Language directory not found: {lang_dir}")
                print("Creating dummy data for demonstration...")
                self._create_realistic_dummy_data(lang)
                continue
            
            try:
                # Load all splits for this language
                splits = {}
                
                for split in ['train', 'dev', 'test']:
                    # Find parquet files for this split
                    pattern = os.path.join(lang_dir, f"{split}-*.parquet")
                    parquet_files = glob(pattern)
                    
                    if not parquet_files:
                        print(f"✗ No {split} files found for {lang} with pattern: {pattern}")
                        continue
                    
                    # Load all parquet files for this split and concatenate
                    split_dfs = []
                    for file_path in parquet_files:
                        df = pd.read_parquet(file_path)
                        split_dfs.append(df)
                    
                    if split_dfs:
                        # Concatenate all files for this split
                        combined_df = pd.concat(split_dfs, ignore_index=True)
                        
                        # Standardize column names and handle scores
                        combined_df = self._standardize_columns_and_scores(combined_df)
                        
                        # Validate and clean data
                        required_cols = ['sentence1', 'sentence2', 'score']
                        if all(col in combined_df.columns for col in required_cols):
                            combined_df = combined_df.dropna(subset=required_cols)
                            
                            # Convert scores to proper range (0-1 to 1-5)
                            combined_df = self._normalize_scores(combined_df)
                            
                            splits[split] = Dataset.from_pandas(combined_df.reset_index(drop=True))
                            print(f"✓ Loaded {split} split for {lang}: {len(combined_df)} samples")
                            print(f"  Score range: {combined_df['score'].min():.2f} - {combined_df['score'].max():.2f}")
                            print(f"  Mean score: {combined_df['score'].mean():.2f}")
                        else:
                            missing = set(required_cols) - set(combined_df.columns)
                            print(f"✗ Missing columns in {split} for {lang}: {missing}")
                
                if splits:
                    self.datasets[lang] = splits
                    print(f"Successfully loaded {lang} with splits: {list(splits.keys())}")
                else:
                    raise ValueError(f"No valid splits found for {lang}")
                    
            except Exception as e:
                print(f"Error loading {lang}: {e}")
                print("Creating realistic dummy data for demonstration...")
                self._create_realistic_dummy_data(lang)
    
    def _standardize_columns_and_scores(self, df):
        """
        Standardize column names and handle different score formats.
        
        Args:
            df (pd.DataFrame): Raw dataframe
            
        Returns:
            pd.DataFrame: Dataframe with standardized column names and scores
        """
        column_mapping = {
            # Possible source columns -> standardized columns
            'sent1': 'sentence1',
            'sent2': 'sentence2', 
            'text1': 'sentence1',
            'text2': 'sentence2',
            'sentence_a': 'sentence1',
            'sentence_b': 'sentence2',
            'relatedness_score': 'score',
            'label': 'score',  # FIXED: Map 'label' to 'score'
            'similarity_score': 'score',
            'labels': 'score',
            'relatedness': 'score'
        }
        
        # Rename columns if they exist in the mapping
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
        
        return df
    
    def _normalize_scores(self, df):
        """
        Normalize scores to the 1-5 range.
        The SemRel2024 dataset has scores in 0-1 range, so we convert to 1-5.
        """
        if 'score' not in df.columns:
            return df
        
        # Check the current score range and type
        original_scores = df['score'].copy()
        print(f"  Original score info:")
        print(f"    Type: {df['score'].dtype}")
        print(f"    Range: {df['score'].min():.2f} - {df['score'].max():.2f}")
        print(f"    Mean: {df['score'].mean():.2f}")
        
        # Convert to float if needed
        df['score'] = pd.to_numeric(df['score'], errors='coerce')
        
        # Handle different score ranges
        current_min = df['score'].min()
        current_max = df['score'].max()
        
        if current_min >= 0.0 and current_max <= 1.0:
            # Convert from 0-1 to 1-5 (this is the SemRel2024 format)
            df['score'] = df['score'] * 4 + 1
            print("  ✓ Converted scores from 0-1 to 1-5 range")
        elif current_min == 0 and current_max == 4:
            # Convert from 0-4 to 1-5
            df['score'] = df['score'] + 1
            print("  ✓ Converted scores from 0-4 to 1-5 range")
        elif current_min >= 1 and current_max <= 5:
            # Already in 1-5 range, just ensure float
            df['score'] = df['score'].astype(float)
            print("  ✓ Scores already in 1-5 range")
        else:
            # Unknown range, try to normalize
            print(f"  ⚠️ Unknown score range {current_min}-{current_max}, attempting normalization")
            if current_max > current_min:  # Avoid division by zero
                df['score'] = ((df['score'] - current_min) / (current_max - current_min)) * 4 + 1
            else:
                df['score'] = 3.0  # Default to middle value if all scores are same
        
        # Clip to ensure valid range
        df['score'] = df['score'].clip(1.0, 5.0)
        
        print(f"  Normalized score range: {df['score'].min():.2f} - {df['score'].max():.2f}")
        print(f"  Normalized mean score: {df['score'].mean():.2f}")
        
        return df
    
    def _create_realistic_dummy_data(self, lang, n_samples=200):
        """
        Create realistic dummy data with proper score distribution.
        """
        base_sentences = {
            'hau': [
                "Yana da kyau a gida", "Sun tafi kasuwa", "Kuna son abinci?",
                "Ina jin dadi", "Yana aiki a ofis", "Za su zo gobe",
                "Mun gama aikin", "Yana koyon Turanci", "Me kuke tunani?",
                "Gida yana da kyau"
            ],
            'kin': [
                "Urabire neza", "Bagenda isoko", "Mwakunda ibiryo?",
                "Ndumva neza", "Akora muri bureau", "Bazaza ejo",
                "Twarangije akazi", "Yiga Icyongereza", "Mutegeko?",
                "Inzu ni nziza"
            ]
        }
        
        sentences = base_sentences.get(lang, ["Sentence A", "Sentence B", "Example text"])
        
        # Create splits with different sizes
        split_sizes = {
            'train': int(n_samples * 0.7),
            'dev': int(n_samples * 0.15), 
            'test': int(n_samples * 0.15)
        }
        
        splits = {}
        
        for split, size in split_sizes.items():
            sentence1 = []
            sentence2 = []
            scores = []
            
            for i in range(size):
                # Create realistic score distribution (not all 1.0)
                score_type = i % 10
                if score_type == 0:    # Highly related: 4.0-5.0
                    score = np.random.uniform(4.0, 5.0)
                elif score_type in [1, 2, 3]:  # Related: 3.0-4.0
                    score = np.random.uniform(3.0, 4.0)
                elif score_type in [4, 5, 6]:  # Somewhat related: 2.0-3.0
                    score = np.random.uniform(2.0, 3.0)
                else:  # Unrelated: 1.0-2.0
                    score = np.random.uniform(1.0, 2.0)
                
                # Create sentence pairs
                s1 = np.random.choice(sentences) + f" {i}"
                s2 = np.random.choice(sentences) + f" {i}"
                
                sentence1.append(s1)
                sentence2.append(s2)
                scores.append(round(score, 2))
            
            splits[split] = Dataset.from_pandas(pd.DataFrame({
                'sentence1': sentence1,
                'sentence2': sentence2,
                'score': scores
            }))
        
        self.datasets[lang] = splits
        print(f"Created realistic dummy data for {lang}")
    
    def explore_dataset(self, lang):
        """
        Explore and display statistics for a specific language dataset.
        """
        if lang not in self.datasets:
            print(f"No data loaded for {lang}")
            return
        
        data = self.datasets[lang]
        
        print(f"Dataset Exploration for {lang}:")
        print("=" * 50)
        
        if isinstance(data, dict):
            for split_name, split_data in data.items():
                print(f"\n{split_name.upper()} Split:")
                df = split_data.to_pandas() if hasattr(split_data, 'to_pandas') else split_data
                self._print_dataset_stats(df)
    
    def _print_dataset_stats(self, df):
        """Print statistics for a dataframe."""
        print(f"  Samples: {len(df)}")
        print(f"  Score range: {df['score'].min():.2f} - {df['score'].max():.2f}")
        print(f"  Mean score: {df['score'].mean():.2f} ± {df['score'].std():.2f}")
        
        # More detailed score distribution
        print(f"  Score distribution:")
        bins = [1.0, 2.0, 3.0, 4.0, 5.0]
        labels = ['Unrelated (1-2)', 'Weakly Related (2-3)', 'Moderately Related (3-4)', 'Highly Related (4-5)']
        for i in range(len(bins)-1):
            count = len(df[(df['score'] >= bins[i]) & (df['score'] < bins[i+1])])
            percentage = count/len(df)*100 if len(df) > 0 else 0
            print(f"    {labels[i]}: {count} samples ({percentage:.1f}%)")
        
        # Example sentences with actual scores
        print(f"  Example sentence pairs:")
        for i in range(min(3, len(df))):
            print(f"    Sentence 1: '{df.iloc[i]['sentence1'][:80]}...'")
            print(f"    Sentence 2: '{df.iloc[i]['sentence2'][:80]}...'")
            print(f"    Score: {df.iloc[i]['score']:.2f}")
            print()

    def get_splits(self, use_dev_as_val=True):
        """Get the dataset splits."""
        splits = {}
        
        for lang, data in self.datasets.items():
            if isinstance(data, dict):
                if use_dev_as_val and 'dev' in data:
                    splits[lang] = {
                        'train': data['train'],
                        'val': data['dev'],
                        'test': data['test']
                    }
                else:
                    splits[lang] = {
                        'train': data['train'],
                        'val': data['test'],
                        'test': data['test']
                    }
                
                train_size = len(splits[lang]['train'])
                val_size = len(splits[lang]['val'])
                test_size = len(splits[lang]['test'])
                print(f"✓ {lang}: {train_size} train, {val_size} val, {test_size} test samples")
        
        return splits

if __name__ == "__main__":
    loader = SemRelDataLoader()
    loader.load_semrel_data()
    for lang in loader.languages:
        loader.explore_dataset(lang)