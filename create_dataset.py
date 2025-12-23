from data_utils.data_preparation import DataPreparation
from data_utils.compute_normalization import NormalizationComputer
from data_utils.generate_pairs import PairGenerator

def main():
    print("="*40)
    print("PHASE A: DATASET CREATION")
    print("="*40)

    # Step 1: Split Dataset
    print("\n[Step 1/3] Splitting dataset into Train/Val/Test...")
    prep = DataPreparation()
    prep.split_dataset()
    
    # Step 2: Compute Normalization Stats
    print("\n[Step 2/3] Computing normalization statistics (Mean/Std)...")
    norm_comp = NormalizationComputer()
    norm_comp.compute_stats()
    
    # Step 3: Generate Training Pairs
    print("\n[Step 3/3] Generating training pairs...")
    pair_gen = PairGenerator()
    pair_gen.generate_pairs()
    
    print("\n" + "="*40)
    print("DATASET CREATION COMPLETE")
    print("="*40)

if __name__ == "__main__":
    main()



