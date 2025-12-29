"""
Script to split pairsDevTrain.txt into train and validation sets.
Requirements:
1. At least 25% of test set size in validation
2. No overlap of people between train/val and test set
3. Balanced ratio of same/different pairs in validation
"""

import pathlib
from typing import Set, List, Tuple
from collections import defaultdict

def extract_people_from_pairs_file(pairs_file_path: str) -> Set[str]:
    """Extract all unique people from a pairs file."""
    pairs_path = pathlib.Path(pairs_file_path)
    lines = [ln.strip() for ln in pairs_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    
    if not lines:
        return set()
    
    n = int(lines[0])
    people = set()
    
    # Same-person pairs (3 columns: person idx1 idx2)
    for i in range(1, 1 + n):
        parts = lines[i].split()
        if len(parts) == 3:
            person = parts[0]
            people.add(person)
    
    # Different-person pairs (4 columns: person1 idx1 person2 idx2)
    for i in range(1 + n, 1 + 2 * n):
        parts = lines[i].split()
        if len(parts) == 4:
            person1, person2 = parts[0], parts[2]
            people.add(person1)
            people.add(person2)
    
    return people

def parse_pairs_file(pairs_file_path: str) -> Tuple[int, List[Tuple[str, int]], List[Tuple[str, str, int]]]:
    """
    Parse pairs file and return:
    - n: number of pairs per type
    - same_pairs: list of (person, idx1, idx2) tuples
    - diff_pairs: list of (person1, idx1, person2, idx2) tuples
    """
    pairs_path = pathlib.Path(pairs_file_path)
    lines = [ln.strip() for ln in pairs_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    
    if not lines:
        raise ValueError(f"Pairs file is empty: {pairs_path}")
    
    n = int(lines[0])
    same_pairs = []
    diff_pairs = []
    
    # Same-person pairs (3 columns: person idx1 idx2)
    for i in range(1, 1 + n):
        parts = lines[i].split()
        if len(parts) == 3:
            person, idx1, idx2 = parts[0], int(parts[1]), int(parts[2])
            same_pairs.append((person, idx1, idx2))
    
    # Different-person pairs (4 columns: person1 idx1 person2 idx2)
    for i in range(1 + n, 1 + 2 * n):
        parts = lines[i].split()
        if len(parts) == 4:
            person1, idx1, person2, idx2 = parts[0], int(parts[1]), parts[2], int(parts[3])
            diff_pairs.append((person1, idx1, person2, idx2))
    
    return n, same_pairs, diff_pairs

def filter_pairs_by_people(same_pairs: List[Tuple[str, int, int]], 
                           diff_pairs: List[Tuple[str, int, str, int]], 
                           excluded_people: Set[str]) -> Tuple[List[Tuple[str, int, int]], List[Tuple[str, int, str, int]]]:
    """Filter out pairs that contain any excluded people."""
    filtered_same = []
    filtered_diff = []
    
    for person, idx1, idx2 in same_pairs:
        if person not in excluded_people:
            filtered_same.append((person, idx1, idx2))
    
    for person1, idx1, person2, idx2 in diff_pairs:
        if person1 not in excluded_people and person2 not in excluded_people:
            filtered_diff.append((person1, idx1, person2, idx2))
    
    return filtered_same, filtered_diff

def write_pairs_file(output_path: str, same_pairs: List[Tuple[str, int, int]], diff_pairs: List[Tuple[str, int, str, int]]):
    """Write pairs to file in LFW format."""
    n = len(same_pairs)
    if len(diff_pairs) != n:
        raise ValueError(f"Mismatch: {n} same pairs but {len(diff_pairs)} different pairs")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"{n}\n")
        
        # Write same-person pairs
        for person, idx1, idx2 in same_pairs:
            f.write(f"{person}\t{idx1}\t{idx2}\n")
        
        # Write different-person pairs
        for person1, idx1, person2, idx2 in diff_pairs:
            f.write(f"{person1}\t{idx1}\t{person2}\t{idx2}\n")

def main():
    # Paths
    test_pairs_path = "Test_train_split/pairsDevTest.txt"
    train_pairs_path = "Test_train_split/pairsDevTrain.txt"
    output_train_path = "Test_train_split/validation_train_base.txt"
    output_val_path = "Test_train_split/validation_train_val.txt"
    
    print("Step 1: Extracting people from test set...")
    test_people = extract_people_from_pairs_file(test_pairs_path)
    print(f"Found {len(test_people)} unique people in test set")
    
    # Get test set size
    test_n, _, _ = parse_pairs_file(test_pairs_path)
    min_val_pairs = int(test_n * 0.25)  # At least 25% of test set
    print(f"Test set has {test_n} pairs per type ({2*test_n} total)")
    print(f"Validation set needs at least {min_val_pairs} pairs per type ({2*min_val_pairs} total)")
    
    print("\nStep 2: Parsing train pairs...")
    train_n, train_same, train_diff = parse_pairs_file(train_pairs_path)
    print(f"Train set has {train_n} same pairs and {train_n} different pairs")
    
    print("\nStep 3: Filtering out people that appear in test set...")
    filtered_same, filtered_diff = filter_pairs_by_people(train_same, train_diff, test_people)
    print(f"After filtering: {len(filtered_same)} same pairs, {len(filtered_diff)} different pairs")
    
    if len(filtered_same) < min_val_pairs or len(filtered_diff) < min_val_pairs:
        raise ValueError(
            f"Not enough pairs after filtering! Need {min_val_pairs} of each type, "
            f"but have {len(filtered_same)} same and {len(filtered_diff)} different"
        )
    
    print("\nStep 4: Splitting into train and validation (person-disjoint)...")
    # We need person-disjoint split: people in val should not appear in train
    # Strategy: collect pairs for validation first, ensuring no person overlap
    
    val_same = []
    val_diff = []
    val_people = set()
    
    # Collect same-person pairs for validation
    for person, idx1, idx2 in filtered_same:
        if len(val_same) >= min_val_pairs:
            break
        if person not in val_people:
            val_same.append((person, idx1, idx2))
            val_people.add(person)
    
    # Collect different-person pairs for validation
    for person1, idx1, person2, idx2 in filtered_diff:
        if len(val_diff) >= min_val_pairs:
            break
        if person1 not in val_people and person2 not in val_people:
            val_diff.append((person1, idx1, person2, idx2))
            val_people.add(person1)
            val_people.add(person2)
    
    # If we don't have enough, try to fill with pairs that have at least one new person
    if len(val_same) < min_val_pairs or len(val_diff) < min_val_pairs:
        print(f"  Warning: Only found {len(val_same)} same and {len(val_diff)} different pairs with no overlap")
        print(f"  Trying to fill remaining pairs...")
        
        # Fill remaining same pairs
        for person, idx1, idx2 in filtered_same:
            if len(val_same) >= min_val_pairs:
                break
            if (person, idx1, idx2) not in val_same:
                val_same.append((person, idx1, idx2))
                val_people.add(person)
        
        # Fill remaining different pairs
        for person1, idx1, person2, idx2 in filtered_diff:
            if len(val_diff) >= min_val_pairs:
                break
            if (person1, idx1, person2, idx2) not in val_diff:
                val_diff.append((person1, idx1, person2, idx2))
                val_people.add(person1)
                val_people.add(person2)
    
    print(f"  Validation: {len(val_same)} same pairs, {len(val_diff)} different pairs")
    print(f"  Validation people: {len(val_people)} unique people")
    
    # Now filter train pairs to exclude validation people
    train_same_new = []
    train_diff_new = []
    
    for person, idx1, idx2 in filtered_same:
        if person not in val_people:
            train_same_new.append((person, idx1, idx2))
    
    for person1, idx1, person2, idx2 in filtered_diff:
        if person1 not in val_people and person2 not in val_people:
            train_diff_new.append((person1, idx1, person2, idx2))
    
    print(f"  Train: {len(train_same_new)} same pairs, {len(train_diff_new)} different pairs")
    
    # Ensure train has balanced pairs (take minimum)
    min_train_pairs = min(len(train_same_new), len(train_diff_new))
    train_same_final = train_same_new[:min_train_pairs]
    train_diff_final = train_diff_new[:min_train_pairs]
    
    print(f"\nFinal balanced split:")
    print(f"Validation: {len(val_same)} same, {len(val_diff)} different (total: {len(val_same) + len(val_diff)})")
    print(f"Train: {len(train_same_final)} same, {len(train_diff_final)} different (total: {len(train_same_final) + len(train_diff_final)})")
    
    print("\nStep 5: Writing output files...")
    write_pairs_file(output_train_path, train_same_final, train_diff_final)
    write_pairs_file(output_val_path, val_same, val_diff)
    
    print(f"\n✓ Created {output_train_path}")
    print(f"✓ Created {output_val_path}")
    
    # Verify no overlap
    train_people = extract_people_from_pairs_file(output_train_path)
    val_people = extract_people_from_pairs_file(output_val_path)
    overlap = train_people & val_people
    test_overlap_train = test_people & train_people
    test_overlap_val = test_people & val_people
    
    print(f"\nVerification:")
    print(f"  Train-Val overlap: {len(overlap)} people (should be 0)")
    print(f"  Test-Train overlap: {len(test_overlap_train)} people (should be 0)")
    print(f"  Test-Val overlap: {len(test_overlap_val)} people (should be 0)")
    
    if overlap or test_overlap_train or test_overlap_val:
        print("\n⚠ WARNING: Found overlaps!")
        if overlap:
            print(f"  Train-Val overlap: {overlap}")
        if test_overlap_train:
            print(f"  Test-Train overlap: {test_overlap_train}")
        if test_overlap_val:
            print(f"  Test-Val overlap: {test_overlap_val}")
    else:
        print("\n✓ All checks passed!")

if __name__ == "__main__":
    main()

