import os
import pathlib
from collections import Counter
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def count_people(dataset_path: pathlib.Path) -> int:
    """
    Counts the total number of people (subdirectories) in the dataset.

    Args:
        dataset_path (pathlib.Path): Path to the dataset root directory.

    Returns:
        int: The number of subdirectories representing people.
    """
    if not dataset_path.exists():
        return 0
    # Count only directories
    return sum(1 for item in dataset_path.iterdir() if item.is_dir())

def count_total_images(dataset_path: pathlib.Path) -> int:
    """
    Counts the total number of image files in the dataset.
    
    Args:
        dataset_path (pathlib.Path): Path to the dataset root directory.
        
    Returns:
        int: The total number of image files.
    """
    if not dataset_path.exists():
        return 0
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    count = 0
    
    # Walk through all directories and files
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if pathlib.Path(file).suffix.lower() in image_extensions:
                count += 1
    return count

def get_image_distribution(dataset_path: pathlib.Path) -> Dict[str, int]:
    """
    Calculates the number of images per person.

    Args:
        dataset_path (pathlib.Path): Path to the dataset root directory.

    Returns:
        Dict[str, int]: A dictionary mapping person names to their image count.
    """
    distribution = {}
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}

    if not dataset_path.exists():
        return distribution

    for person_dir in dataset_path.iterdir():
        if person_dir.is_dir():
            count = sum(1 for item in person_dir.iterdir() 
                       if item.is_file() and item.suffix.lower() in image_extensions)
            distribution[person_dir.name] = count
            
    return distribution

def count_single_image_people(image_distribution: Dict[str, int]) -> int:
    """
    Counts how many people have exactly one image.

    Args:
        image_distribution (Dict[str, int]): Dictionary of person names and image counts.

    Returns:
        int: Number of people with exactly one image.
    """
    return sum(1 for count in image_distribution.values() if count == 1)

def get_image_sizes(dataset_path: pathlib.Path) -> Tuple[Optional[Tuple[int, int]], str]:
    """
    Determines the most common image resolution in the dataset.

    Args:
        dataset_path (pathlib.Path): Path to the dataset root directory.

    Returns:
        Tuple[Optional[Tuple[int, int]], str]: A tuple containing the most common size (width, height)
                                               and a descriptive string (e.g., "Most Common").
    """
    sizes = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    
    # We'll sample images to avoid opening every single one if the dataset is huge,
    # but for accuracy on LFW size (~13k images), we can try to check all or a large sample.
    # Let's check all to be accurate as requested.
    
    if not dataset_path.exists():
        return None, "Dataset not found"

    for root, _, files in os.walk(dataset_path):
        for file in files:
            file_path = pathlib.Path(root) / file
            if file_path.suffix.lower() in image_extensions:
                try:
                    with Image.open(file_path) as img:
                        sizes.append(img.size)
                except Exception:
                    continue # Skip unreadable images

    if not sizes:
        return None, "No images found"

    size_counts = Counter(sizes)
    most_common_size, count = size_counts.most_common(1)[0]
    
    if len(size_counts) == 1:
        return most_common_size, "Uniform Size"
    else:
        return most_common_size, f"Most Common (found {len(size_counts)} different sizes)"

def get_image_formats(dataset_path: pathlib.Path) -> List[str]:
    """
    Identifies all image file formats present in the dataset.

    Args:
        dataset_path (pathlib.Path): Path to the dataset root directory.

    Returns:
        List[str]: A list of unique file extensions found (e.g., ['.jpg', '.png']).
    """
    formats = set()
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    
    if not dataset_path.exists():
        return []

    for root, _, files in os.walk(dataset_path):
        for file in files:
            suffix = pathlib.Path(file).suffix.lower()
            if suffix in image_extensions:
                formats.add(suffix)
    
    return sorted(list(formats))

def find_person_with_most_images(image_distribution: Dict[str, int]) -> Tuple[Optional[str], int]:
    """
    Finds the person with the most images.

    Args:
        image_distribution (Dict[str, int]): Dictionary of person names and image counts.

    Returns:
        Tuple[Optional[str], int]: The name of the person and the count of images.
    """
    if not image_distribution:
        return None, 0
    
    # Find key with max value
    max_person = max(image_distribution, key=image_distribution.get)
    return max_person, image_distribution[max_person]

def plot_histogram(image_distribution: Dict[str, int], output_path: str = 'image_distribution_histogram.png'):
    """
    Creates and saves a histogram of the number of images per person.

    Args:
        image_distribution (Dict[str, int]): Dictionary of person names and image counts.
        output_path (str): Path to save the histogram image.
    """
    counts = list(image_distribution.values())
    
    plt.figure(figsize=(10, 6))
    plt.hist(counts, bins=range(1, max(counts) + 2), edgecolor='black', log=True)
    plt.title('Distribution of Images per Person (Log Scale)')
    plt.xlabel('Number of Images')
    plt.ylabel('Number of People (Log Scale)')
    plt.grid(axis='y', alpha=0.75)
    
    try:
        plt.savefig(output_path)
        print(f"Histogram saved to {output_path}")
    except Exception as e:
        print(f"Error saving histogram: {e}")
    finally:
        plt.close()

def print_statistics_report(
    total_people: int,
    total_images: int,
    common_resolution: Tuple[int, int],
    res_info: str,
    single_image_count: int,
    top_person: str,
    top_count: int,
    formats: List[str]
):
    """
    Prints a formatted report of the dataset statistics.
    """
    print("\n" + "="*40)
    print("       LFW DATASET STATISTICS REPORT       ")
    print("="*40)
    print(f"1. Total People:            {total_people}")
    print(f"2. Total Images:            {total_images}")
    
    res_str = f"{common_resolution[0]}x{common_resolution[1]}" if common_resolution else "N/A"
    print(f"3. Most Common Resolution:  {res_str} ({res_info})")
    
    print(f"4. People with 1 Image:     {single_image_count}")
    print(f"5. Person with Most Images: {top_person} ({top_count} images)")
    
    formats_str = ", ".join(formats) if formats else "None"
    print(f"6. Image Formats Found:     {formats_str}")
    print("="*40 + "\n")

def main():
    """
    Main function to orchestrate the analysis.
    """
    # Define dataset path - assumes 'lfw2' is in the current working directory
    dataset_path = pathlib.Path('lfw2')
    
    print(f"Starting analysis of dataset at: {dataset_path.absolute()}")
    
    if not dataset_path.exists():
        print(f"Error: Dataset directory '{dataset_path}' not found.")
        return

    # Gather Statistics
    print("Counting people...")
    total_people = count_people(dataset_path)
    
    print("Counting total images...")
    total_images = count_total_images(dataset_path)
    
    print("Analyzing image distribution...")
    distribution = get_image_distribution(dataset_path)
    
    print("Analyzing single image counts...")
    single_image_count = count_single_image_people(distribution)
    
    print("Checking image resolutions...")
    common_resolution, res_info = get_image_sizes(dataset_path)
    
    print("Checking file formats...")
    formats = get_image_formats(dataset_path)
    
    print("Finding top person...")
    top_person, top_count = find_person_with_most_images(distribution)
    
    # Generate Report
    print_statistics_report(
        total_people,
        total_images,
        common_resolution,
        res_info,
        single_image_count,
        top_person,
        top_count,
        formats
    )
    
    # Plot Histogram
    print("Generating histogram...")
    plot_histogram(distribution)
    print("Analysis complete.")

if __name__ == "__main__":
    main()

