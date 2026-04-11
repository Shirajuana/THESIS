"""
Download the Filipino Sign Language alphabet dataset from Kaggle.

Dataset: FSL-Dataset by japorton
Contains: 26 letters (A-Z) with 450 images per letter = 11,700 total images
"""

import kagglehub
from pathlib import Path
import shutil

def download_fsl_dataset():
    """
    Download the FSL alphabet dataset from Kaggle.

    Returns:
        Path: Path to the downloaded dataset
    """
    print("Downloading FSL alphabet dataset from Kaggle...")
    print("Note: You must have Kaggle API credentials configured.")
    print("See: https://github.com/Kaggle/kaggle-api#api-credentials\n")

    try:
        # Download latest version
        path = kagglehub.dataset_download("japorton/fsl-dataset")
        print(f"✓ Dataset downloaded successfully!")
        print(f"Path to dataset files: {path}")

        # Create a symlink or copy to a 'dataset' folder for easier access
        dataset_dir = Path("dataset")
        source_path = Path(path)

        if not dataset_dir.exists():
            print(f"\nCreating 'dataset' directory...")
            dataset_dir.mkdir(exist_ok=True)

            # Copy contents to dataset folder
            for item in source_path.iterdir():
                if item.is_dir():
                    shutil.copytree(item, dataset_dir / item.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dataset_dir / item.name)

            print(f"✓ Dataset copied to './dataset' for easier access")

        # Verify structure
        print("\nDataset structure:")
        if dataset_dir.exists():
            subdirs = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
            print(f"Found {len(subdirs)} classes: {subdirs[:5]}...{subdirs[-3:]}")

            # Count images in first class
            if subdirs:
                first_class = dataset_dir / subdirs[0]
                img_count = len(list(first_class.glob("*.jpg")) + list(first_class.glob("*.png")))
                print(f"Sample: Class '{subdirs[0]}' contains {img_count} images")

        return path

    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have Kaggle API credentials configured")
        print("2. Create ~/.kaggle/kaggle.json with your API token")
        print("3. Run: chmod 600 ~/.kaggle/kaggle.json")
        return None

if __name__ == "__main__":
    download_fsl_dataset()
