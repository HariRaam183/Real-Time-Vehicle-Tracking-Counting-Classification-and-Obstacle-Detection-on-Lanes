"""
Complete Pipeline: Train on Dataset, Test on Sample Images
Run this script to: (1) Train model (2) Test on sample images (3) Show results
"""

import os
import subprocess
import sys
from pathlib import Path


def check_dependencies():
    """Check and install dependencies"""
    print("\n" + "="*70)
    print("Checking Dependencies")
    print("="*70 + "\n")
    
    print("[*] Installing required packages...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"],
                   capture_output=True)
    print("[✓] Dependencies installed\n")


def check_data():
    """Check if dataset and sample images exist"""
    print("="*70)
    print("Checking Data")
    print("="*70 + "\n")
    
    # Check dataset
    train_data = Path("./Dataset/VOC2012_train_val")
    test_data = Path("./Dataset/VOC2012_test")
    sample_images = Path("./Sample test")
    
    if not train_data.exists():
        print("[!] Training dataset not found at: ./Dataset/VOC2012_train_val")
        return False
    print("[✓] Training dataset found")
    
    if not sample_images.exists():
        print("[!] Sample images not found at: ./Sample test")
        return False
    print("[✓] Sample images found")
    
    # Count files
    train_images = list(train_data.glob("**/JPEGImages/*.jpg"))
    sample_imgs = list(sample_images.glob("*.*"))
    
    print(f"  • Training images: {len(train_images)}")
    print(f"  • Sample test images: {len(sample_imgs)}\n")
    
    return True


def train_model():
    """Train the model"""
    print("="*70)
    print("Training Model on Pascal VOC 2012 Dataset")
    print("="*70 + "\n")
    
    cmd = [
        sys.executable, "train.py",
        "--voc-root", "./Dataset/VOC2012_train_val",
        "--num-epochs", "5",
        "--batch-size", "4",
        "--learning-rate", "1e-4",
        "--save-dir", "./models"
    ]
    
    result = subprocess.run(cmd)
    print()
    
    return result.returncode == 0


def test_model():
    """Test the model on sample images"""
    print("\n" + "="*70)
    print("Testing Model on Sample Images")
    print("="*70 + "\n")
    
    cmd = [
        sys.executable, "inference.py",
        "--model", "./models/best_model.pth",
        "--image-dir", "./Sample test",
        "--output-dir", "./results",
        "--conf-threshold", "0.35",
        "--min-objectness", "0.35",
        "--min-class-conf", "0.25"
    ]
    
    result = subprocess.run(cmd)
    print()
    
    return result.returncode == 0


def show_results():
    """Show summary of results"""
    print("="*70)
    print("Results Summary")
    print("="*70 + "\n")
    
    results_dir = Path("./results")
    if results_dir.exists():
        result_files = list(results_dir.glob("detected_*.jpg"))
        if result_files:
            print(f"[✓] Detection results saved to: ./results/\n")
            print("Generated result files:")
            for f in sorted(result_files):
                print(f"  • {f.name}")
            print()
    
    models_dir = Path("./models")
    if models_dir.exists():
        print("[✓] Trained models saved to: ./models/\n")
        model_files = list(models_dir.glob("*.pth"))
        if model_files:
            print("Model files:")
            for f in sorted(model_files):
                size_mb = f.stat().st_size / (1024*1024)
                print(f"  • {f.name} ({size_mb:.1f} MB)")
            print()
    
    print("="*70)
    print("Pipeline Complete!")
    print("="*70 + "\n")
    
    print("Next steps:")
    print("  1. Check detection results in: ./results/")
    print("  2. View images to verify object detection")
    print("  3. Adjust confidence threshold if needed")
    print("  4. Retrain with more epochs for better accuracy\n")


def main():
    print("\n" + "="*70)
    print("Complete Pipeline: Train and Test Object Detection Model")
    print("="*70)
    
    # Check dependencies
    check_dependencies()
    
    # Check data
    if not check_data():
        print("[!] Required data not found. Please ensure:")
        print("    - Dataset folder exists: ./Dataset/VOC2012_train_val")
        print("    - Sample test folder exists: ./Sample test")
        return
    
    # Create necessary directories
    os.makedirs("./models", exist_ok=True)
    os.makedirs("./results", exist_ok=True)
    
    # Ask user
    print("Ready to start training and testing.\n")
    response = input("Proceed with training? (y/n): ").strip().lower()
    
    if response != 'y':
        print("[*] Pipeline cancelled")
        return
    
    # Train
    print()
    if not train_model():
        print("[!] Training failed")
        return
    
    # Test
    if not test_model():
        print("[!] Testing failed")
        return
    
    # Show results
    show_results()


if __name__ == '__main__':
    main()
