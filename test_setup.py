"""
Quick Test Script

This script helps you verify:
1. Installation is correct
2. Dataset is properly formatted
3. Model can run inference
4. Everything is working before starting training
"""

import torch
import sys
from pathlib import Path
import cv2
import numpy as np
from transformers import SamProcessor

def check_installation():
    """Check if all required packages are installed"""
    print("="*80)
    print("CHECKING INSTALLATION")
    print("="*80)
    
    packages = {
        'torch': torch,
        'cv2': cv2,
        'numpy': np,
    }
    
    print("\n✓ Basic packages installed")
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠ CUDA not available - will use CPU (very slow!)")
    
    # Check transformers
    try:
        from transformers import SamModel
        print("✓ Transformers library installed")
    except ImportError:
        print("✗ Transformers not installed!")
        print("  Run: pip install transformers")
        return False
    
    # Check PEFT
    try:
        from peft import LoraConfig
        print("✓ PEFT (LoRA) library installed")
    except ImportError:
        print("✗ PEFT not installed!")
        print("  Run: pip install peft")
        return False
    
    print("\n" + "="*80)
    print("✓ ALL CHECKS PASSED")
    print("="*80)
    return True


def check_dataset():
    """Check if dataset is properly formatted"""
    print("\n" + "="*80)
    print("CHECKING DATASET")
    print("="*80)
    
    data_dir = Path('./data')
    
    if not data_dir.exists():
        print("✗ Dataset directory not found: ./data")
        print("  Run: python prepare_dataset.py")
        return False
    
    issues = []
    
    for split in ['train', 'val', 'test']:
        img_dir = data_dir / 'images' / split
        mask_dir = data_dir / 'masks' / split
        
        if not img_dir.exists():
            issues.append(f"Missing: {img_dir}")
            continue
        
        if not mask_dir.exists():
            issues.append(f"Missing: {mask_dir}")
            continue
        
        img_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
        mask_files = list(mask_dir.glob('*.png'))
        
        print(f"\n{split.upper()} set:")
        print(f"  Images: {len(img_files)}")
        print(f"  Masks:  {len(mask_files)}")
        
        if len(img_files) == 0:
            issues.append(f"No images in {split} set")
        
        if len(mask_files) == 0:
            issues.append(f"No masks in {split} set")
        
        # Check a random mask
        if len(mask_files) > 0:
            sample_mask = cv2.imread(str(mask_files[0]), cv2.IMREAD_GRAYSCALE)
            
            if sample_mask is None:
                issues.append(f"Corrupted mask: {mask_files[0]}")
            else:
                unique_vals = np.unique(sample_mask)
                if not all(v in [0, 255] for v in unique_vals):
                    issues.append(f"Mask not binary in {split}: {unique_vals}")
                else:
                    print(f"  ✓ Masks are binary (0, 255)")
    
    if issues:
        print("\n⚠ ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    print("\n" + "="*80)
    print("✓ DATASET CHECK PASSED")
    print("="*80)
    return True


def test_model_inference():
    """Test if model can run inference"""
    print("\n" + "="*80)
    print("TESTING MODEL INFERENCE")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    try:
        from transformers import SamModel, SamProcessor
        
        print("\nLoading SAM model (this may take a minute)...")
        model_name = 'facebook/sam-vit-base'
        
        processor = SamProcessor.from_pretrained(model_name)
        model = SamModel.from_pretrained(model_name)
        model.to(device)
        model.eval()
        
        print("✓ Model loaded successfully")
        
        # Create dummy input
        print("\nTesting inference...")
        dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        dummy_box = [[100, 100, 300, 300]]
        
        inputs = processor(
            images=dummy_image,
            input_boxes=[[dummy_box]],
            return_tensors="pt"
        )
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        import time
        start = time.time()
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        inference_time = time.time() - start
        
        print(f"✓ Inference successful!")
        print(f"  Inference time: {inference_time:.3f}s")
        print(f"  Output shape: {outputs.pred_masks.shape}")
        
        # Check if LoRA can be applied
        from peft import LoraConfig, get_peft_model
        
        print("\nTesting LoRA application...")
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["qkv", "proj"],
            lora_dropout=0.05,
        )
        
        model.vision_encoder = get_peft_model(model.vision_encoder, lora_config)
        
        # Count parameters
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        
        print(f"✓ LoRA applied successfully")
        print(f"  Trainable parameters: {trainable:,} ({trainable/total*100:.2f}%)")
        print(f"  Total parameters: {total:,}")
        
    except Exception as e:
        print(f"\n✗ Error during inference test:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*80)
    print("✓ INFERENCE TEST PASSED")
    print("="*80)
    return True


def test_dataset_loading():
    """Test if dataset can be loaded"""
    print("\n" + "="*80)
    print("TESTING DATASET LOADING")
    print("="*80)
    
    try:
        from sam_finetuning_pomegranate import PomegranateDataset
        from transformers import SamProcessor
        
        print("\nLoading processor...")
        processor = SamProcessor.from_pretrained('facebook/sam-vit-base')
        
        print("Creating dataset...")
        dataset = PomegranateDataset(
            image_dir='./data/images',
            mask_dir='./data/masks',
            processor=processor,
            split='train',
            augment=False
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Try loading one sample
        print("\nLoading sample...")
        sample = dataset[0]
        
        print(f"✓ Sample loaded successfully")
        print(f"  Keys: {list(sample.keys())}")
        print(f"  Image shape: {sample['pixel_values'].shape}")
        print(f"  GT mask shape: {sample['ground_truth_mask'].shape}")
        
    except Exception as e:
        print(f"\n✗ Error loading dataset:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*80)
    print("✓ DATASET LOADING TEST PASSED")
    print("="*80)
    return True


def main():
    """Run all tests"""
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*20 + "QUICK TEST SCRIPT" + " "*42 + "║")
    print("╚" + "="*78 + "╝")
    
    all_passed = True
    
    # Test 1: Installation
    if not check_installation():
        all_passed = False
        print("\n⚠ Please fix installation issues before continuing")
        return
    
    # Test 2: Dataset
    if not check_dataset():
        all_passed = False
        print("\n⚠ Please prepare dataset before continuing")
        print("  Run: python prepare_dataset.py")
    else:
        # Test 3: Dataset loading (only if dataset exists)
        if not test_dataset_loading():
            all_passed = False
    
    # Test 4: Model inference
    if not test_model_inference():
        all_passed = False
    
    # Final summary
    print("\n")
    print("╔" + "="*78 + "╗")
    
    if all_passed:
        print("║" + " "*25 + "✓ ALL TESTS PASSED" + " "*35 + "║")
        print("╚" + "="*78 + "╝")
        print("\n🎉 Everything is ready! You can now run:")
        print("   python sam_finetuning_pomegranate.py")
    else:
        print("║" + " "*23 + "⚠ SOME TESTS FAILED" + " "*35 + "║")
        print("╚" + "="*78 + "╝")
        print("\n❌ Please fix the issues above before training")
    
    print()


if __name__ == "__main__":
    main()
