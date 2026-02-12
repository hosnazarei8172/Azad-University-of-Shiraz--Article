"""
Dataset Preparation Script

This script prepares the pomegranate dataset from the original paper
for fine-tuning SAM.

Original paper dataset:
- Giménez-Gallego et al., 2024
- DOI: 10.5281/ZENODO.10715491
- 400 images with instance segmentation masks

This script:
1. Downloads the dataset (if needed)
2. Converts COCO format annotations to binary masks
3. Splits into train/val/test (70/15/15 as per paper)
4. Organizes in the required directory structure
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask
import shutil
from tqdm import tqdm
import requests
import zipfile


class DatasetPreparator:
    """
    Prepare pomegranate dataset for SAM fine-tuning
    """
    
    def __init__(self, 
                 raw_data_dir: str = './raw_data',
                 output_dir: str = './data'):
        """
        Args:
            raw_data_dir: Directory containing raw dataset
            output_dir: Output directory for processed data
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)
        
        # Create directories
        for split in ['train', 'val', 'test']:
            (self.output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'masks' / split).mkdir(parents=True, exist_ok=True)
    
    def download_dataset(self, zenodo_url: str = None):
        """
        Download dataset from Zenodo
        
        Args:
            zenodo_url: URL to Zenodo dataset
        """
        print("="*80)
        print("DOWNLOADING DATASET FROM ZENODO")
        print("="*80)
        
        if zenodo_url is None:
            print("\nDataset URL:")
            print("https://zenodo.org/records/10715491")
            print("\nPlease download manually and place in:", self.raw_data_dir)
            print("\nExpected structure:")
            print("raw_data/")
            print("  ├── images/")
            print("  └── annotations.json")
            return
        
        # Download logic here (if automated download is needed)
        print("Downloading dataset...")
        # Implementation depends on Zenodo API access
        pass
    
    def load_coco_annotations(self, annotation_file: str) -> COCO:
        """
        Load COCO format annotations
        
        Args:
            annotation_file: Path to annotations.json
        """
        print(f"\nLoading annotations from: {annotation_file}")
        coco = COCO(annotation_file)
        
        print(f"Loaded {len(coco.getImgIds())} images")
        print(f"Loaded {len(coco.getAnnIds())} annotations")
        
        return coco
    
    def create_binary_mask_from_coco(self, 
                                     coco: COCO,
                                     image_id: int,
                                     img_height: int,
                                     img_width: int) -> np.ndarray:
        """
        Create binary mask from COCO annotations
        
        Args:
            coco: COCO object
            image_id: Image ID
            img_height: Image height
            img_width: Image width
            
        Returns:
            Binary mask (H, W) with all instances combined
        """
        # Get all annotations for this image
        ann_ids = coco.getAnnIds(imgIds=image_id)
        anns = coco.loadAnns(ann_ids)
        
        # Create empty mask
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        
        # Add all instances to mask
        for ann in anns:
            # Convert RLE or polygon to mask
            if 'segmentation' in ann:
                if isinstance(ann['segmentation'], list):
                    # Polygon format
                    rles = coco_mask.frPyObjects(
                        ann['segmentation'],
                        img_height,
                        img_width
                    )
                    rle = coco_mask.merge(rles)
                else:
                    # RLE format
                    rle = ann['segmentation']
                
                instance_mask = coco_mask.decode(rle)
                mask = np.logical_or(mask, instance_mask).astype(np.uint8)
        
        return mask * 255  # Convert to 0-255 range
    
    def process_dataset(self, 
                       annotation_file: str,
                       train_ratio: float = 0.70,
                       val_ratio: float = 0.15,
                       test_ratio: float = 0.15):
        """
        Process dataset and split into train/val/test
        
        Args:
            annotation_file: Path to COCO annotations
            train_ratio: Training set ratio (default 0.70 as per paper)
            val_ratio: Validation set ratio (default 0.15 as per paper)
            test_ratio: Test set ratio (default 0.15 as per paper)
        """
        print("\n" + "="*80)
        print("PROCESSING DATASET")
        print("="*80)
        
        # Load annotations
        coco = self.load_coco_annotations(annotation_file)
        
        # Get all image IDs
        img_ids = coco.getImgIds()
        np.random.seed(42)  # For reproducibility
        np.random.shuffle(img_ids)
        
        # Split dataset
        n_total = len(img_ids)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_ids = img_ids[:n_train]
        val_ids = img_ids[n_train:n_train + n_val]
        test_ids = img_ids[n_train + n_val:]
        
        print(f"\nDataset split:")
        print(f"  Train: {len(train_ids)} images ({len(train_ids)/n_total*100:.1f}%)")
        print(f"  Val:   {len(val_ids)} images ({len(val_ids)/n_total*100:.1f}%)")
        print(f"  Test:  {len(test_ids)} images ({len(test_ids)/n_total*100:.1f}%)")
        
        # Process each split
        splits = {
            'train': train_ids,
            'val': val_ids,
            'test': test_ids
        }
        
        for split_name, split_ids in splits.items():
            print(f"\nProcessing {split_name} set...")
            self._process_split(coco, split_ids, split_name)
        
        print("\n" + "="*80)
        print("DATASET PROCESSING COMPLETED!")
        print("="*80)
        
        # Print directory structure
        self._print_directory_structure()
    
    def _process_split(self, coco: COCO, image_ids: list, split_name: str):
        """
        Process a single dataset split
        
        Args:
            coco: COCO object
            image_ids: List of image IDs for this split
            split_name: 'train', 'val', or 'test'
        """
        for img_id in tqdm(image_ids, desc=f"Processing {split_name}"):
            # Get image info
            img_info = coco.loadImgs(img_id)[0]
            img_filename = img_info['file_name']
            
            # Load and resize image (640x480 as per paper)
            img_path = self.raw_data_dir / 'images' / img_filename
            
            if not img_path.exists():
                print(f"Warning: Image not found: {img_path}")
                continue
            
            img = cv2.imread(str(img_path))
            img = cv2.resize(img, (640, 480))
            
            # Create mask
            mask = self.create_binary_mask_from_coco(
                coco, 
                img_id,
                img_height=img_info['height'],
                img_width=img_info['width']
            )
            mask = cv2.resize(mask, (640, 480), interpolation=cv2.INTER_NEAREST)
            
            # Save image
            output_img_path = self.output_dir / 'images' / split_name / img_filename
            cv2.imwrite(str(output_img_path), img)
            
            # Save mask
            mask_filename = img_filename.replace('.jpg', '.png')
            output_mask_path = self.output_dir / 'masks' / split_name / mask_filename
            cv2.imwrite(str(output_mask_path), mask)
    
    def _print_directory_structure(self):
        """Print final directory structure"""
        print("\nDataset directory structure:")
        print(f"{self.output_dir}/")
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / 'images' / split
            mask_dir = self.output_dir / 'masks' / split
            
            n_images = len(list(img_dir.glob('*')))
            n_masks = len(list(mask_dir.glob('*')))
            
            print(f"  ├── images/{split}/ ({n_images} images)")
            print(f"  └── masks/{split}/  ({n_masks} masks)")
    
    def verify_dataset(self):
        """
        Verify dataset integrity
        """
        print("\n" + "="*80)
        print("VERIFYING DATASET")
        print("="*80)
        
        issues = []
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / 'images' / split
            mask_dir = self.output_dir / 'masks' / split
            
            img_files = set([f.stem for f in img_dir.glob('*')])
            mask_files = set([f.stem for f in mask_dir.glob('*')])
            
            # Check for missing masks
            missing_masks = img_files - mask_files
            if missing_masks:
                issues.append(f"{split}: Missing masks for {len(missing_masks)} images")
            
            # Check for missing images
            missing_images = mask_files - img_files
            if missing_images:
                issues.append(f"{split}: Missing images for {len(missing_images)} masks")
            
            # Check mask validity
            for mask_file in mask_dir.glob('*.png'):
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                
                if mask is None:
                    issues.append(f"Corrupted mask: {mask_file}")
                    continue
                
                # Check if mask is binary
                unique_values = np.unique(mask)
                if not all(v in [0, 255] for v in unique_values):
                    issues.append(f"Non-binary mask: {mask_file}")
                
                # Check if mask is empty
                if mask.max() == 0:
                    issues.append(f"Empty mask: {mask_file}")
        
        if issues:
            print("\n⚠️  Issues found:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("\n✅ Dataset verification passed!")
            print("All images and masks are valid.")
    
    def create_sample_visualizations(self, num_samples: int = 5):
        """
        Create sample visualizations to verify dataset
        
        Args:
            num_samples: Number of samples to visualize per split
        """
        print("\n" + "="*80)
        print("CREATING SAMPLE VISUALIZATIONS")
        print("="*80)
        
        output_viz_dir = self.output_dir / 'visualizations'
        output_viz_dir.mkdir(exist_ok=True)
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / 'images' / split
            mask_dir = self.output_dir / 'masks' / split
            
            # Get random samples
            img_files = list(img_dir.glob('*'))[:num_samples]
            
            for img_file in img_files:
                # Load image
                img = cv2.imread(str(img_file))
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Load mask
                mask_file = mask_dir / (img_file.stem + '.png')
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                
                # Create overlay
                overlay = img_rgb.copy()
                overlay[mask > 127] = overlay[mask > 127] * 0.5 + np.array([255, 0, 0]) * 0.5
                
                # Create visualization
                import matplotlib.pyplot as plt
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].imshow(img_rgb)
                axes[0].set_title('Original Image')
                axes[0].axis('off')
                
                axes[1].imshow(mask, cmap='gray')
                axes[1].set_title('Mask')
                axes[1].axis('off')
                
                axes[2].imshow(overlay.astype(np.uint8))
                axes[2].set_title('Overlay')
                axes[2].axis('off')
                
                plt.tight_layout()
                
                output_path = output_viz_dir / f'{split}_{img_file.stem}.png'
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                plt.close()
        
        print(f"\nVisualizations saved to: {output_viz_dir}")
    
    def create_dataset_statistics(self):
        """
        Create dataset statistics report
        """
        print("\n" + "="*80)
        print("DATASET STATISTICS")
        print("="*80)
        
        stats = {}
        
        for split in ['train', 'val', 'test']:
            mask_dir = self.output_dir / 'masks' / split
            
            mask_areas = []
            fruit_counts = []
            
            for mask_file in mask_dir.glob('*.png'):
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                
                # Calculate mask area
                mask_area = (mask > 127).sum()
                mask_areas.append(mask_area)
                
                # Count fruits (connected components)
                num_labels, _ = cv2.connectedComponents(mask)
                fruit_counts.append(num_labels - 1)  # Subtract background
            
            stats[split] = {
                'num_images': len(mask_areas),
                'avg_mask_area': np.mean(mask_areas),
                'std_mask_area': np.std(mask_areas),
                'avg_fruits_per_image': np.mean(fruit_counts),
                'std_fruits_per_image': np.std(fruit_counts),
                'total_fruits': sum(fruit_counts)
            }
        
        # Print statistics
        for split, split_stats in stats.items():
            print(f"\n{split.upper()} SET:")
            print(f"  Images: {split_stats['num_images']}")
            print(f"  Total fruits: {split_stats['total_fruits']}")
            print(f"  Avg fruits/image: {split_stats['avg_fruits_per_image']:.2f} ± {split_stats['std_fruits_per_image']:.2f}")
            print(f"  Avg mask area: {split_stats['avg_mask_area']:.0f} ± {split_stats['std_mask_area']:.0f} pixels")
        
        # Save to JSON
        stats_file = self.output_dir / 'dataset_statistics.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\nStatistics saved to: {stats_file}")


def main():
    """Main dataset preparation script"""
    
    print("="*80)
    print("POMEGRANATE DATASET PREPARATION")
    print("Original paper: Giménez-Gallego et al., 2024")
    print("DOI: 10.5281/ZENODO.10715491")
    print("="*80)
    
    # Configuration
    config = {
        'raw_data_dir': './raw_data',
        'output_dir': './data',
        'annotation_file': './raw_data/annotations.json',
        'train_ratio': 0.70,
        'val_ratio': 0.15,
        'test_ratio': 0.15
    }
    
    # Initialize preparator
    preparator = DatasetPreparator(
        raw_data_dir=config['raw_data_dir'],
        output_dir=config['output_dir']
    )
    
    # Check if raw data exists
    raw_data_path = Path(config['raw_data_dir'])
    if not raw_data_path.exists():
        print("\n⚠️  Raw data directory not found!")
        preparator.download_dataset()
        return
    
    # Process dataset
    if Path(config['annotation_file']).exists():
        preparator.process_dataset(
            annotation_file=config['annotation_file'],
            train_ratio=config['train_ratio'],
            val_ratio=config['val_ratio'],
            test_ratio=config['test_ratio']
        )
    else:
        print(f"\n⚠️  Annotation file not found: {config['annotation_file']}")
        print("Please ensure the dataset is downloaded correctly.")
        return
    
    # Verify dataset
    preparator.verify_dataset()
    
    # Create visualizations
    preparator.create_sample_visualizations(num_samples=5)
    
    # Create statistics
    preparator.create_dataset_statistics()
    
    print("\n" + "="*80)
    print("DATASET PREPARATION COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nYou can now run the training script:")
    print("  python sam_finetuning_pomegranate.py")


if __name__ == "__main__":
    main()
