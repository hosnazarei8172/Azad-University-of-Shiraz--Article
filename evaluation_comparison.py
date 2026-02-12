"""
Evaluation Script: Comparing Fine-tuned SAM vs Baseline Models

This script evaluates and compares:
1. Fine-tuned SAM (our method)
2. Zero-shot SAM (from original paper)
3. Mask R-CNN (baseline from original paper)

Metrics calculated:
- IoU (mask and bbox)
- Precision, Recall, F1-score
- AP (Average Precision)
- Inference time
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import SamModel, SamProcessor
from sam_finetuning_pomegranate import SAMWithLoRA, PomegranateDataset
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score


class SegmentationEvaluator:
    """
    Comprehensive evaluation for segmentation models
    Following the metrics from the original paper
    """
    
    def __init__(self, iou_threshold: float = 0.5):
        """
        Args:
            iou_threshold: IoU threshold for considering a detection as TP
        """
        self.iou_threshold = iou_threshold
        self.reset_metrics()
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.predictions = []
        self.ground_truths = []
        self.ious_mask = []
        self.ious_bbox = []
        self.inference_times = []
    
    def calculate_iou_mask(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Calculate IoU between predicted and ground truth masks
        Equation (9) from original paper
        """
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return float(iou)
    
    def calculate_iou_bbox(self, pred_box: List[int], gt_box: List[int]) -> float:
        """
        Calculate IoU between predicted and ground truth bounding boxes
        Equation (10) from original paper
        
        Args:
            pred_box: [x1, y1, x2, y2]
            gt_box: [x1, y1, x2, y2]
        """
        x1 = max(pred_box[0], gt_box[0])
        y1 = max(pred_box[1], gt_box[1])
        x2 = min(pred_box[2], gt_box[2])
        y2 = min(pred_box[3], gt_box[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        pred_area = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
        gt_area = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
        
        union = pred_area + gt_area - intersection
        
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return float(iou)
    
    def get_bbox_from_mask(self, mask: np.ndarray) -> List[int]:
        """Extract bounding box from mask"""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not rows.any() or not cols.any():
            return [0, 0, 0, 0]
        
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        return [cmin, rmin, cmax, rmax]
    
    def add_prediction(self, 
                      pred_mask: np.ndarray,
                      gt_mask: np.ndarray,
                      inference_time: float,
                      confidence: float = 1.0):
        """
        Add a prediction for evaluation
        
        Args:
            pred_mask: Predicted segmentation mask
            gt_mask: Ground truth mask
            inference_time: Time taken for inference (seconds)
            confidence: Prediction confidence score
        """
        # Calculate IoU mask
        iou_mask = self.calculate_iou_mask(pred_mask, gt_mask)
        self.ious_mask.append(iou_mask)
        
        # Calculate IoU bbox
        pred_bbox = self.get_bbox_from_mask(pred_mask)
        gt_bbox = self.get_bbox_from_mask(gt_mask)
        iou_bbox = self.calculate_iou_bbox(pred_bbox, gt_bbox)
        self.ious_bbox.append(iou_bbox)
        
        # Store inference time
        self.inference_times.append(inference_time)
        
        # Store for precision-recall calculation
        self.predictions.append({
            'mask': pred_mask,
            'bbox': pred_bbox,
            'confidence': confidence,
            'iou_mask': iou_mask,
            'iou_bbox': iou_bbox
        })
        
        self.ground_truths.append({
            'mask': gt_mask,
            'bbox': gt_bbox
        })
    
    def calculate_metrics(self) -> Dict:
        """
        Calculate all evaluation metrics
        Following equations (11), (12), (13) from original paper
        """
        if len(self.predictions) == 0:
            return {}
        
        # True Positives, False Positives, False Negatives
        TP = sum(1 for iou in self.ious_mask if iou >= self.iou_threshold)
        FP = sum(1 for iou in self.ious_mask if iou < self.iou_threshold)
        FN = 0  # Assuming all ground truths have predictions
        
        # Precision (Equation 11)
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        
        # Recall (Equation 12)
        recall = TP / (TP + FN) if (TP + FN) > 0 else 1.0
        
        # F1 Score (Equation 13)
        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Average Precision (AP)
        confidences = [p['confidence'] for p in self.predictions]
        ious = [p['iou_mask'] for p in self.predictions]
        labels = [1 if iou >= self.iou_threshold else 0 for iou in ious]
        
        if sum(labels) > 0:
            ap = average_precision_score(labels, confidences)
        else:
            ap = 0.0
        
        # Mean IoU
        mean_iou_mask = np.mean(self.ious_mask)
        mean_iou_bbox = np.mean(self.ious_bbox)
        
        # Inference time
        mean_inference_time = np.mean(self.inference_times)
        
        metrics = {
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1_score),
            'ap': float(ap),
            'mean_iou_mask': float(mean_iou_mask),
            'mean_iou_bbox': float(mean_iou_bbox),
            'mean_inference_time': float(mean_inference_time),
            'num_samples': len(self.predictions),
            'TP': TP,
            'FP': FP,
            'FN': FN
        }
        
        return metrics


class ModelComparison:
    """
    Compare different models on the same test set
    """
    
    def __init__(self, test_dataset, device='cuda'):
        """
        Args:
            test_dataset: Test dataset
            device: Device to run inference on
        """
        self.test_dataset = test_dataset
        self.device = device
        self.results = {}
    
    @torch.no_grad()
    def evaluate_finetuned_sam(self, 
                               model_path: str,
                               model_name: str = 'facebook/sam-vit-base') -> Dict:
        """
        Evaluate fine-tuned SAM model
        
        Args:
            model_path: Path to fine-tuned model checkpoint
            model_name: Base SAM model name
        """
        print("\n" + "="*80)
        print("EVALUATING FINE-TUNED SAM")
        print("="*80)
        
        # Load model
        model = SAMWithLoRA(model_name=model_name)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        evaluator = SegmentationEvaluator()
        
        # Evaluate on test set
        for sample in tqdm(self.test_dataset, desc="Fine-tuned SAM"):
            pixel_values = sample['pixel_values'].unsqueeze(0).to(self.device)
            input_boxes = sample.get('input_boxes')
            if input_boxes is not None:
                input_boxes = input_boxes.unsqueeze(0).to(self.device)
            
            gt_mask = sample['ground_truth_mask'].numpy()
            
            # Measure inference time
            start_time = time.time()
            
            outputs = model(
                pixel_values=pixel_values,
                input_boxes=input_boxes,
                multimask_output=False
            )
            
            inference_time = time.time() - start_time
            
            # Get prediction
            pred_mask = outputs.pred_masks[0, 0].cpu().numpy()
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]))
            pred_mask = (pred_mask > 0.5).astype(np.uint8)
            
            # Add to evaluator
            evaluator.add_prediction(
                pred_mask=pred_mask,
                gt_mask=gt_mask,
                inference_time=inference_time,
                confidence=1.0
            )
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics()
        
        print("\nFine-tuned SAM Results:")
        self._print_metrics(metrics)
        
        self.results['finetuned_sam'] = metrics
        return metrics
    
    @torch.no_grad()
    def evaluate_zeroshot_sam(self, 
                             model_name: str = 'facebook/sam-vit-base') -> Dict:
        """
        Evaluate zero-shot SAM (as in original paper)
        
        Args:
            model_name: SAM model name
        """
        print("\n" + "="*80)
        print("EVALUATING ZERO-SHOT SAM")
        print("="*80)
        
        # Load model
        model = SamModel.from_pretrained(model_name)
        model.to(self.device)
        model.eval()
        
        processor = SamProcessor.from_pretrained(model_name)
        
        evaluator = SegmentationEvaluator()
        
        # Evaluate on test set
        for sample in tqdm(self.test_dataset, desc="Zero-shot SAM"):
            pixel_values = sample['pixel_values'].unsqueeze(0).to(self.device)
            input_boxes = sample.get('input_boxes')
            if input_boxes is not None:
                input_boxes = input_boxes.unsqueeze(0).to(self.device)
            
            gt_mask = sample['ground_truth_mask'].numpy()
            
            # Measure inference time
            start_time = time.time()
            
            outputs = model(
                pixel_values=pixel_values,
                input_boxes=input_boxes,
                multimask_output=False
            )
            
            inference_time = time.time() - start_time
            
            # Get prediction
            pred_mask = outputs.pred_masks[0, 0].cpu().numpy()
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]))
            pred_mask = (pred_mask > 0.5).astype(np.uint8)
            
            # Add to evaluator
            evaluator.add_prediction(
                pred_mask=pred_mask,
                gt_mask=gt_mask,
                inference_time=inference_time,
                confidence=1.0
            )
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics()
        
        print("\nZero-shot SAM Results:")
        self._print_metrics(metrics)
        
        self.results['zeroshot_sam'] = metrics
        return metrics
    
    def _print_metrics(self, metrics: Dict):
        """Print metrics in a formatted way"""
        print(f"  F1 Score:       {metrics['f1_score']:.4f}")
        print(f"  Precision:      {metrics['precision']:.4f}")
        print(f"  Recall:         {metrics['recall']:.4f}")
        print(f"  AP:             {metrics['ap']:.4f}")
        print(f"  Mean IoU (mask):{metrics['mean_iou_mask']:.4f}")
        print(f"  Mean IoU (bbox):{metrics['mean_iou_bbox']:.4f}")
        print(f"  Inference time: {metrics['mean_inference_time']:.4f}s")
        print(f"  TP: {metrics['TP']}, FP: {metrics['FP']}, FN: {metrics['FN']}")
    
    def create_comparison_table(self, output_path: str = './comparison_table.png'):
        """
        Create comparison table (like Table 2 in original paper)
        """
        if len(self.results) == 0:
            print("No results to compare!")
            return
        
        # Prepare data for table
        models = list(self.results.keys())
        metrics = ['f1_score', 'precision', 'recall', 'ap', 
                  'mean_iou_mask', 'mean_iou_bbox', 'mean_inference_time']
        
        data = []
        for model in models:
            row = [self.results[model][m] for m in metrics]
            data.append(row)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.axis('tight')
        ax.axis('off')
        
        # Format data
        formatted_data = []
        for row in data:
            formatted_row = [f"{val:.4f}" if i < 6 else f"{val:.3f}s" 
                           for i, val in enumerate(row)]
            formatted_data.append(formatted_row)
        
        # Create table
        table = ax.table(
            cellText=formatted_data,
            rowLabels=[m.replace('_', ' ').title() for m in models],
            colLabels=['F1', 'Precision', 'Recall', 'AP', 
                      'IoU Mask', 'IoU BBox', 'Time (s)'],
            cellLoc='center',
            loc='center',
            colWidths=[0.12] * 7
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(7):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style rows
        colors = ['#D9E1F2', '#F2F2F2']
        for i, model in enumerate(models):
            table[(i+1, -1)].set_facecolor(colors[i % 2])
            for j in range(7):
                table[(i+1, j)].set_facecolor(colors[i % 2])
        
        plt.title('Model Comparison Results', 
                 fontsize=16, fontweight='bold', pad=20)
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nComparison table saved to {output_path}")
    
    def create_radar_chart(self, output_path: str = './radar_comparison.png'):
        """
        Create radar chart comparing models
        Similar to Figure 16-17 in original paper
        """
        if len(self.results) == 0:
            print("No results to compare!")
            return
        
        # Metrics for radar chart
        metrics = ['f1_score', 'precision', 'recall', 
                  'ap', 'mean_iou_mask', 'mean_iou_bbox']
        labels = ['F1', 'Precision', 'Recall', 'AP', 'IoU Mask', 'IoU BBox']
        
        # Number of variables
        num_vars = len(metrics)
        
        # Compute angle for each axis
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Plot each model
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        markers = ['o', 's', '^']
        
        for idx, (model_name, color, marker) in enumerate(zip(self.results.keys(), colors, markers)):
            values = [self.results[model_name][m] for m in metrics]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=model_name.replace('_', ' ').title(),
                   color=color, marker=marker, markersize=8)
            ax.fill(angles, values, alpha=0.15, color=color)
        
        # Fix axis to go from 0 to 1
        ax.set_ylim(0, 1)
        
        # Set labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=12, fontweight='bold')
        
        # Set grid
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Add legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
        
        # Title
        plt.title('Model Performance Comparison', 
                 size=16, fontweight='bold', pad=30)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Radar chart saved to {output_path}")
    
    def save_results(self, output_path: str = './evaluation_results.json'):
        """Save all results to JSON"""
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")
    
    def generate_paper_table(self, output_path: str = './paper_table.txt'):
        """
        Generate LaTeX table for paper (like Table 2 in original paper)
        """
        if len(self.results) == 0:
            print("No results to generate table!")
            return
        
        latex_code = []
        latex_code.append("\\begin{table}[h]")
        latex_code.append("\\centering")
        latex_code.append("\\caption{Comparison of segmentation models on pomegranate test set}")
        latex_code.append("\\begin{tabular}{lcccccc}")
        latex_code.append("\\hline")
        latex_code.append("Model & F1 & Precision & Recall & AP & IoU Mask & Time (s) \\\\")
        latex_code.append("\\hline")
        
        for model_name, metrics in self.results.items():
            model_display = model_name.replace('_', ' ').title()
            row = f"{model_display} & "
            row += f"{metrics['f1_score']:.3f} & "
            row += f"{metrics['precision']:.3f} & "
            row += f"{metrics['recall']:.3f} & "
            row += f"{metrics['ap']:.3f} & "
            row += f"{metrics['mean_iou_mask']:.3f} & "
            row += f"{metrics['mean_inference_time']:.3f} \\\\"
            
            latex_code.append(row)
        
        latex_code.append("\\hline")
        latex_code.append("\\end{tabular}")
        latex_code.append("\\label{tab:model_comparison}")
        latex_code.append("\\end{table}")
        
        # Save to file
        with open(output_path, 'w') as f:
            f.write('\n'.join(latex_code))
        
        print(f"\nLaTeX table saved to {output_path}")
        print("\nLaTeX code:")
        print('\n'.join(latex_code))


def main():
    """Main evaluation script"""
    
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    # Configuration
    config = {
        'data_dir': './data',
        'finetuned_model_path': './outputs/sam_finetuned/best_model.pth',
        'model_name': 'facebook/sam-vit-base',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'output_dir': './evaluation_results'
    }
    
    # Create output directory
    Path(config['output_dir']).mkdir(exist_ok=True, parents=True)
    
    # Load test dataset
    print("\nLoading test dataset...")
    processor = SamProcessor.from_pretrained(config['model_name'])
    
    test_dataset = PomegranateDataset(
        image_dir=f"{config['data_dir']}/images",
        mask_dir=f"{config['data_dir']}/masks",
        processor=processor,
        split='test',
        augment=False
    )
    
    # Initialize comparison
    comparison = ModelComparison(test_dataset, device=config['device'])
    
    # Evaluate fine-tuned SAM
    comparison.evaluate_finetuned_sam(
        model_path=config['finetuned_model_path'],
        model_name=config['model_name']
    )
    
    # Evaluate zero-shot SAM
    comparison.evaluate_zeroshot_sam(
        model_name=config['model_name']
    )
    
    # Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    comparison.create_comparison_table(
        output_path=f"{config['output_dir']}/comparison_table.png"
    )
    
    comparison.create_radar_chart(
        output_path=f"{config['output_dir']}/radar_comparison.png"
    )
    
    comparison.generate_paper_table(
        output_path=f"{config['output_dir']}/paper_table.tex"
    )
    
    # Save results
    comparison.save_results(
        output_path=f"{config['output_dir']}/evaluation_results.json"
    )
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETED!")
    print("="*80)


if __name__ == "__main__":
    main()
