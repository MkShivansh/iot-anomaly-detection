"""
Menu-Driven Visualization System for IoT IDS Results
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cm
import os
import sys

class ResultsVisualizer:
    def __init__(self):
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Your latest results
        self.your_results = {
            'Isolation Forest': {
                'precision': 0.8099,
                'recall': 0.8220,
                'f1_score': 0.8159,
                'accuracy': 0.9193
            },
            'One-Class SVM': {
                'precision': 0.8088,
                'recall': 0.8670,
                'f1_score': 0.8369,
                'accuracy': 0.9265
            }
        }
        
        # Base paper results
        self.base_paper_results = {
            'Isolation Forest': {
                'precision': 0.92,
                'recall': 0.88,
                'f1_score': 0.90
            },
            'One-Class SVM': {
                'precision': 0.87,
                'recall': 0.82,
                'f1_score': 0.84
            }
        }
        
        # Your confusion matrices
        self.your_if_cm = np.array([[3220, 380], [178, 822]])
        self.your_ocsvm_cm = np.array([[3395, 205], [133, 867]])
        
        # Create output directory
        self.output_dir = "visualization_output"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def display_menu(self):
        """Display the main menu."""
        print("\n" + "="*70)
        print("MENU-DRIVEN VISUALIZATION SYSTEM")
        print("="*70)
        print("1. View All Results Summary")
        print("2. Bar Chart Comparison")
        print("3. Radar Chart Comparison")
        print("4. Confusion Matrices Visualization")
        print("5. F1-Score Focused Analysis")
        print("6. Summary Table")
        print("7. Generate All Visualizations")
        print("8. Update Your Results")
        print("9. View Saved Visualizations")
        print("0. Exit")
        print("="*70)
    
    def view_summary(self):
        """Display summary of results."""
        print("\n" + "="*70)
        print("RESULTS SUMMARY")
        print("="*70)
        
        print("\nYOUR RESULTS:")
        print("-"*40)
        print(f"{'Algorithm':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Accuracy':<10}")
        print("-"*40)
        for algo in ['Isolation Forest', 'One-Class SVM']:
            print(f"{algo:<20} {self.your_results[algo]['precision']:<10.4f} "
                  f"{self.your_results[algo]['recall']:<10.4f} "
                  f"{self.your_results[algo]['f1_score']:<10.4f} "
                  f"{self.your_results[algo]['accuracy']:<10.4f}")
        
        print("\nBASE PAPER RESULTS:")
        print("-"*40)
        print(f"{'Algorithm':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-"*40)
        for algo in ['Isolation Forest', 'One-Class SVM']:
            print(f"{algo:<20} {self.base_paper_results[algo]['precision']:<10.4f} "
                  f"{self.base_paper_results[algo]['recall']:<10.4f} "
                  f"{self.base_paper_results[algo]['f1_score']:<10.4f}")
        
        print("\n" + "="*70)
        print("PERFORMANCE ANALYSIS:")
        print("="*70)
        
        for algo in ['Isolation Forest', 'One-Class SVM']:
            print(f"\n{algo}:")
            print(f"  F1-Score Difference: {self.your_results[algo]['f1_score'] - self.base_paper_results[algo]['f1_score']:+.4f}")
            print(f"  Precision Difference: {self.your_results[algo]['precision'] - self.base_paper_results[algo]['precision']:+.4f}")
            print(f"  Recall Difference: {self.your_results[algo]['recall'] - self.base_paper_results[algo]['recall']:+.4f}")
            
            if abs(self.your_results[algo]['f1_score'] - self.base_paper_results[algo]['f1_score']) < 0.05:
                print(f"  ✓ F1-Score is close to base paper (difference < 0.05)")
            else:
                print(f"  ⚠ F1-Score differs significantly from base paper")
    
    def create_bar_chart(self):
        """Create bar chart comparison."""
        print("\nGenerating Bar Chart Comparison...")
        
        algorithms = ['Isolation Forest', 'One-Class SVM']
        metrics = ['Precision', 'Recall', 'F1-Score']
        # Map display names to dictionary keys
        key_map = {'Precision': 'precision', 'Recall': 'recall', 'F1-Score': 'f1_score'}
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Performance Comparison: Your Results vs Base Paper', fontsize=16, fontweight='bold')
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            x = np.arange(2)
            width = 0.35
            dict_key = key_map[metric]
            
            your_vals = [self.your_results[algo][dict_key] for algo in algorithms]
            base_vals = [self.base_paper_results[algo][dict_key] for algo in algorithms]
            
            bars1 = ax.bar(x - width/2, your_vals, width, label='Your Results', 
                          color='skyblue', edgecolor='black', alpha=0.8)
            bars2 = ax.bar(x + width/2, base_vals, width, label='Base Paper', 
                          color='lightcoral', edgecolor='black', alpha=0.8)
            
            # Add value labels
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=10)
            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=10)
            
            ax.set_xlabel('Algorithm', fontsize=12)
            ax.set_ylabel(f'{metric} Score', fontsize=12)
            ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(algorithms)
            ax.set_ylim([0, 1.1])
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'bar_chart_comparison.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Bar chart saved as: {filename}")
    
    def create_radar_chart(self):
        """Create radar chart comparison."""
        print("\nGenerating Radar Chart Comparison...")
        
        algorithms = ['Isolation Forest', 'One-Class SVM']
        metrics = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
        
        fig = plt.figure(figsize=(12, 6))
        
        # Your results
        your_if_metrics = [
            self.your_results['Isolation Forest']['precision'],
            self.your_results['Isolation Forest']['recall'],
            self.your_results['Isolation Forest']['f1_score'],
            self.your_results['Isolation Forest']['accuracy']
        ]
        
        your_ocsvm_metrics = [
            self.your_results['One-Class SVM']['precision'],
            self.your_results['One-Class SVM']['recall'],
            self.your_results['One-Class SVM']['f1_score'],
            self.your_results['One-Class SVM']['accuracy']
        ]
        
        # Base paper results
        base_if_metrics = [
            self.base_paper_results['Isolation Forest']['precision'],
            self.base_paper_results['Isolation Forest']['recall'],
            self.base_paper_results['Isolation Forest']['f1_score'],
            0.92  # Placeholder
        ]
        
        base_ocsvm_metrics = [
            self.base_paper_results['One-Class SVM']['precision'],
            self.base_paper_results['One-Class SVM']['recall'],
            self.base_paper_results['One-Class SVM']['f1_score'],
            0.87  # Placeholder
        ]
        
        # Create subplots
        ax1 = fig.add_subplot(121, projection='polar')
        ax2 = fig.add_subplot(122, projection='polar')
        
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        
        # Plot Isolation Forest
        ax1.plot(angles, your_if_metrics + [your_if_metrics[0]], 'o-', linewidth=2, 
                 label='Your Results', color='blue', markersize=8)
        ax1.plot(angles, base_if_metrics + [base_if_metrics[0]], 's-', linewidth=2,
                 label='Base Paper', color='red', markersize=8)
        ax1.fill(angles, your_if_metrics + [your_if_metrics[0]], alpha=0.25, color='blue')
        ax1.fill(angles, base_if_metrics + [base_if_metrics[0]], alpha=0.25, color='red')
        ax1.set_title('Isolation Forest', fontsize=14, fontweight='bold')
        
        # Plot One-Class SVM
        ax2.plot(angles, your_ocsvm_metrics + [your_ocsvm_metrics[0]], 'o-', linewidth=2,
                 label='Your Results', color='green', markersize=8)
        ax2.plot(angles, base_ocsvm_metrics + [base_ocsvm_metrics[0]], 's-', linewidth=2,
                 label='Base Paper', color='orange', markersize=8)
        ax2.fill(angles, your_ocsvm_metrics + [your_ocsvm_metrics[0]], alpha=0.25, color='green')
        ax2.fill(angles, base_ocsvm_metrics + [base_ocsvm_metrics[0]], alpha=0.25, color='orange')
        ax2.set_title('One-Class SVM', fontsize=14, fontweight='bold')
        
        # Configure both plots
        for ax in [ax1, ax2]:
            ax.set_xticks(angles)
            ax.set_xticklabels(metrics)
            ax.set_ylim(0, 1)
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
            ax.grid(True)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.suptitle('Radar Chart Comparison of Performance Metrics', fontsize=16, fontweight='bold')
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'radar_chart_comparison.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Radar chart saved as: {filename}")
    
    def create_confusion_matrices(self):
        """Create confusion matrices visualization."""
        print("\nGenerating Confusion Matrices...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Confusion Matrices - Your Results', fontsize=16, fontweight='bold')
        
        # Isolation Forest
        ax1 = axes[0]
        sns.heatmap(self.your_if_cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                    xticklabels=['Predicted Normal', 'Predicted Attack'],
                    yticklabels=['Actual Normal', 'Actual Attack'])
        ax1.set_title('Isolation Forest', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted Label', fontsize=12)
        ax1.set_ylabel('Actual Label', fontsize=12)
        
        # One-Class SVM
        ax2 = axes[1]
        sns.heatmap(self.your_ocsvm_cm, annot=True, fmt='d', cmap='Greens', ax=ax2,
                    xticklabels=['Predicted Normal', 'Predicted Attack'],
                    yticklabels=['Actual Normal', 'Actual Attack'])
        ax2.set_title('One-Class SVM', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Predicted Label', fontsize=12)
        ax2.set_ylabel('Actual Label', fontsize=12)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'confusion_matrices.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Confusion matrices saved as: {filename}")
        
        # Print confusion matrix analysis
        print("\nConfusion Matrix Analysis:")
        print("-"*40)
        
        for algo, cm_matrix in [('Isolation Forest', self.your_if_cm), 
                               ('One-Class SVM', self.your_ocsvm_cm)]:
            tn, fp, fn, tp = cm_matrix[0,0], cm_matrix[0,1], cm_matrix[1,0], cm_matrix[1,1]
            print(f"\n{algo}:")
            print(f"  True Positives (TP): {tp}")
            print(f"  True Negatives (TN): {tn}")
            print(f"  False Positives (FP): {fp}")
            print(f"  False Negatives (FN): {fn}")
            print(f"  Total: {tn+fp+fn+tp}")
    
    def create_f1_analysis(self):
        """Create F1-score focused analysis."""
        print("\nGenerating F1-Score Analysis...")
        
        algorithms = ['Isolation Forest', 'One-Class SVM']
        
        your_f1 = [self.your_results[algo]['f1_score'] for algo in algorithms]
        base_f1 = [self.base_paper_results[algo]['f1_score'] for algo in algorithms]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(algorithms))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, your_f1, width, label='Your Results', 
                      color=['#1f77b4', '#ff7f0e'], edgecolor='black', alpha=0.8)
        bars2 = ax.bar(x + width/2, base_f1, width, label='Base Paper', 
                      color=['#2ca02c', '#d62728'], edgecolor='black', alpha=0.8)
        
        # Add value labels and difference
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            height2 = bar2.get_height()
            diff = height1 - height2
            
            ax.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.01,
                   f'{height1:.3f}', ha='center', va='bottom', fontsize=11)
            ax.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.01,
                   f'{height2:.3f}', ha='center', va='bottom', fontsize=11)
            
            # Add difference line and text
            max_height = max(height1, height2)
            ax.plot([bar1.get_x() + bar1.get_width()/2, bar2.get_x() + bar2.get_width()/2],
                   [max_height + 0.05, max_height + 0.05], 'k-', linewidth=1)
            ax.text((bar1.get_x() + bar2.get_x() + bar2.get_width())/2, 
                   max_height + 0.07, f'Δ={diff:+.3f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Algorithm', fontsize=12)
        ax.set_ylabel('F1-Score', fontsize=12)
        ax.set_title('F1-Score Comparison: Your Implementation vs Base Paper', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms)
        ax.set_ylim([0, 1.0])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add horizontal line at base paper average
        avg_base_f1 = np.mean(base_f1)
        ax.axhline(y=avg_base_f1, color='r', linestyle='--', alpha=0.5, 
                  label=f'Base Paper Avg: {avg_base_f1:.3f}')
        ax.legend()
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'f1_score_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ F1-Score analysis saved as: {filename}")
        
        # Print F1 analysis
        print("\nF1-Score Analysis:")
        print("-"*40)
        for algo, y_f1, b_f1 in zip(algorithms, your_f1, base_f1):
            diff = y_f1 - b_f1
            print(f"\n{algo}:")
            print(f"  Your F1: {y_f1:.4f}")
            print(f"  Base Paper F1: {b_f1:.4f}")
            print(f"  Difference: {diff:+.4f}")
            if abs(diff) < 0.05:
                print(f"  ✓ Close match (difference < 0.05)")
            elif diff > 0:
                print(f"  ✓ Your result is better!")
            else:
                print(f"  ⚠ Base paper result is better")
    
    def create_summary_table(self):
        """Create summary table."""
        print("\nGenerating Summary Table...")
        
        data = {
            'Algorithm': ['Isolation Forest', 'Isolation Forest', 'One-Class SVM', 'One-Class SVM'],
            'Source': ['Your Results', 'Base Paper', 'Your Results', 'Base Paper'],
            'Precision': [self.your_results['Isolation Forest']['precision'],
                         self.base_paper_results['Isolation Forest']['precision'],
                         self.your_results['One-Class SVM']['precision'],
                         self.base_paper_results['One-Class SVM']['precision']],
            'Recall': [self.your_results['Isolation Forest']['recall'],
                      self.base_paper_results['Isolation Forest']['recall'],
                      self.your_results['One-Class SVM']['recall'],
                      self.base_paper_results['One-Class SVM']['recall']],
            'F1-Score': [self.your_results['Isolation Forest']['f1_score'],
                        self.base_paper_results['Isolation Forest']['f1_score'],
                        self.your_results['One-Class SVM']['f1_score'],
                        self.base_paper_results['One-Class SVM']['f1_score']]
        }
        
        df = pd.DataFrame(data)
        
        # Create figure for table
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.axis('tight')
        ax.axis('off')
        
        # Create table
        table = ax.table(cellText=df.round(3).values,
                         colLabels=df.columns,
                         cellLoc='center',
                         loc='center',
                         colColours=['#f0f0f0']*len(df.columns))
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.5)
        
        # Style header
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#4C72B0')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style your results rows
        for i in [0, 2]:
            for j in range(len(df.columns)):
                table[(i+1, j)].set_facecolor('#e6f3ff')
        
        # Style base paper rows
        for i in [1, 3]:
            for j in range(len(df.columns)):
                table[(i+1, j)].set_facecolor('#ffe6e6')
        
        plt.title('Performance Metrics Comparison Table', fontsize=14, fontweight='bold', pad=20)
        filename = os.path.join(self.output_dir, 'summary_table.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Summary table saved as: {filename}")
        
        # Display table in console
        print("\n" + "="*70)
        print("SUMMARY TABLE")
        print("="*70)
        print(df.to_string(index=False))
    
    def generate_all_visualizations(self):
        """Generate all visualizations."""
        print("\n" + "="*70)
        print("GENERATING ALL VISUALIZATIONS")
        print("="*70)
        
        self.view_summary()
        self.create_bar_chart()
        self.create_radar_chart()
        self.create_confusion_matrices()
        self.create_f1_analysis()
        self.create_summary_table()
        
        print("\n" + "="*70)
        print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("="*70)
        print(f"\nFiles saved in directory: {self.output_dir}/")
        print("\nGenerated files:")
        for file in os.listdir(self.output_dir):
            if file.endswith('.png'):
                print(f"  - {file}")
    
    def update_results(self):
        """Update your results manually."""
        print("\n" + "="*70)
        print("UPDATE YOUR RESULTS")
        print("="*70)
        
        print("\nCurrent Results:")
        print("-"*40)
        for algo in ['Isolation Forest', 'One-Class SVM']:
            print(f"\n{algo}:")
            print(f"  Precision: {self.your_results[algo]['precision']}")
            print(f"  Recall: {self.your_results[algo]['recall']}")
            print(f"  F1-Score: {self.your_results[algo]['f1_score']}")
            print(f"  Accuracy: {self.your_results[algo]['accuracy']}")
        
        print("\nEnter new values (press Enter to keep current):")
        
        for algo in ['Isolation Forest', 'One-Class SVM']:
            print(f"\n{algo}:")
            
            new_precision = input(f"  Precision [{self.your_results[algo]['precision']}]: ")
            if new_precision:
                self.your_results[algo]['precision'] = float(new_precision)
            
            new_recall = input(f"  Recall [{self.your_results[algo]['recall']}]: ")
            if new_recall:
                self.your_results[algo]['recall'] = float(new_recall)
            
            new_f1 = input(f"  F1-Score [{self.your_results[algo]['f1_score']}]: ")
            if new_f1:
                self.your_results[algo]['f1_score'] = float(new_f1)
            
            new_accuracy = input(f"  Accuracy [{self.your_results[algo]['accuracy']}]: ")
            if new_accuracy:
                self.your_results[algo]['accuracy'] = float(new_accuracy)
        
        # Update confusion matrices if needed
        update_cm = input("\nUpdate confusion matrices? (y/n): ").lower()
        if update_cm == 'y':
            print("\nIsolation Forest Confusion Matrix:")
            tn = int(input("  True Negatives (TN): "))
            fp = int(input("  False Positives (FP): "))
            fn = int(input("  False Negatives (FN): "))
            tp = int(input("  True Positives (TP): "))
            self.your_if_cm = np.array([[tn, fp], [fn, tp]])
            
            print("\nOne-Class SVM Confusion Matrix:")
            tn = int(input("  True Negatives (TN): "))
            fp = int(input("  False Positives (FP): "))
            fn = int(input("  False Negatives (FN): "))
            tp = int(input("  True Positives (TP): "))
            self.your_ocsvm_cm = np.array([[tn, fp], [fn, tp]])
        
        print("\n✓ Results updated successfully!")
    
    def view_saved_visualizations(self):
        """View list of saved visualizations."""
        print("\n" + "="*70)
        print("SAVED VISUALIZATIONS")
        print("="*70)
        
        if not os.path.exists(self.output_dir):
            print(f"Directory '{self.output_dir}' does not exist.")
            return
        
        files = [f for f in os.listdir(self.output_dir) if f.endswith('.png')]
        
        if not files:
            print("No visualizations found. Generate some first!")
            return
        
        print(f"\nVisualizations in '{self.output_dir}/':")
        print("-"*40)
        
        for i, file in enumerate(files, 1):
            file_path = os.path.join(self.output_dir, file)
            size_kb = os.path.getsize(file_path) / 1024
            print(f"{i}. {file} ({size_kb:.1f} KB)")
        
        print("\nTo open a visualization, navigate to the directory and open the PNG file.")
        print(f"Directory path: {os.path.abspath(self.output_dir)}")
    
    def run(self):
        """Run the menu-driven system."""
        while True:
            self.display_menu()
            
            try:
                choice = input("\nEnter your choice (0-9): ").strip()
                
                if choice == '0':
                    print("\nThank you for using the Visualization System!")
                    print("Goodbye!")
                    break
                
                elif choice == '1':
                    self.view_summary()
                
                elif choice == '2':
                    self.create_bar_chart()
                
                elif choice == '3':
                    self.create_radar_chart()
                
                elif choice == '4':
                    self.create_confusion_matrices()
                
                elif choice == '5':
                    self.create_f1_analysis()
                
                elif choice == '6':
                    self.create_summary_table()
                
                elif choice == '7':
                    self.generate_all_visualizations()
                
                elif choice == '8':
                    self.update_results()
                
                elif choice == '9':
                    self.view_saved_visualizations()
                
                else:
                    print("\n❌ Invalid choice! Please enter a number between 0 and 9.")
                
                input("\nPress Enter to continue...")
                
            except KeyboardInterrupt:
                print("\n\nProgram interrupted by user.")
                break
            except Exception as e:
                print(f"\n❌ An error occurred: {e}")
                input("\nPress Enter to continue...")

def main():
    """Main function."""
    print("\n" + "="*70)
    print("IOT IDS RESULTS VISUALIZATION SYSTEM")
    print("="*70)
    print("Compare your implementation results with the base paper")
    print("="*70)
    
    # Check for required libraries
    required_libs = ['matplotlib', 'seaborn', 'numpy', 'pandas']
    missing_libs = []
    
    for lib in required_libs:
        try:
            __import__(lib)
        except ImportError:
            missing_libs.append(lib)
    
    if missing_libs:
        print(f"\n⚠ Missing required libraries: {', '.join(missing_libs)}")
        print("Install them using: pip install " + " ".join(missing_libs))
        return
    
    # Create and run visualizer
    visualizer = ResultsVisualizer()
    visualizer.run()

if __name__ == "__main__":
    main()