#!/usr/bin/env python3
"""
Calculate exact quantification metrics - based on biological cell names
"""
import pandas as pd
import numpy as np
from collections import defaultdict
import os

def calculate_exact_metrics(csv_file='expression_record_fig6e_simple.csv'):
    """
    Calculate exact metrics based on biological cell names
    """
    print("="*70)
    print("EXACT QUANTIFICATION METRICS CALCULATION")
    print("="*70)
    
    # 1. Load data
    print(f"Loading data file: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"Total data rows: {len(df):,}")
    
    # 2. Extract all unique biological cell names
    print("\n[1] EXTRACTING UNIQUE CELL NAMES...")
    all_cell_names = set()
    
    for entry in df['tp and cell name']:
        try:
            # Format: "003::ABa_ABp"
            if '::' in str(entry):
                time_part, cell_pair = str(entry).split('::', 1)
                cells = cell_pair.split('_')
                
                if len(cells) >= 2:
                    cell1, cell2 = cells[0], cells[1]
                    all_cell_names.add(cell1)
                    all_cell_names.add(cell2)
        except:
            continue
    
    # Sort for readability
    sorted_cells = sorted(list(all_cell_names))
    print(f"   - Total unique biological cell names: {len(sorted_cells)}")
    print(f"   - First 20 cells: {sorted_cells[:20]}")
    if len(sorted_cells) > 20:
        print(f"   - Last 20 cells: {sorted_cells[-20:]}")
    
    # 3. Calculate unique cell-cell contact pairs (time-independent)
    print("\n[2] CALCULATING UNIQUE CELL-CELL CONTACT PAIRS...")
    
    # Dictionary to track pairs and their time points
    cell_pair_dict = defaultdict(set)
    
    for entry in df['tp and cell name'].unique():
        try:
            if '::' in str(entry):
                time_part, cell_pair = str(entry).split('::', 1)
                cells = cell_pair.split('_')
                
                if len(cells) >= 2:
                    cell1, cell2 = cells[0], cells[1]
                    # Sort to ensure A-B and B-A are same
                    sorted_pair = tuple(sorted([cell1, cell2]))
                    cell_pair_dict[sorted_pair].add(time_part)
        except:
            continue
    
    print(f"   - Unique cell-cell contact pairs: {len(cell_pair_dict):,}")
    
    # Show distribution of time points per pair
    time_counts = [len(times) for times in cell_pair_dict.values()]
    print(f"   - Average time points per pair: {np.mean(time_counts):.1f}")
    print(f"   - Min time points per pair: {min(time_counts)}")
    print(f"   - Max time points per pair: {max(time_counts)}")
    
    # 4. Calculate correlation statistics
    print("\n[3] CALCULATING CORRELATION AND GOODNESS OF FIT...")
    
    # Correlation for each embryo
    embryo_correlations = {}
    for embryo in df['Embryo Name'].unique():
        emb_data = df[df['Embryo Name'] == embryo]
        if len(emb_data) > 1:
            corr = emb_data['avg exp'].corr(emb_data['this exp'])
            embryo_correlations[embryo] = corr
    
    # Average correlation
    avg_correlation = np.mean(list(embryo_correlations.values()))
    std_correlation = np.std(list(embryo_correlations.values()))
    
    print(f"   - Correlation by embryo:")
    for emb, corr in embryo_correlations.items():
        print(f"     * {emb}: {corr:.4f}")
    print(f"   - Average correlation coefficient: {avg_correlation:.4f} (±{std_correlation:.4f})")
    
    # R² (coefficient of determination)
    r_squared = avg_correlation ** 2
    print(f"   - R² (goodness of fit): {r_squared:.4f}")
    
    # 5. Calculate variation statistics
    print("\n[4] CALCULATING VARIATION STATISTICS...")
    
    mean_variation = df['variation ratio'].mean()
    median_variation = df['variation ratio'].median()
    std_variation = df['variation ratio'].std()
    
    print(f"   - Mean variation coefficient: {mean_variation:.4f} (±{std_variation:.4f})")
    print(f"   - Median variation coefficient: {median_variation:.4f}")
    
    # 6. High-quality data statistics
    print("\n[5] HIGH-QUALITY DATA STATISTICS...")
    thresholds = [0.1, 0.2, 0.3, 0.5]
    for thresh in thresholds:
        count = (df['variation ratio'] < thresh).sum()
        percentage = count / len(df) * 100
        print(f"   - Variation < {thresh}: {count:,}/{len(df):,} = {percentage:.1f}%")
    
    # 7. Calculate proportional relationship consistency
    print("\n[6] CALCULATING PROPORTIONAL RELATIONSHIP CONSISTENCY...")
    
    # Group by contact pair and time
    pair_time_stats = []
    
    # First, get unique time-contact pairs
    unique_pairs = df['tp and cell name'].unique()
    
    for pair_time in unique_pairs:
        pair_data = df[df['tp and cell name'] == pair_time]
        if len(pair_data) == 3:  # All three embryos
            values = pair_data['this exp'].values
            avg_value = pair_data['avg exp'].iloc[0]
            
            if avg_value > 0:
                # Calculate coefficient of variation
                cv = np.std(values) / np.mean(values)
                pair_time_stats.append({
                    'pair': pair_time,
                    'cv': cv,
                    'mean_exp': avg_value,
                    'std_exp': np.std(values)
                })
    
    if pair_time_stats:
        avg_cv = np.mean([s['cv'] for s in pair_time_stats])
        median_cv = np.median([s['cv'] for s in pair_time_stats])
        print(f"   - Average CV across pairs: {avg_cv:.4f}")
        print(f"   - Median CV across pairs: {median_cv:.4f}")
        print(f"   - Proportional consistency: {1 - avg_cv:.4f}")
    
    # 8. Generate manuscript statements
    print("\n" + "="*70)
    print("MANUSCRIPT STATEMENTS")
    print("="*70)
    
    unique_cells_count = len(sorted_cells)
    unique_pairs_count = len(cell_pair_dict)
    
    # Version 1: Complete statement
    print(f"""
VERSION 1 (Complete statement):
Strikingly, quantification of both cellular ({unique_cells_count} unique cells) 
and subcellular ({unique_pairs_count:,} unique cell-cell contact pairs) 
adhesion revealed exceptional precision across embryo samples, 
from embryogenesis initiation to gastrulation, 
with a goodness of fit > {r_squared:.2f} (proportional relationship) 
and an average correlation coefficient of {avg_correlation:.3f} (Figure X).
""")
    
    # Version 2: Concise statement
    print(f"""
VERSION 2 (Concise statement):
Quantitative analysis of {unique_cells_count} cells and {unique_pairs_count:,} 
cell-cell interfaces demonstrated high reproducibility (R² > {r_squared:.2f}, 
r = {avg_correlation:.3f}) throughout early embryonic development.
""")
    
    # Version 3: Technical statement
    print(f"""
VERSION 3 (Technical statement):
Analysis of adhesion dynamics across {unique_cells_count} cellular entities 
and {unique_pairs_count:,} unique intercellular interfaces revealed 
remarkable experimental reproducibility (mean r = {avg_correlation:.3f} ± {std_correlation:.3f}, 
R² = {r_squared:.3f}) with {len(df[df['variation ratio'] < 0.2])/len(df)*100:.0f}% 
of measurements showing <20% variation between biological replicates.
""")
    
    # 9. Save detailed results
    print("\n[7] SAVING RESULTS...")
    
    results = {
        'unique_cells': unique_cells_count,
        'unique_cell_pairs': unique_pairs_count,
        'total_data_points': len(df),
        'unique_time_contact_pairs': len(unique_pairs),
        'avg_correlation': avg_correlation,
        'correlation_std': std_correlation,
        'r_squared': r_squared,
        'mean_variation': mean_variation,
        'std_variation': std_variation,
        'high_quality_pairs_20percent': (df['variation ratio'] < 0.2).sum(),
        'high_quality_percentage': (df['variation ratio'] < 0.2).sum()/len(df)*100
    }
    
    # Save to file
    with open('exact_quantification_results.txt', 'w') as f:
        f.write("EXACT QUANTIFICATION RESULTS\n")
        f.write("="*50 + "\n\n")
        
        f.write("SUMMARY STATISTICS:\n")
        f.write("-" * 30 + "\n")
        f.write(f"1. Unique biological cells: {unique_cells_count}\n")
        f.write(f"2. Unique cell-cell contact pairs: {unique_pairs_count:,}\n")
        f.write(f"3. Total data points (all embryos): {len(df):,}\n")
        f.write(f"4. Unique time-contact pairs: {len(unique_pairs):,}\n\n")
        
        f.write("REPRODUCIBILITY METRICS:\n")
        f.write("-" * 30 + "\n")
        f.write(f"5. Average correlation coefficient: {avg_correlation:.4f} ± {std_correlation:.4f}\n")
        f.write(f"6. R-squared (goodness of fit): {r_squared:.4f}\n")
        f.write(f"7. Mean variation coefficient: {mean_variation:.4f} ± {std_variation:.4f}\n")
        f.write(f"8. Median variation coefficient: {median_variation:.4f}\n\n")
        
        f.write("DATA QUALITY:\n")
        f.write("-" * 30 + "\n")
        for thresh in thresholds:
            count = (df['variation ratio'] < thresh).sum()
            percentage = count / len(df) * 100
            f.write(f"- Variation < {thresh}: {count:,}/{len(df):,} = {percentage:.1f}%\n")
        
        f.write(f"\nCELL LIST ({unique_cells_count} cells):\n")
        f.write("-" * 30 + "\n")
        for i, cell in enumerate(sorted_cells, 1):
            f.write(f"{cell}")
            if i % 8 == 0:
                f.write("\n")
            else:
                f.write(", ")
        if len(sorted_cells) % 8 != 0:
            f.write("\n")
    
    # Save cell pairs information
    with open('cell_pairs_distribution.txt', 'w') as f:
        f.write("CELL PAIR DISTRIBUTION BY TIME POINTS\n")
        f.write("="*50 + "\n\n")
        
        # Sort pairs by number of time points
        sorted_pairs = sorted(cell_pair_dict.items(), key=lambda x: len(x[1]), reverse=True)
        
        for i, (pair, times) in enumerate(sorted_pairs[:100], 1):
            f.write(f"{i:3d}. {pair[0]}-{pair[1]}: {len(times)} time points\n")
            if i % 20 == 0:
                f.write("\n")
        
        if len(sorted_pairs) > 100:
            f.write(f"\n... and {len(sorted_pairs)-100} more pairs\n")
    
    print(f"   - Results saved to: exact_quantification_results.txt")
    print(f"   - Pair distribution saved to: cell_pairs_distribution.txt")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    
    return results

def main():
    """
    Main execution function
    """
    # Check if data file exists
    csv_file = 'expression_record_fig6e_simple.csv'
    
    if not os.path.exists(csv_file):
        print(f"ERROR: Data file '{csv_file}' not found!")
        print("Please run the original analysis script first.")
        return
    
    # Run calculation
    results = calculate_exact_metrics(csv_file)
    
    if results:
        print("\nKEY RESULTS FOR MANUSCRIPT:")
        print("-" * 40)
        print(f"• Unique cells: {results['unique_cells']}")
        print(f"• Unique cell-cell pairs: {results['unique_cell_pairs']:,}")
        print(f"• Correlation coefficient: {results['avg_correlation']:.3f}")
        print(f"• R² (goodness of fit): {results['r_squared']:.3f}")
        print(f"• High-quality data (<20% variation): {results['high_quality_percentage']:.1f}%")
        print("=" * 70)

if __name__ == "__main__":
    main()