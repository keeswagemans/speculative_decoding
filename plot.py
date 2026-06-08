import os
import json
import numpy as np
import matplotlib.pyplot as plt

def generate_plots():
    # Load results
    results_path = "data/benchmark_results.json"
    if not os.path.exists(results_path):
        print(f"Error: {results_path} not found. Please run benchmark.py first.")
        return
        
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)
        
    # Calculate averages
    def get_metrics(category):
        acc_gen = np.mean([p["gen_spec_acc_rate"] for p in results[category]]) * 100
        acc_fin = np.mean([p["fin_spec_acc_rate"] for p in results[category]]) * 100
        speed_gen = np.mean([p["gen_speedup"] for p in results[category]])
        speed_fin = np.mean([p["fin_speedup"] for p in results[category]])
        return acc_gen, acc_fin, speed_gen, speed_fin

    fin_acc_gen, fin_acc_fin, fin_speed_gen, fin_speed_fin = get_metrics("financial")
    gen_acc_gen, gen_acc_fin, gen_speed_gen, gen_speed_fin = get_metrics("generic")
    
    # Setup matplotlib styling
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    categories = ['Financial Prompts', 'Generic Prompts']
    x = np.arange(len(categories))
    width = 0.35
    
    # --- 1. Token Acceptance Rate Plot ---
    gen_accs = [fin_acc_gen, gen_acc_gen]
    fin_accs = [fin_acc_fin, gen_acc_fin]
    
    rects1_1 = ax1.bar(x - width/2, gen_accs, width, label='Generic Draft (GPT-2 Pretrained)', color='#A0AEC0')
    rects1_2 = ax1.bar(x + width/2, fin_accs, width, label='Financial Draft (GPT-2 Fine-Tuned)', color='#3182CE')
    
    ax1.set_ylabel('Token Acceptance Rate (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_title('Token Acceptance Rate Comparison\n(Higher is Better)', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=11)
    ax1.set_ylim(0, 100)
    ax1.legend(frameon=True, facecolor='white', edgecolor='none', loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Add values on top of bars
    for rect in rects1_1 + rects1_2:
        height = rect.get_height()
        ax1.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 4),  # 4 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
                    
    # --- 2. Speedup Ratio Plot ---
    gen_speeds = [fin_speed_gen, gen_speed_gen]
    fin_speeds = [fin_speed_fin, gen_speed_fin]
    
    rects2_1 = ax2.bar(x - width/2, gen_speeds, width, label='Generic Draft (GPT-2 Pretrained)', color='#A0AEC0')
    rects2_2 = ax2.bar(x + width/2, fin_speeds, width, label='Financial Draft (GPT-2 Fine-Tuned)', color='#38A169')
    
    ax2.set_ylabel('End-to-End Speedup Ratio (x)', fontsize=12, fontweight='bold', labelpad=10)
    ax2.set_title('Inference Speedup Comparison\n(Higher is Better)', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=11)
    
    max_speed = max(max(gen_speeds), max(fin_speeds))
    ax2.set_ylim(0, max_speed * 1.25)
    ax2.legend(frameon=True, facecolor='white', edgecolor='none', loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    # Add baseline speedup line at y=1.0
    ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Baseline (AR)')
    
    # Add values on top of bars
    for rect in rects2_1 + rects2_2:
        height = rect.get_height()
        ax2.annotate(f'{height:.2f}x',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 4),  # 4 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
                    
    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plot_path = "plots/benchmark_comparison.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved successfully to {plot_path}")

if __name__ == "__main__":
    generate_plots()
