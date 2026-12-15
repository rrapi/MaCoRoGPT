import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
car_acc_df = pd.read_csv('input/car_eval_data.csv')
lego_acc_df = pd.read_csv('input/lego_eval_data.csv')

# Pre-processing: Ensure consistency
car_acc_df['use_case'] = 'car'
lego_acc_df['use_case'] = 'lego'

# Handle boolean values for accuracy metrics (some might be boolean strings or bools)
# metrics to convert
bool_metrics = ['topological_validity', 'completeness', 'is_valid_next_step', 'instruction_grounded']

def clean_metrics(df):
    for col in bool_metrics:
        if col in df.columns:
            df[col] = df[col].map({'True': 1, 'False': 0, True: 1, False: 0})
    return df

car_acc_df = clean_metrics(car_acc_df)
lego_acc_df = clean_metrics(lego_acc_df)

combined_df = pd.concat([car_acc_df, lego_acc_df], ignore_index=True)

# 1. LATENCY STATISTICS (Scene and Task)
latency_agents = ['Scene', 'Task']
latency_stats = combined_df[combined_df['agent'].isin(latency_agents)].groupby(['use_case', 'agent'])['latency (s)'].agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
latency_stats.to_csv('output/latency_stats.csv', index=False)
print(latency_stats)

# 2. ACCURACY STATISTICS (All agents)
# Define relevant metrics for each agent
agent_metrics_map = {
    'Scene': ['id_precision', 'quantity_accuracy', 'names_accuracy'],
    'Task': ['topological_validity', 'similarity_score', 'completeness'],
    'Recognition': ['precision', 'recall', 'f1_score'],
    'Prediction': ['is_valid_next_step', 'instruction_grounded']
}

accuracy_results = []
for use_case in ['car', 'lego']:
    for agent, metrics in agent_metrics_map.items():
        subset = combined_df[(combined_df['use_case'] == use_case) & (combined_df['agent'] == agent)]
        # trial_means = subset.groupby('id')[metrics].mean().reset_index()
        for metric in metrics:
            if metric in subset.columns:
                values = subset[metric].dropna()
                if not values.empty:
                    accuracy_results.append({
                        'use_case': use_case,
                        'agent': agent,
                        'metric': metric,
                        'mean': round(values.mean(), 4),
                        'std': round(values.std(), 4),
                        'min': round(values.min(), 4),
                        'max': round(values.max(), 4),
                        'count': len(values)
                    })

accuracy_stats = pd.DataFrame(accuracy_results)
accuracy_stats.to_csv('output/accuracy_stats.csv', index=False)
print(accuracy_stats)

# --- PLOTTING ---
plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.titlesize": 14, "figure.dpi": 300})
custom_palette = {"car": "#ff7f0e", "lego": "#1f77b4"}

# Plot 2: Accuracy Comparison (F1, Similarity, Grounded)
# Let's pick a few "representative" metrics for a combined plot
rep_metrics = [
    ('Scene', 'id_precision'),
    ('Task', 'similarity_score'),
    ('Recognition', 'f1_score'),
    ('Prediction', 'is_valid_next_step')
]

rep_data = []
for agent, metric in rep_metrics:
    subset = combined_df[combined_df['agent'] == agent][['use_case', metric]].dropna()
    subset.columns = ['use_case', 'value']
    subset['agent_metric'] = f"{agent}\n({metric})"
    rep_data.append(subset)

rep_df = pd.concat(rep_data)

plt.figure(figsize=(12, 6))
sns.barplot(data=rep_df, x='agent_metric', y='value', hue='use_case', palette=custom_palette, 
            capsize=.05, errorbar='sd')
plt.title('Accuracy Metric Comparison (Key Metrics)')
plt.ylabel('Score (0.0 - 1.0)', fontweight='bold')
plt.xlabel('Agent (Metric)', fontweight='bold')
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('output/key_accuracy_metrics.pdf')

# Generate separate plots for each agent's full metrics
for agent, metrics in agent_metrics_map.items():
    agent_data = []
    for metric in metrics:
        subset = combined_df[combined_df['agent'] == agent][['use_case', metric]].dropna()
        subset.columns = ['use_case', 'value']
        subset['metric'] = metric
        agent_data.append(subset)
    
    if agent_data:
        agent_plot_df = pd.concat(agent_data)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=agent_plot_df, x='metric', y='value', hue='use_case', palette=custom_palette, 
                    capsize=.05, errorbar='sd')
        plt.title(f'Detailed Accuracy: {agent} Agent')
        plt.ylabel('Score', fontweight='bold')
        plt.xlabel('Metric', fontweight='bold')
        plt.ylim(0, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'output/accuracy_{agent.lower()}_detailed.pdf')

print("All CSVs and PDFs generated.")