import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

def KS_test(df, output_name):
    results_list = []
    for (app, mode), group_data in df.groupby(['application', 'mode']):
        data = group_data['time'].dropna()
        if len(data) > 2:
            # Estimate parameters
            mu, std = data.mean(), data.std()
            
            # Perform KS test against a normal distribution with sample mu and std
            ks_stat, p_val = stats.kstest(data, 'norm', args=(mu, std))

            if std > 0:
                ks_stat, p_val = stats.kstest(data, 'norm', args=(mu, std))
            else:
                ks_stat, p_val = np.nan, np.nan

            results_list.append({
                'Use Case': app.capitalize(),
                'Mode': mode,
                'KS Statistic': round(ks_stat, 4),
                'p-value': round(p_val, 4),
                'Normal (p > 0.05)': p_val > 0.05 if not np.isnan(p_val) else "N/A"
            })

    
    # Create the summary DataFrame
    normality_results_df = pd.DataFrame(results_list)
    # Save to CSV
    normality_results_df.to_csv(f'output/{output_name}.csv', index=False)

    return normality_results_df

def run_two_way_anova(df, measure_name):
    print(f"\n--- Two-Way ANOVA for {measure_name} ---")
    
    # Ensure column names have no spaces for the formula
    df_anova = df.copy()
    df_anova.columns = [c.replace(' ', '_') for c in df_anova.columns]
    
    # Fit the model: time ~ application * mode (includes interaction)
    model = ols('time ~ C(application) * C(mode)', data=df_anova).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    
    print(anova_table)
    return anova_table

def get_anova_results(df, metric_name):
    anova_table = run_two_way_anova(df, metric_name)
    
    # Format the table for CSV export
    anova_table = anova_table.reset_index()
    anova_table.insert(0, 'Metric', metric_name)
    anova_table.rename(columns={'index': 'Source', 'PR(>F)': 'p-value'}, inplace=True)
    print(anova_table)
    return anova_table


# --- 1. CONFIGURATION (Larger Fonts & Consistent Palette) ---
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.size": 12,
#     "axes.titlesize": 14,
#     "axes.labelsize": 12,
#     "xtick.labelsize": 11,
#     "ytick.labelsize": 11,
#     "legend.fontsize": 11,
#     "figure.dpi": 300
# })

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.dpi": 300,
    "figure.figsize": (10, 6) # Uniform dimension
})

def save_elsevier_figure(fig, filename):
    # Standard single-column width is 3.54 inches (90mm)
    # Height of 2.8 inches provides a professional aspect ratio
    fig.set_size_inches(3.54, 2.8) 
    fig.tight_layout()
    fig.savefig(filename, format='pdf', bbox_inches='tight', dpi=300)
    print(f"Saved uniform figure to {filename}")

# Define a consistent color palette
custom_palette = {"Manual": "#ff7f0e", "Robot-Assisted": "#1f77b4"} # Blue and Orange

# Load the files
car_assemb = pd.read_csv('input/car_assembly_data.csv')
lego_assemb = pd.read_csv('input/lego_assembly_data.csv')
manual = pd.read_csv('input/manual_assembly.csv')
car_eval = pd.read_csv('input/car_eval_data.csv')
lego_eval = pd.read_csv('input/lego_eval_data.csv')

# Pre-processing: Ensure consistency
car_eval['use_case'] = 'car'
lego_eval['use_case'] = 'lego'

# Handle boolean values for accuracy metrics (some might be boolean strings or bools)
# metrics to convert
bool_metrics = ['topological_validity', 'completeness', 'is_valid_next_step', 'instruction_grounded']

def clean_metrics(df):
    for col in bool_metrics:
        if col in df.columns:
            df[col] = df[col].map({'True': 1, 'False': 0, True: 1, False: 0})
    return df

car_eval = clean_metrics(car_eval)
lego_eval = clean_metrics(lego_eval)


# Inspecting car robot data
print("--- Car Robot Data ---")
print(car_assemb.head())
print(car_assemb.info())
print("Unique Agents in Car Robot:", car_assemb['agent'].unique())

# Inspecting LEGO robot data
print("--- LEGO Robot Data ---")
print(lego_assemb.head())
print(lego_assemb.info())
print("Unique Agents in LEGO Robot:", lego_assemb['agent'].unique())

# Inspecting manual data
print("\n--- Manual Data ---")
print(manual.head())
print(manual.info())


# Look at one specific run of the car robot data to understand the structure
print("Car Robot Run (ID 10, Test 3):")
print(car_assemb[(car_assemb['id'] == 10) & (car_assemb['test'] == 3)])


# Calculate total time for each robot-assisted run
car_assemb_runs = car_assemb.groupby(['id', 'test']).agg({'time': 'sum'}).reset_index()
car_assemb_runs['application'] = 'car'
car_assemb_runs['mode'] = 'Robot-Assisted'

lego_assemb_runs = lego_assemb.groupby(['id', 'test']).agg({'time': 'sum'}).reset_index()
lego_assemb_runs['application'] = 'lego'
lego_assemb_runs['mode'] = 'Robot-Assisted'

# Prepare manual data
manual_clean = manual.dropna(subset=['time']).copy()
manual_clean['mode'] = 'Manual'

# Combine for comparison
robot_all = pd.concat([car_assemb_runs, lego_assemb_runs])
comparison_df = pd.concat([robot_all[['application', 'mode', 'time']], 
                           manual_clean[['application', 'mode', 'time']]])

# Define a helper function for the 95% Confidence Interval string
def get_ci95(data):
    n = len(data)
    if n < 2:
        return "N/A"
    # mean = np.mean(data)
    # sem = stats.sem(data) # Standard error of the mean
    # # Calculate margin of error using t-distribution
    # h = sem * stats.t.ppf((1 + 0.95) / 2, n - 1)
    # return f"[{mean - h:.2f}, {mean + h:.2f}]"
    
    # Built-in way
    low, high = stats.t.interval(0.95, n-1, loc=np.mean(data), scale=stats.sem(data))
    return f"[{low:.2f}, {high:.2f}]"

# Calculate statistics
stats_assembly = comparison_df.groupby(['application', 'mode'])['time'].agg([
    ('mean', 'mean'),
    ('std', 'std'),
    ('count', 'count'),
    ('95th_percentile', lambda x: np.percentile(x, 95)),
    ('95%_CI', get_ci95)
]).reset_index()
print("--- Assembly Time Statistics (Seconds) ---")
print(stats_assembly)
# Save the statistics to a CSV for the user
stats_assembly.to_csv('output/assembly_stats_summary.csv', index=False)

print("\n--- Normality Test: Total Assembly Time (KS Test) ---")
total_time_ks = KS_test(comparison_df, 'total_time_ks')
print(total_time_ks)
anova_total = get_anova_results(comparison_df, "Total Assembly Time")

# --- PLOT 1: BAR CHART ---
plt.figure(figsize=(9, 6))
sns.barplot(data=comparison_df, x='application', y='time', hue='mode', 
            palette=custom_palette, capsize=.1, errorbar='sd')
plt.title('Mean Assembly Time Comparison')
plt.ylabel('Time (seconds)', fontweight='bold')
plt.xlabel('Application', fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('output/assembly_bar.pdf')

# --- PLOT 2: DISTRIBUTION (BOX + STRIP) ---

# plt.clf()
# plt.figure(figsize=(9, 6))

# # Use showfliers=False to hide the redundant empty circles, 
# # so all points (including outliers) are shown only once as solid dots.
# sns.boxplot(data=comparison_df, x='application', y='time', hue='mode', 
#             palette=custom_palette, showfliers=False) # <--- Removed empty circles

# # Stripplot on the FULL data (no manual filtering)
# sns.stripplot(data=comparison_df, x='application', y='time', hue='mode', 
#               dodge=True, marker='o', alpha=0.6, palette=custom_palette, 
#               edgecolor='black', linewidth=0.5, legend=False)

# plt.title('Assembly Time Distribution and Trials')
# plt.ylabel('Time (seconds)', fontweight='bold')
# plt.xlabel('Application', fontweight='bold')
# plt.grid(axis='y', linestyle='--', alpha=0.3)
# plt.tight_layout()
# plt.savefig('output/assembly_dist.pdf')

use_cases = ['Car', 'Lego']
x = np.arange(len(use_cases))

plt.clf()
plt.figure(figsize=(8, 6))

# Boxplot for the main distribution
sns.boxplot(data=comparison_df, x='application', y='time', hue='mode', 
            palette=custom_palette, showfliers=False, width=0.6)

# Stripplot for individual trials
sns.stripplot(data=comparison_df, x='application', y='time', hue='mode', 
              dodge=True, marker='o', alpha=0.5, palette=custom_palette, 
              edgecolor='black', linewidth=0.7, size=6, legend=False)

plt.title('Total Assembly Time Distribution')
plt.ylabel('Time ($s$)')
plt.xlabel('Use Case')
plt.xticks(x, use_cases)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.legend(title="Mode", loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('output/assembly_dist.pdf')



# Agents of interest
main_agents = ['Recognition', 'Prediction', 'Robot', 'Human', 'HRC']

# Calculate means per component and agent
comp_agent_means = car_assemb[car_assemb['agent'].isin(main_agents)].groupby(['component', 'agent'])['time'].mean().unstack(fill_value=0)

# Sort components 1 to 9
components = sorted([int(c) for c in comp_agent_means.index.unique()])
comp_agent_means = comp_agent_means.loc[[float(c) for c in components]]

# Reorder columns to match logical assembly sequence
sequence = ['Recognition', 'Prediction', 'Robot', 'Human', 'HRC']
comp_agent_means = comp_agent_means[sequence]

# Prepare Plot
# fig, ax = plt.subplots(figsize=(12, 8))

# x = np.arange(len(components))
# width = 0.65
# bottoms = np.zeros(len(components))

# colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# for i, agent in enumerate(sequence):
#     durations = comp_agent_means[agent].values
#     bars = ax.bar(x, durations, width, bottom=bottoms, label=agent, color=colors[i], edgecolor='black', alpha=0.9)
    
#     # Add text labels inside bars
#     for j, rect in enumerate(bars):
#         height = rect.get_height()
#         # Always label Recognition and Prediction
#         if agent in ['Recognition', 'Prediction']:
#             # For very small segments, we might need to adjust text position or size
#             ax.text(rect.get_x() + rect.get_width()/2., bottoms[j] + height/2.,
#                     f'{height:.1f}s', ha='center', va='center', color='white', 
#                     fontweight='bold', fontsize=7)
#         # Label others if significant
#         elif height > 5:
#             ax.text(rect.get_x() + rect.get_width()/2., bottoms[j] + height/2.,
#                     f'{height:.1f}s', ha='center', va='center', color='white', 
#                     fontweight='bold', fontsize=8)
    
#     bottoms += durations

# # Set x-axis labels to just '1', '2', ..., '9'
# ax.set_xticks(x)
# ax.set_xticklabels([str(int(c)) for c in components])

# ax.set_ylabel('Average Duration ($s$)')
# ax.set_xlabel('Component ID')
# # ax.set_title('Temporal Assembly Breakdown: Agent & Component Analysis')

# # Add total time labels on top
# for j in range(len(components)):
#     ax.text(j, bottoms[j] + 0.5, f'{bottoms[j]:.1f}s', ha='center', fontweight='bold', fontsize=9)

# ax.legend(title="Agents", loc='upper left', bbox_to_anchor=(1, 1))
# ax.grid(axis='y', linestyle='--', alpha=0.5)

# plt.tight_layout()
# plt.savefig('output/car_cylindrical_gantt_final.pdf')

# --- PLOT: CAR COMPONENT BREAKDOWN (Standardized) ---
plt.clf()
fig, ax = plt.subplots(figsize=(8, 8))

x = np.arange(len(components))
width = 0.65

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bottoms = np.zeros(len(components))

for i, agent in enumerate(sequence):
    durations = comp_agent_means[agent].values
    bars = ax.bar(x, durations, width, bottom=bottoms, label=agent, 
                  color=colors[i], edgecolor='black', alpha=0.9)
    
    # Text labels inside bars (centered)
    for j, rect in enumerate(bars):
        height = rect.get_height()
        if height > 1: # Only label significant segments for readability
            ax.text(rect.get_x() + rect.get_width()/2., bottoms[j] + height/2.,
                    f'{height:.1f}s', ha='center', va='center', 
                    color='white', fontweight='bold', fontsize=9)
    
    bottoms += durations

# Axis formatting
ax.set_xticks(x)
ax.set_xticklabels([str(int(c)) for c in components])
ax.set_ylabel('Avg. Time ($s$)')
ax.set_xlabel('Component ID')
ax.set_title('Assembly Breakdown per Component')

# Total time labels on top of stacks
for j in range(len(components)):
    ax.text(j, bottoms[j] + 0.5, f'{bottoms[j]:.1f}s', 
            ha='center', fontweight='bold', fontsize=11, color='black')

# Unified Legend
# ax.legend(title="Agents", loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout(rect=[0, 0, 1, 1]) # Leave space for the legend on the right
plt.savefig('output/car_cylindrical_gantt_final.pdf')


# Agents of interest
main_agents = ['Recognition', 'Prediction', 'Robot', 'Human']

# Calculate means per component and agent
comp_agent_means = lego_assemb[lego_assemb['agent'].isin(main_agents)].groupby(['component', 'agent'])['time'].mean().unstack(fill_value=0)

# Sort components 1 to 9
components = sorted([int(c) for c in comp_agent_means.index.unique()])
comp_agent_means = comp_agent_means.loc[[float(c) for c in components]]

# Reorder columns to match logical assembly sequence
sequence = ['Recognition', 'Prediction', 'Robot', 'Human']
comp_agent_means = comp_agent_means[sequence]

# --- PLOT: LEGO COMPONENT BREAKDOWN (Standardized) ---
fig, ax = plt.subplots(figsize=(16, 8))

x = np.arange(len(components))
width = 0.65
bottoms = np.zeros(len(components))

# --- LOOP AGENTI E ETICHETTE INTERNE ---
for i, agent in enumerate(sequence):
    durations = comp_agent_means[agent].values
    bars = ax.bar(x, durations, width, bottom=bottoms, label=agent, 
                  color=colors[i], edgecolor='black', alpha=0.9)
    
    # Aggiunta tempi per ogni segmento (agente)
    for j, rect in enumerate(bars):
        height = rect.get_height()
        if height > 0.5: # Evita di scrivere su segmenti quasi invisibili
            # Determina il colore del testo in base alla luminosità del segmento o usa bianco/grassetto
            ax.text(rect.get_x() + rect.get_width()/2., bottoms[j] + height/2.,
                    f'{height:.1f}s', ha='center', va='center', 
                    color='white', fontweight='bold', fontsize=9)
    
    bottoms += durations

handles, labels = ax.get_legend_handles_labels()
extra_entry = mpatches.Patch(color=colors[-1], label='CA', alpha=0.9)
handles.append(extra_entry)

# --- ETICHETTE TOTALI (Sopra le barre) ---
for j in range(len(components)):
    ax.text(j, bottoms[j] + 0.2, f'{bottoms[j]:.1f}s', 
            ha='center', va='bottom', fontweight='bold', fontsize=11, color='black')

# --- ASSE X PULITO ---
ax.set_xticks(x)
ax.set_xticklabels([str(i+1) for i in range(len(components))])
ax.set_xlabel('Assembly Step')
# ax.set_ylabel('Average Duration ($s$)', fontsize=12)
# ax.set_title('Temporal Assembly Breakdown: Agent & Component Analysis', fontsize=14, pad=20)
ax.set_title('Assembly Breakdown per Step')

# --- LEGENDA (In alto a destra) ---
# ax.legend(title="Agents", loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
ax.legend(handles=handles, title="Agents", loc='upper left', 
          bbox_to_anchor=(1.02, 1), frameon=True)

# --- TABELLA DI MAPPATURA (Sotto la legenda) ---
# Dati: Step ID e Codice LEGO
table_data = [[str(i+1), str(int(c))] for i, c in enumerate(components)]

the_table = ax.table(cellText=table_data,
                      colLabels=['Step', 'LEGO ID'],
                      loc='right',
                      cellLoc='center',
                      bbox=[1.02, 0.0, 0.22, 0.7]) # Posizionata sotto la legenda

the_table.auto_set_font_size(False)
the_table.set_fontsize(9)

# Formattazione estetica celle
for (row, col), cell in the_table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#444444')
        cell.set_text_props(color='white', weight='bold')
    else:
        cell.set_facecolor('#f9f9f9')

# --- OTTIMIZZAZIONE SPAZIO ---
# Il rect=[0, 0, 0.8, 1] assicura che il grafico occupi solo l'80% a sinistra
plt.tight_layout(rect=[0, 0, 0.8, 1])
ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.savefig('output/lego_full_detailed_report.pdf', bbox_inches='tight')

# Configuration for agents and colors
# main_agents = ['Recognition', 'Prediction', 'Robot', 'HRC', 'Human']
main_agents = {
    'Recognition': 'Recognition',
    'Prediction': 'Instruction',
    'Robot': 'Robot',
    'HRC': 'CA',
    'Human': 'Human'
}
agent_colors = {
    'Recognition': '#e8ac16', 
    'Prediction': '#ff8021', 
    'Robot': '#3182bd',   # '', '#bfbfbf'
    'Human': '#9467bd',     # ''
    'HRC': '#009E73'    # ''
}

def process_assembly_data(df, agents_list):
    # Calculate means per component/step and agent
    # Using 'component' for grouping as per the original logic
    pivot_df = df[df['agent'].isin(agents_list)].groupby(['component', 'agent'])['time'].mean().unstack(fill_value=0)
    
    # Ensure components are sorted numerically
    components = sorted([float(c) for c in pivot_df.index.unique()])
    pivot_df = pivot_df.loc[components]
    
    # Ensure all agents are present in columns in the specific sequence
    for agent in agents_list:
        if agent not in pivot_df.columns:
            pivot_df[agent] = 0.0
            
    return pivot_df[agents_list], [int(c) for c in components]

# Process both datasets
car_data, car_steps = process_assembly_data(car_assemb, list(main_agents.keys()))
lego_data, lego_steps = process_assembly_data(lego_assemb, list(main_agents.keys()))

# Plotting
# plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=False)

def plot_stacked_bars(ax, data_df, step_labels, title):
    x = np.arange(len(step_labels))
    width = 0.7
    bottoms = np.zeros(len(step_labels))
    
    for agent in main_agents:
        durations = data_df[agent].values

        if agent == 'HRC':
            # Bar with purple face and blue diagonal hatching
            ax.bar(x, durations, width, bottom=bottoms, label=main_agents[agent], 
                   color=agent_colors['Human'], hatch='////', edgecolor=agent_colors['Robot'], 
                   alpha=0.9, linewidth=1.5)
        else:
            ax.bar(x, durations, width, bottom=bottoms, label=main_agents[agent], 
                   color=agent_colors[agent], edgecolor='black', alpha=0.9, linewidth=0.5)
        
        # Add internal labels for significant durations
        for j, val in enumerate(durations):
            if val > 1.2:  # Threshold to avoid clutter
                ax.text(j, bottoms[j] + val/2, f'{val:.1f}s', 
                        ha='center', va='center', color='white', 
                        fontweight='bold', fontsize=8)
        bottoms += durations
        
    # Add total labels on top
    for j, total in enumerate(bottoms):
        ax.text(j, total + 0.2, f'{total:.1f}s', 
                ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax.set_title(title, fontweight='bold', pad=15)
    ax.set_ylabel('Avg. Time ($s$)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_ylim(0, max(bottoms) * 1.15)

# Execute plots
plot_stacked_bars(ax1, car_data, car_steps, "Car Assembly (a)")
plot_stacked_bars(ax2, lego_data, range(1, len(lego_steps) + 1), "LEGO Assembly (b)")

# ax2.set_xlabel('Assembly Step / Component ID', fontweight='bold')

# Unified horizontal legend at the bottom
handles, labels = ax1.get_legend_handles_labels()
new_handles = []
# new_labels = []

for h, l in zip(handles, labels):
    if l == 'CA':
        # new_labels.append('CA')
        # Create a custom proxy for the hatched bar in the legend
        new_handles.append(plt.Rectangle((0,0),1,1, facecolor=agent_colors['Human'], 
                                         hatch='////', edgecolor=agent_colors['Robot']))
    else:
        # new_labels.append(l)
        new_handles.append(h)

fig.legend(new_handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.02), 
           frameon=True, title="Agents")

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig('output/unified_assembly_breakdown.pdf', dpi=300, bbox_inches='tight')



# plt.clf()
# fig, ax = plt.subplots(figsize=(14, 8))

# x = np.arange(len(components))
# width = 0.65
# bottoms = np.zeros(len(components))
# # colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


# # (Plotting logic for bars remains consistent with your script)
# for i, agent in enumerate(sequence):
#     durations = comp_agent_means[agent].values
#     ax.bar(x, durations, width, bottom=bottoms, label=agent, 
#            color=colors[i], edgecolor='black', alpha=0.9)
#     bottoms += durations

# handles, labels = ax.get_legend_handles_labels()
# extra_entry = mpatches.Patch(color=colors[-1], label='CA', alpha=0.6)
# handles.append(extra_entry)

# # Axis formatting
# ax.set_xticks(x)
# ax.set_xticklabels([str(i+1) for i in range(len(components))])
# ax.set_xlabel('Assembly Step')
# # ax.set_ylabel('Average Duration ($s$)')
# ax.set_title('Assembly Breakdown per Step')

# # Total time labels on top
# for j in range(len(components)):
#     ax.text(j, bottoms[j] + 0.5, f'{bottoms[j]:.1f}s', 
#             ha='center', va='bottom', fontweight='bold', fontsize=11)

# # Legend and Table positioning
# # ax.legend(title="Agents", loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
# ax.legend(handles=handles, title="Agents", loc='upper left', 
#           bbox_to_anchor=(1.02, 1), frameon=True)

# # Mapping Table
# table_data = [[str(i+1), str(int(c))] for i, c in enumerate(components)]
# the_table = ax.table(cellText=table_data, colLabels=['Step', 'ID'],
#                      loc='right', cellLoc='center', bbox=[1.02, 0.0, 0.18, 0.7])

# the_table.auto_set_font_size(False)
# the_table.set_fontsize(10)

# # Style the table header
# for (row, col), cell in the_table.get_celld().items():
#     if row == 0:
#         cell.set_facecolor('#444444')
#         cell.set_text_props(color='white', weight='bold')

# ax.grid(axis='y', linestyle='--', alpha=0.4)
# plt.tight_layout(rect=[0, 0, 0.85, 1]) # Unified rect with the Car plot
# plt.savefig('output/lego_full_detailed_report.pdf', bbox_inches='tight')

# plt.show()

# Generate the smaller bar charts as well for completeness
# plt.clf()
# scene_avg = car_assemb[car_assemb['agent'] == 'Scene']['time'].mean()
# task_avg = car_assemb[car_assemb['agent'] == 'Task']['time'].mean()
# plt.figure(figsize=(5, 4))
# plt.bar(['Scene', 'Task'], [scene_avg, task_avg], color=['#440154', '#3b528b'])
# for i, v in enumerate([scene_avg, task_avg]):
#     plt.text(i, v + 0.1, f"{v:.2f}s", ha='center', fontweight='bold')
# plt.title('Avg. Initial Setup Times')
# plt.ylabel('Time (s)')
# plt.tight_layout()
# plt.savefig('output/car_setup_avgs.pdf')

car_chekcer_eval = pd.read_csv('input/car_checker_eval_data.csv')
lego_chekcer_eval = pd.read_csv('input/lego_checker_eval_data.csv')

plt.clf()
car_data = [car_eval[car_eval['agent'] == 'Scene']['latency (s)'].mean(),
            car_eval[car_eval['agent'] == 'Task']['latency (s)'].mean(),
            car_assemb[car_assemb['agent'] == 'Recognition']['time'].mean(), 
            car_assemb[car_assemb['agent'] == 'Prediction']['time'].mean(),
            car_chekcer_eval[car_chekcer_eval['agent'] == 'Checker']['latency (s)'].mean()]

# Dati per il caso Lego
lego_data = [lego_eval[lego_eval['agent'] == 'Scene']['latency (s)'].mean(),
             lego_eval[lego_eval['agent'] == 'Task']['latency (s)'].mean(),
             lego_assemb[lego_assemb['agent'] == 'Recognition']['time'].mean(), 
             lego_assemb[lego_assemb['agent'] == 'Prediction']['time'].mean(),
             lego_chekcer_eval[lego_chekcer_eval['agent'] == 'Checker']['latency (s)'].mean()]

use_cases = ['Car', 'LEGO']
x = np.arange(len(use_cases))  # Posizioni per Car e Lego
width = 0.35  # Larghezza delle barre
width = 0.15

plt.figure(figsize=(8, 6))

# Creazione delle barre: una serie per Recognition, una per Prediction
rects1 = plt.bar(x - 1.5*width, [car_data[0], lego_data[0]], width, label='Component', color='#4fadf3')
rects2 = plt.bar(x - 0.5*width, [car_data[1], lego_data[1]], width, label='Instruction', color='#5dceaf')
rects3 = plt.bar(x + 0.5*width, [car_data[2], lego_data[2]], width, label='Recognition', color='#e8ac16')
rects4 = plt.bar(x + 1.5*width, [car_data[3], lego_data[3]], width, label='Generation', color='#ff8021')
rects5 = plt.bar(x + 2.5*width, [car_data[4], lego_data[4]], width, label='Validation', color='#f36047')

# Funzione per aggiungere i valori sopra le barre
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        plt.text(rect.get_x() + rect.get_width()/2., height + 0.05,
                f'{height:.2f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)
autolabel(rects4)
autolabel(rects5)

# Formattazione
plt.title('AI Agents: Average Latency Comparison')
plt.ylabel('Avg. Time ($s$)')
plt.xlabel('Use Case') # X-label richiesta
plt.xticks(x, use_cases)        # Nomi dei casi d'uso sull'asse X
plt.legend(title="AI Agents")   # Legenda richiesta
plt.grid(axis='y', linestyle='--', alpha=0.6)

# Add extra space at the top for labels
max_val = max(max(car_data), max(lego_data))
plt.ylim(0, max_val * 1.1)
plt.tight_layout()

plt.savefig('output/comparison_ai_avgs.pdf')
# plt.show()

# plt.figure(figsize=(5, 4))
# plt.bar(['Recognition', 'Prediction'], [rec_avg, pred_avg], color=['#21918c', '#5ec962'])
# for i, v in enumerate([rec_avg, pred_avg]):
#     plt.text(i, v + 0.05, f"{v:.2f}s", ha='center', fontweight='bold')
# plt.title('Avg. Component Times')
# plt.ylabel('Time (s)')
# plt.tight_layout()
# plt.savefig('output/car_ai_avgs.pdf')

# --- 1. Robot-Assisted: Human Effort (Human + HRC) ---
# Filter for human-involved agents
car_human_effort = car_assemb[car_assemb['agent'].isin(['Human', 'HRC'])].copy()
car_human_effort_runs = car_human_effort.groupby(['id', 'test'])['time'].sum().reset_index()
car_human_effort_runs['application'] = 'car'
car_human_effort_runs['mode'] = 'Robot-Assisted'

lego_human_effort = lego_assemb[lego_assemb['agent'].isin(['Human', 'HRC'])].copy()
lego_human_effort_runs = lego_human_effort.groupby(['id', 'test'])['time'].sum().reset_index()
lego_human_effort_runs['application'] = 'lego'
lego_human_effort_runs['mode'] = 'Robot-Assisted'

robot_human_all = pd.concat([car_human_effort_runs, lego_human_effort_runs])

# --- 2. Manual: Total Effort (is all human) ---
manual_clean = manual.dropna(subset=['time']).copy()
manual_clean['mode'] = 'Manual'
manual_effort = manual_clean[['application', 'mode', 'time']]

# --- 3. Combine ---
comparison_effort_df = pd.concat([
    robot_human_all[['application', 'mode', 'time']],
    manual_effort
])

# --- 4. Statistics ---
stat_effort = comparison_effort_df.groupby(['application', 'mode'])['time'].agg([
    ('mean', 'mean'),
    ('std', 'std'),
    ('count', 'count'),
    ('95th_percentile', lambda x: np.percentile(x, 95)),
    ('95%_CI', get_ci95)
]).reset_index()
print("Human Effort Statistics:")
print(stat_effort)
# Save the statistics to a CSV for the user
stat_effort.to_csv('output/assembly_human_effort_stats_summary.csv', index=False)

print("\n--- Normality Test: Human Effort Time (KS Test) ---")
effort_time_ks = KS_test(comparison_effort_df, 'effort_time_ks')
print(effort_time_ks)
anova_effort = get_anova_results(comparison_effort_df, "Human Effort Time")

anova_summary = pd.concat([anova_total, anova_effort], ignore_index=True)
# anova_summary = anova_summary.round(4)
anova_summary.to_csv('output/anova_significance_results.csv', index=False)
print("\n--- ANOVA Significance Results ---")
print(anova_summary)
print("\n[SUCCESS] Results saved to 'anova_significance_results.csv'")

# Plot 1: Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=comparison_effort_df, x='application', y='time', hue='mode', 
            palette=custom_palette, capsize=.1, errorbar='sd')
plt.title('Average Human Effort Time (Manual vs. Robot-Assisted)')
plt.ylabel('Human Working Time ($s$)', fontweight='bold')
plt.xlabel('Application', fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('output/human_effort_comparison_bar.pdf')

# Plot 2: Boxplot + Stripplot

# plt.clf()
# plt.figure(figsize=(10, 6))
# sns.boxplot(data=comparison_effort_df, x='application', y='time', hue='mode', 
#             palette=custom_palette, showfliers=False)
# sns.stripplot(data=comparison_effort_df, x='application', y='time', hue='mode', 
#               dodge=True, marker='o', alpha=0.5, palette=custom_palette, 
#               edgecolor='black', linewidth=0.5, legend=False)

# plt.title('Distribution of Human Effort (Active Time)')
# plt.ylabel('Human Working Time ($s$)', fontweight='bold')
# plt.xlabel('Application', fontweight='bold')
# plt.grid(axis='y', linestyle='--', alpha=0.3)
# plt.tight_layout()
# plt.savefig('output/human_effort_comparison_dist.pdf')

plt.clf()
plt.figure(figsize=(8, 6))

# Boxplot for the main distribution
sns.boxplot(data=comparison_effort_df, x='application', y='time', hue='mode', 
            palette=custom_palette, showfliers=False, width=0.6)

# Stripplot for individual trials
sns.stripplot(data=comparison_effort_df, x='application', y='time', hue='mode', 
              dodge=True, marker='o', alpha=0.5, palette=custom_palette, 
              edgecolor='black', linewidth=0.7, size=6, legend=False)

plt.title('Active Assembly Time Distribution (Human Effort)')
# plt.ylabel('Time ($s$)')
plt.ylabel('')
plt.xlabel('Use Case')
plt.xticks(x, use_cases)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.legend(title="Mode", loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('output/human_effort_comparison_dist.pdf')


# --- 1. Combine Dataframes ---
comparison_total_df = comparison_df
comparison_total_df['Metric'] = 'Total Assembly (a)'
comparison_effort_df['Metric'] = 'Human Effort (b)'

combined_df = pd.concat([comparison_total_df, comparison_effort_df])
combined_df['application'] = combined_df['application'].str.capitalize()

# --- 2. Create Faceted Plot ---
# We use sharey=False because Total Time and Human Effort have different scales
g = sns.FacetGrid(combined_df, col="Metric", height=5, aspect=0.8, sharey=True)

# Add Boxplot
g.map_dataframe(sns.boxplot, x='application', y='time', hue='mode', 
                palette=custom_palette, showfliers=False, width=0.6)
# g.map(lambda **kwargs: plt.grid(axis='y', linestyle='--', alpha=0.4))

# Add Stripplot for trial distribution
g.map_dataframe(sns.stripplot, x='application', y='time', hue='mode', 
                dodge=True, marker='o', alpha=0.5, palette=custom_palette, 
                edgecolor='black', linewidth=0.7, size=5)

# Add Grid
g.map(lambda **kwargs: plt.grid(axis='y', linestyle='--', alpha=0.4))

# --- 3. Custom Legend with Opaque Points ---
# Extract handles and labels from the second facet
handles, labels = g.axes[0][1].get_legend_handles_labels()

# Force alpha to 1.0 for legend items
for h in handles:
    h.set_alpha(1.0)

    

# Create the legend on the second facet's axis
# We slice handles[2:] because the first two are usually the box patches
# g.axes[0][1].legend(handles=handles[2:], labels=labels[2:], 
#                     title="Mode", loc='upper right', frameon=True)
# g.axes[0][1].legend(handles=handles[2:], labels=labels[2:], 
#                     title="Mode", 
#                     loc='upper right', 
#                     bbox_to_anchor=(1.0, 0.95), 
#                     handlelength=1.0,    # Shrinks the empty space on the left
#                     handletextpad=0.2,   # Shrinks space between point and text
#                     borderpad=0.4,       # Shrinks overall box size
#                     borderaxespad=0,     # Snaps to the plot edge
#                     frameon=True)

g.axes[0][1].legend(handles=handles[2:], labels=labels[2:], 
                    title="Mode", 
                    loc='upper right',
                    bbox_to_anchor=(0.99, 0.95), 
                    handlelength=0.8,     # Shortens the color line/point area
                    handletextpad=0.1,    # Minimizes space between point and text
                    borderpad=0.2,        # Minimizes padding between text and box edge
                    labelspacing=0.2,     # Minimizes vertical space between entries
                    columnspacing=0.5,    # Tightens horizontal space
                    borderaxespad=0.5,    # Space between the box and the plot spine
                    frameon=True)

# --- 3. Formatting ---
g.set_axis_labels("Use Case", "Time ($s$)")
g.set_titles("{col_name}")
# g.add_legend(title="Mode", loc='upper right', bbox_to_anchor=(0.98, 0.85), frameon=True)
# Iterate through each subplot to change the labels
for ax in g.axes.flat:
    # Get current labels and replace 'Lego' with 'LEGO'
    labels = [label.get_text().replace('Lego', 'LEGO') for label in ax.get_xticklabels()]
    ax.set_xticklabels(labels)

    # --- ADD THIS TO CREATE THE BOX ---
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor('black')

plt.tight_layout()
plt.savefig('output/unified_performance_dist.pdf')


print("All plots generated.")

def get_stats_t(vals):
    """Calculates Mean, 95% CI (Student's t), Std Dev, and P95."""
    if len(vals) == 0:
        return None
    mean = vals.mean()
    std = vals.std()
    n = len(vals)
    sem = stats.sem(vals) if n > 1 else 0
    if n > 1 and sem > 0:
        low, high = stats.t.interval(0.95, n-1, loc=mean, scale=sem)
        ci_half = (high - low) / 2
    else:
        ci_half = 0
    p95 = np.percentile(vals, 95)
    return {'mean': mean, 'std': std, 'ci_half': ci_half, 'p95': p95, 'n': n}

# 1. Load Datasets
car_eval = pd.read_csv('input/car_eval_data.csv')
lego_eval = pd.read_csv('input/lego_eval_data.csv')
car_assemb = pd.read_csv('input/car_assembly_data.csv')
lego_assemb = pd.read_csv('input/lego_assembly_data.csv')
manual_df = pd.read_csv('input/manual_assembly.csv')

car_chekcer_eval = pd.read_csv('input/car_checker_eval_data.csv')
lego_chekcer_eval = pd.read_csv('input/lego_checker_eval_data.csv')

# 2. Setup metric structure
agents_metrics = {
    'Scene': ['Time (s)', 'id_precision', 'quantity_accuracy', 'names_accuracy'],
    'Task': ['Time (s)', 'completeness', 'similarity_score', 'topological_validity'],
    'Recognition': ['Time (s)', 'precision', 'recall', 'f1_score'],
    'Prediction': ['Time (s)', 'is_valid_next_step', 'instruction_grounded'],
    'Checker': ['Time (s)', 'is_correct_identified', 'is_correct_position', 'is_correct_orientation', 'is_valid_state', 'instruction_grounded'],
    'Robot': ['Time (s)'],
    'Human': ['Time (s)'],
    'HRC': ['Time (s)']
}

display_names = {
    'Time (s)': 'Time (s)',
    'id_precision': 'ID Precision',
    'quantity_accuracy': 'Qty Accuracy',
    'names_accuracy': 'Names Accuracy',
    'completeness': 'Completeness',
    'similarity_score': 'Similarity Score',
    'topological_validity': 'Topological Val',
    'precision': 'Precision',
    'recall': 'Recall',
    'f1_score': 'F1 Score',
    'is_valid_next_step': 'Next Step Valid',
    'instruction_grounded': 'Instr Grounded',
    'is_correct_identified': 'Identification', 
    'is_correct_position': 'Position', 
    'is_correct_orientation': 'Orientation', 
    'is_valid_state': 'State Validation'
}

# 3. Compute Stats
results_list = []
use_cases = [('Car', car_eval, car_assemb, car_chekcer_eval), ('Lego', lego_eval, lego_assemb, lego_chekcer_eval)]

for uc_label, eval_df, assemb_df, checker_df in use_cases:
    # Collaborative Agents
    for agent, metrics in agents_metrics.items():
        for metric in metrics:
            if metric == 'Time (s)':
                # Latency for LLM agents, interaction time for Physical agents
                if agent in ['Scene', 'Task']:
                    vals = eval_df[eval_df['agent'] == agent]['latency (s)'].dropna()
                elif agent in ['Checker']:
                    vals = checker_df[checker_df['agent'] == agent]['latency (s)'].dropna()
                else:
                    vals = assemb_df[assemb_df['agent'] == agent]['time'].dropna()
                    
                print("\n--- Normality Testing (Kolmogorov-Smirnov Test) ---")
                if len(vals) > 3: # Shapiro-Wilk and KS need at least a few points
                    # 1. Estimate distribution parameters from the data
                    mu, std = vals.mean(), vals.std(ddof=1)
                    
                    # Use a tiny amount of noise if all values are identical to avoid KS errors
                    if std > 0:
                        ks_stat, p_val = stats.kstest(vals, 'norm', args=(mu, std))
                        if p_val < 0.05:
                            print(f"[!] {uc_label} {agent} Time is NON-NORMAL (p={p_val:.4f})")
                        else:
                            print(f"[OK] {uc_label} {agent} Time is Normal (p={p_val:.4f})")

            else:
                # Convert True/False to 1.0/0.0
                if agent in ['Checker']:
                    raw_vals = checker_df[checker_df['agent'] == agent][metric].dropna()
                else:
                    raw_vals = eval_df[eval_df['agent'] == agent][metric].dropna()
                vals = raw_vals.map(lambda x: 1.0 if x is True else (0.0 if x is False else float(x)))
            
            s = get_stats_t(vals)
            if s:
                results_list.append({'Use Case': uc_label, 'Agent': agent, 'Metric': metric, **s})

df_results = pd.DataFrame(results_list).drop_duplicates(subset=['Use Case', 'Agent', 'Metric'])
df_results.to_csv('output/final_statistical_results.csv', index=False)
print(df_results)

results = []
# Generate LaTeX Table
latex_rows = []
for agent in ['Scene', 'Task', 'Recognition', 'Prediction', 'Robot', 'Human', 'HRC', 'Checker']:
    agent_rows = df_results[df_results['Agent'] == agent]
    if agent_rows.empty: continue
    
    ordered_metrics = [m for m in agents_metrics[agent] if not agent_rows[agent_rows['Metric'] == m].empty]
    
    for i, m in enumerate(ordered_metrics):
        m_disp = display_names.get(m, m)
        row_str = f"\\textbf{{{agent if i == 0 else ''}}} & {m_disp}"
        
        for uc in ['Car', 'Lego']:
            entry = agent_rows[(agent_rows['Use Case'] == uc) & (agent_rows['Metric'] == m)]
            if not entry.empty:
                e = entry.iloc[0]
                mean_v, ci_v, std_v, p95_v = e['mean'], e['ci_half'], e['std'], e['p95']
                
                # Accuracy capping
                if m != 'Time (s)':
                    low = max(0, mean_v - ci_v)
                    high = min(1.0, mean_v + ci_v)
                else:
                    low = max(0, mean_v - ci_v)
                    high = mean_v + ci_v
                
                # Format
                mean_ci = f"{mean_v:.3f} \\scriptsize{{[{low:.3f}, {high:.3f}]}}"
                row_str += f" & {mean_ci} & {std_v:.3f} & {p95_v:.3f}"
            else:
                row_str += " & - & - & -"
        
        row_str += " \\\\"
        latex_rows.append(row_str)
    
    latex_rows.append(r"\midrule")

if latex_rows: latex_rows.pop()

latex_template = r"""\begin{table}[ht]
\centering
\caption{Statistical comparison of Agent metrics across the assembly tasks (Car vs Lego). Confidence intervals are calculated using the Student's t-distribution.}
\label{tab:agent_stats_latex}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{ll ccc ccc}
\toprule
& & \multicolumn{3}{c}{\textbf{Car Use Case}} & \multicolumn{3}{c}{\textbf{Lego Use Case}} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8}
\textbf{Agent} & \textbf{Metric} & \textbf{$\mu$ [95\% CI]} & $\sigma$ & \textbf{P95} & \textbf{$\mu$ [95\% CI]} & $\sigma$ & \textbf{P95} \\
\midrule
""" + "\n".join(latex_rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""

print(latex_template)

def get_stats_t(vals):
    """Calculates Mean, 95% CI (Student's t), Std Dev, and P95."""
    vals = pd.Series(vals).dropna()
    if len(vals) == 0:
        return {'mean': 0, 'std': 0, 'ci_half': 0, 'p95': 0, 'n': 0}
    mean = vals.mean()
    std = vals.std(ddof=1) if len(vals) > 1 else 0.0
    n = len(vals)
    sem = stats.sem(vals) if n > 1 else 0
    if n > 1 and sem > 0:
        low, high = stats.t.interval(0.95, n-1, loc=mean, scale=sem)
        ci_half = (high - low) / 2
    else:
        ci_half = 0
    p95 = np.percentile(vals, 95)
    return {'mean': mean, 'std': std, 'ci_half': ci_half, 'p95': p95, 'n': n}

# --- Process Unified Single-Agent Data ---
car_unified_df = pd.read_csv('input/car_unified_eval_data.csv')
lego_unified_df = pd.read_csv('input/lego_unified_eval_data.csv')

# 2. Define Unified Metrics to Extract
unified_metrics = {
    'Time [$s$]': 'latency (s)',
    'Precision': 'precision',
    'Recall': 'recall',
    'F1 Score': 'f1_score',
    'Next Step Valid': 'is_valid_next_step',
    'Instr Grounded': 'instruction_grounded'
}

results = []
for uc_label, df in [('Car', car_unified_df), ('Lego', lego_unified_df)]:
    for metric_name, col in unified_metrics.items():
        if col in df.columns:
            # Convert boolean or string metrics if necessary
            raw_vals = df[col].dropna()
            vals = raw_vals.map(lambda x: 1.0 if x is True or x == 'True' else (0.0 if x is False or x == 'False' else float(x)))
            s = get_stats_t(vals)
            results.append({'Use Case': uc_label, 'Metric': metric_name, **s})

df_unified_stats = pd.DataFrame(results)
df_unified_stats.to_csv('output/unified_agent_stats_summary.csv', index=False)
print(df_unified_stats)