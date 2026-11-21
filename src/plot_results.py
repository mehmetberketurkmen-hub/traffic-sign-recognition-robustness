import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PHASE2_DIR = os.path.join(BASE_DIR, 'results', 'phase2_evaluation')

df_clean = pd.read_csv(os.path.join(PHASE2_DIR, 'clean_test_metrics.csv'))
df_corr = pd.read_csv(os.path.join(PHASE2_DIR, 'corruption_metrics.csv'))

corruptions = ['gaussian_noise', 'motion_blur', 'fog', 'brightness']
models = ['resnet18', 'mobilenet_v3_large', 'convnext_tiny']

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
axes = axes.flatten()

for ax, c_name in zip(axes, corruptions):
    for m_name in models:
        clean_acc = df_clean.loc[df_clean['Model'] == m_name, 'Clean_Accuracy'].values[0]
        sub = df_corr[(df_corr['Model'] == m_name) & (df_corr['Corruption'] == c_name)].sort_values('Severity')
        severities = [0] + sub['Severity'].tolist()
        accuracies = [clean_acc] + sub['Accuracy'].tolist()
        ax.plot(severities, accuracies, marker='o', linewidth=2, label=m_name)
    ax.set_title(c_name.replace('_', ' ').title())
    ax.set_xlabel('Severity (0 = Clean)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

plt.tight_layout()
out_path = os.path.join(PHASE2_DIR, 'performance_plots.png')
plt.savefig(out_path, dpi=300)
plt.close()
print(f"Updated plot saved to: {out_path}")