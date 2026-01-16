"""
Publication-ready figure generation for Karma Economy.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from typing import Dict, Any, List, Optional

# Use non-interactive backend for server/batch generation
matplotlib.use('Agg')

# Set publication quality defaults
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
})


class PublicationFigures:
    """Generate all publication-ready figures."""
    
    def __init__(self, results: Dict[str, Any], output_dir: str = "output/figures"):
        self.results = results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_all(self) -> List[str]:
        """Generate all figures and return paths."""
        figures = []
        
        if 'genesis' in self.results:
            figures.extend(self._generate_genesis_figures())
        
        if 'inequality' in self.results:
            figures.extend(self._generate_inequality_figures())
        
        if 'crisis' in self.results:
            figures.extend(self._generate_crisis_figures())
        
        if 'evolution' in self.results:
            figures.extend(self._generate_evolution_figures())
        
        if 'oracle' in self.results:
            figures.extend(self._generate_oracle_figures())
        
        if 'policy' in self.results:
            figures.extend(self._generate_policy_figures())
        
        return figures
    
    def _generate_genesis_figures(self) -> List[str]:
        """Generate genesis experiment figures."""
        result = self.results.get('genesis', {})
        if not result or 'timeseries' not in result:
            return []
        
        ts = result['timeseries']
        figures = []
        
        # Figure 1: Four-panel genesis evolution
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle('Emergence of Cooperation from Pure Selfishness', fontsize=14, fontweight='bold')
        
        timesteps = np.arange(len(ts['gini'])) * 100
        
        # A: Gini
        axes[0, 0].plot(timesteps, ts['gini'], 'b-', linewidth=1.5)
        axes[0, 0].axhline(y=0.4, color='r', linestyle='--', alpha=0.5, label='Warning')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Gini Coefficient')
        axes[0, 0].set_title('A. Inequality')
        axes[0, 0].legend()
        
        # B: Trust
        axes[0, 1].plot(timesteps, ts['trust'], 'g-', linewidth=1.5)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Average Trust')
        axes[0, 1].set_title('B. Trust Emergence')
        axes[0, 1].set_ylim(0, 1)
        
        # C: Transactions
        axes[1, 0].plot(timesteps, ts['transactions'], 'orange', linewidth=1.5)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Transactions')
        axes[1, 0].set_title('C. Economic Activity')
        
        # D: Network
        axes[1, 1].plot(timesteps, ts['edges'], 'purple', linewidth=1.5)
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Network Edges')
        axes[1, 1].set_title('D. Social Connections')
        
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'fig1_genesis.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
    
    def _generate_inequality_figures(self) -> List[str]:
        """Generate inequality landscape figures."""
        result = self.results.get('inequality', {})
        if not result or 'gini_surface' not in result:
            return []
        
        figures = []
        surface = np.array(result['gini_surface'])
        tx_costs = result['transaction_costs']
        densities = result['network_densities']
        
        # Figure 2: 3D Surface
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        X, Y = np.meshgrid(densities, tx_costs)
        surf = ax.plot_surface(X, Y, surface, cmap='RdYlGn_r', edgecolor='none', alpha=0.8)
        
        ax.set_xlabel('Network Density')
        ax.set_ylabel('Transaction Cost')
        ax.set_zlabel('Gini Coefficient')
        ax.set_title('Inequality Landscape', fontweight='bold')
        
        fig.colorbar(surf, shrink=0.5, label='Gini')
        
        path = os.path.join(self.output_dir, 'fig2_inequality_surface.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
    
    def _generate_crisis_figures(self) -> List[str]:
        """Generate crisis dynamics figures."""
        result = self.results.get('crisis', {})
        if not result or 'timeseries' not in result:
            return []
        
        figures = []
        ts = result['timeseries']
        shock_time = result.get('shock_time', 5000)
        
        # Figure 4: Crisis panels
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle('Trust Collapse Dynamics', fontsize=14, fontweight='bold')
        
        timesteps = np.arange(len(ts['trust'])) * 50
        shock_idx = shock_time
        
        panels = [
            ('trust', 'Average Trust', 'g', 'A. Trust Collapse'),
            ('transactions', 'Transactions', 'orange', 'B. Activity Crash'),
            ('gini', 'Gini', 'b', 'C. Inequality Spike'),
            ('edges', 'Edges', 'purple', 'D. Network Fragmentation'),
        ]
        
        for idx, (key, ylabel, color, title) in enumerate(panels):
            ax = axes[idx // 2, idx % 2]
            ax.plot(timesteps, ts[key], color=color, linewidth=1.5)
            ax.axvline(x=shock_time, color='r', linestyle='--', linewidth=2, label='Fraud Injection')
            ax.set_xlabel('Time')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            if idx == 0:
                ax.legend()
        
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'fig4_crisis.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
    
    def _generate_evolution_figures(self) -> List[str]:
        """Generate strategy evolution figures."""
        result = self.results.get('evolution', {})
        if not result or 'population_timeseries' not in result:
            return []
        
        figures = []
        ts = result['population_timeseries']
        final_pop = result.get('final_population', {})
        
        # Figure 3: Stacked area
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sorted_strategies = sorted(ts.keys(), key=lambda k: final_pop.get(k, 0), reverse=True)
        data = np.array([ts[s] for s in sorted_strategies])
        timesteps = np.arange(data.shape[1]) * 1000
        
        # Normalize
        totals = data.sum(axis=0)
        totals[totals == 0] = 1
        data_pct = data / totals * 100
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(sorted_strategies)))
        ax.stackplot(timesteps, data_pct, labels=sorted_strategies, colors=colors, alpha=0.8)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Population Share (%)')
        ax.set_title('Strategy Evolution: Survival of the Fittest', fontweight='bold')
        ax.set_xlim(0, timesteps[-1])
        ax.set_ylim(0, 100)
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'fig3_strategy_evolution.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
    
    def _generate_oracle_figures(self) -> List[str]:
        """Generate oracle prediction figures."""
        result = self.results.get('oracle', {})
        if not result or 'scatter_data' not in result:
            return []
        
        figures = []
        data = result['scatter_data']
        accuracy = result['prediction_accuracy']
        
        # Figure 5: Prediction scatter
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle('Predictive Power', fontsize=14, fontweight='bold')
        
        # A: Gini
        axes[0].scatter(data['early_gini'], data['final_gini'], alpha=0.6, edgecolors='k', linewidth=0.5)
        axes[0].plot([0, 1], [0, 1], 'r--', label='Perfect')
        axes[0].set_xlabel('Early Gini')
        axes[0].set_ylabel('Final Gini')
        axes[0].set_title(f"A. Inequality Prediction (R²={accuracy.get('early_gini_to_final', 0):.2f})")
        axes[0].legend()
        
        # B: Trust
        axes[1].scatter(data['mid_trust'], data['final_trust'], alpha=0.6, edgecolors='k', linewidth=0.5, color='g')
        axes[1].plot([0, 1], [0, 1], 'r--')
        axes[1].set_xlabel('Mid Trust')
        axes[1].set_ylabel('Final Trust')
        axes[1].set_title(f"B. Trust Prediction (R²={accuracy.get('mid_trust_to_final', 0):.2f})")
        
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'fig5_oracle.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
    
    def _generate_policy_figures(self) -> List[str]:
        """Generate policy comparison figures."""
        result = self.results.get('policy', {})
        if not result or 'comparison' not in result:
            return []
        
        figures = []
        comparison = result['comparison']
        
        # Figure 6: Policy comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        
        policies = list(comparison.keys())
        x = np.arange(len(policies))
        width = 0.35
        
        ginis = [comparison[p]['final_gini'] for p in policies]
        trusts = [comparison[p]['final_trust'] for p in policies]
        
        bars1 = ax.bar(x - width/2, ginis, width, label='Gini', color='red', alpha=0.7)
        bars2 = ax.bar(x + width/2, trusts, width, label='Trust', color='green', alpha=0.7)
        
        ax.set_xlabel('Policy')
        ax.set_ylabel('Value')
        ax.set_title('Policy Comparison', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=45, ha='right')
        ax.legend()
        ax.axhline(y=0.4, color='r', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'fig6_policy.png')
        plt.savefig(path)
        plt.close()
        figures.append(path)
        
        return figures
