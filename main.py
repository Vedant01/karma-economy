#!/usr/bin/env python3
"""
Karma Economy: One Script to Rule Them All

Run this single file to:
1. Execute all experiments
2. Generate all figures
3. Export results for paper
4. Launch interactive dashboard

Usage:
    python main.py                # Full run (~4-5 hours)
    python main.py --quick        # Quick demo (~10 minutes)
    python main.py --exp genesis  # Single experiment
    python main.py --dashboard    # Launch dashboard only

Author: Karma Economy Research Team
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_directories():
    """Create output directories."""
    dirs = [
        "output",
        "output/figures",
        "output/animations",
        "output/checkpoints",
        "paper",
        "paper/figures",
        "models",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def print_banner():
    """Print welcome banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   💰 KARMA ECONOMY: Reputation as Currency                                  ║
║   ═══════════════════════════════════════                                   ║
║                                                                              ║
║   Emergent Reciprocity in Computational Societies                           ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_experiments(mode: str = "full", experiment_name: str = None):
    """Run experiments based on mode."""
    from karma_economy.experiments.suite import ExperimentSuite
    from karma_economy.experiments.genesis import GenesisExperiment
    from karma_economy.experiments.inequality import InequalityExperiment
    from karma_economy.experiments.crisis import CrisisExperiment
    from karma_economy.experiments.evolution import EvolutionExperiment
    from karma_economy.experiments.oracle import OracleExperiment
    from karma_economy.experiments.policy import PolicyExperiment
    
    suite = ExperimentSuite(output_dir="output", n_workers=8, seed=42)
    
    # Configure experiments based on mode
    if mode == "quick":
        print("\n🚀 Running QUICK MODE (reduced parameters for fast demo)\n")
        suite.register(GenesisExperiment(n_agents=200, timesteps=2000, seed=42))
        suite.register(InequalityExperiment(n_agents=100, timesteps=1000, n_simulations=16, seed=42))
        suite.register(CrisisExperiment(n_agents=200, timesteps=3000, shock_time=1500, seed=42))
        suite.register(EvolutionExperiment(n_agents=200, timesteps=5000, seed=42))
        suite.register(OracleExperiment(n_agents=100, timesteps=2000, n_simulations=10, seed=42))
        suite.register(PolicyExperiment(n_agents=200, timesteps=2000, seed=42))
    elif experiment_name:
        print(f"\n🔬 Running single experiment: {experiment_name}\n")
        exp_map = {
            'genesis': GenesisExperiment,
            'inequality': InequalityExperiment,
            'crisis': CrisisExperiment,
            'evolution': EvolutionExperiment,
            'oracle': OracleExperiment,
            'policy': PolicyExperiment,
        }
        if experiment_name in exp_map:
            suite.register(exp_map[experiment_name](seed=42))
        else:
            print(f"Unknown experiment: {experiment_name}")
            print(f"Available: {list(exp_map.keys())}")
            return None
    else:
        print("\n🔬 Running FULL MODE (all experiments with full parameters)\n")
        suite.register(GenesisExperiment(n_agents=1000, timesteps=10000, seed=42))
        suite.register(InequalityExperiment(n_agents=500, timesteps=5000, n_simulations=36, seed=42))
        suite.register(CrisisExperiment(n_agents=1000, timesteps=10000, seed=42))
        suite.register(EvolutionExperiment(n_agents=1000, timesteps=50000, seed=42))
        suite.register(OracleExperiment(n_agents=500, timesteps=10000, n_simulations=50, seed=42))
        suite.register(PolicyExperiment(n_agents=500, timesteps=5000, seed=42))
    
    # Run experiments
    start_time = time.time()
    results = suite.run_all(parallel=False, progress_bar=True)
    total_time = time.time() - start_time
    
    # Save results
    suite.save_results("output/results.json")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 EXPERIMENT SUMMARY")
    print("="*60)
    
    summary = suite.get_summary()
    print(f"Total experiments: {summary['total_experiments']}")
    print(f"Successful: {summary['successful']}")
    print(f"Failed: {summary['failed']}")
    print(f"Total runtime: {total_time/60:.1f} minutes")
    
    for name, exp_info in summary['experiments'].items():
        status = "✅" if exp_info['success'] else "❌"
        print(f"  {status} {name}: {exp_info['runtime']:.1f}s")
    
    return results


def generate_figures(results: dict):
    """Generate all publication figures."""
    from karma_economy.visualization.figures import PublicationFigures
    
    print("\n📈 Generating publication figures...")
    
    # Extract metrics from results
    metrics = {}
    for exp_name, result in results.items():
        if hasattr(result, 'metrics'):
            metrics[exp_name] = result.metrics
        elif isinstance(result, dict) and 'metrics' in result:
            metrics[exp_name] = result['metrics']
    
    fig_gen = PublicationFigures(metrics, output_dir="output/figures")
    figures = fig_gen.generate_all()
    
    print(f"  Generated {len(figures)} figures:")
    for fig in figures:
        print(f"    - {os.path.basename(fig)}")
    
    return figures


def train_rl_agent():
    """Train the RL agent if needed."""
    model_path = "models/ppo_karma_agent.zip"
    
    if os.path.exists(model_path):
        print("\n🤖 RL agent already trained, skipping...")
        return
    
    print("\n🤖 Training RL agent...")
    
    try:
        from karma_economy.behaviors.learned import train_rl_agent
        train_rl_agent(save_path=model_path, timesteps=50000, device="auto")
        print("  ✅ RL agent trained and saved")
    except ImportError as e:
        print(f"  ⚠️ Skipping RL training: {e}")
    except Exception as e:
        print(f"  ❌ RL training failed: {e}")


def export_for_paper(results: dict):
    """Export results in formats suitable for paper."""
    print("\n📝 Exporting results for paper...")
    
    # JSON export (already done)
    print("  - output/results.json")
    
    # Generate LaTeX tables
    latex_path = "paper/tables.tex"
    with open(latex_path, 'w') as f:
        f.write("% Auto-generated tables for Karma Economy paper\n")
        f.write("% Generated: " + datetime.now().isoformat() + "\n\n")
        
        # Summary table
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{Experiment Summary}\n")
        f.write("\\begin{tabular}{lcc}\n")
        f.write("\\toprule\n")
        f.write("Experiment & Runtime (s) & Key Finding \\\\\n")
        f.write("\\midrule\n")
        
        for name, result in results.items():
            if hasattr(result, 'metrics') and result.metrics:
                key_finding = result.metrics.get('key_finding', 'N/A')[:40]
                f.write(f"{name} & {result.runtime_seconds:.1f} & {key_finding}... \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"  - {latex_path}")
    
    # Summary text file
    summary_path = "output/summary.txt"
    with open(summary_path, 'w') as f:
        f.write("KARMA ECONOMY: RESULTS SUMMARY\n")
        f.write("="*50 + "\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        
        for name, result in results.items():
            f.write(f"\n{name.upper()}\n")
            f.write("-"*30 + "\n")
            
            if hasattr(result, 'metrics') and result.metrics:
                for key, value in result.metrics.items():
                    if key != 'timeseries' and not isinstance(value, (list, dict)):
                        f.write(f"  {key}: {value}\n")
    
    print(f"  - {summary_path}")


def launch_dashboard():
    """Launch the Streamlit dashboard."""
    print("\n🌐 Launching interactive dashboard...")
    print("  Dashboard will be available at http://localhost:8501")
    print("  Press Ctrl+C to stop\n")
    
    import subprocess
    dashboard_path = PROJECT_ROOT / "karma_economy" / "visualization" / "dashboard.py"
    subprocess.run(["streamlit", "run", str(dashboard_path)])


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Karma Economy: Reputation as Currency Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Full run (~4-5 hours)
  python main.py --quick            # Quick demo (~10 minutes)  
  python main.py --exp genesis      # Run single experiment
  python main.py --dashboard        # Launch dashboard only
  python main.py --train-rl         # Train RL agent only
        """
    )
    
    parser.add_argument('--quick', action='store_true', 
                        help='Run in quick mode with reduced parameters')
    parser.add_argument('--exp', type=str, 
                        help='Run single experiment by name')
    parser.add_argument('--dashboard', action='store_true',
                        help='Launch interactive dashboard only')
    parser.add_argument('--train-rl', action='store_true',
                        help='Train RL agent only')
    parser.add_argument('--no-figures', action='store_true',
                        help='Skip figure generation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    print_banner()
    
    # Dashboard only mode
    if args.dashboard:
        launch_dashboard()
        return
    
    # Setup
    setup_directories()
    
    # Train RL if requested
    if args.train_rl:
        train_rl_agent()
        if not args.exp and not args.quick:
            return
    
    # Determine mode
    if args.quick:
        mode = "quick"
    elif args.exp:
        mode = "single"
    else:
        mode = "full"
    
    # Run experiments
    start_time = time.time()
    results = run_experiments(mode=mode, experiment_name=args.exp)
    
    if results is None:
        sys.exit(1)
    
    # Generate figures
    if not args.no_figures:
        generate_figures(results)
    
    # Export for paper
    export_for_paper(results)
    
    # Print final summary
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("✅ ALL COMPLETE!")
    print("="*60)
    print(f"Total time: {total_time/60:.1f} minutes")
    print("\nOutputs:")
    print("  📊 Results:    output/results.json")
    print("  📈 Figures:    output/figures/")
    print("  📝 LaTeX:      paper/tables.tex")
    print("  📋 Summary:    output/summary.txt")
    print("\nNext steps:")
    print("  1. Review figures in output/figures/")
    print("  2. Launch dashboard: python main.py --dashboard")
    print("  3. Copy figures to paper/figures/ and compile LaTeX")


if __name__ == "__main__":
    main()
