"""
Experiment suite for running all experiments.

Provides unified interface for running experiments in parallel
and collecting all results.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Type
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import multiprocessing as mp

from tqdm import tqdm


@dataclass
class ExperimentResult:
    """Result from a single experiment run."""
    name: str
    success: bool
    runtime_seconds: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    figures: List[str] = field(default_factory=list)
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'success': self.success,
            'runtime_seconds': self.runtime_seconds,
            'metrics': self.metrics,
            'figures': self.figures,
            'error': self.error,
        }


class Experiment:
    """Base class for experiments."""
    
    name: str = "base"
    description: str = ""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.results: Dict[str, Any] = {}
    
    def setup(self):
        """Set up experiment. Override in subclasses."""
        pass
    
    def run(self) -> ExperimentResult:
        """Run the experiment. Override in subclasses."""
        raise NotImplementedError
    
    def teardown(self):
        """Clean up after experiment. Override if needed."""
        pass
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate figures for this experiment. Override in subclasses."""
        return []


class ExperimentSuite:
    """
    Suite for running all experiments.
    
    Handles parallel execution, progress tracking, and result aggregation.
    """
    
    def __init__(
        self,
        output_dir: str = "output",
        n_workers: int = 8,
        seed: int = 42,
    ):
        self.output_dir = output_dir
        self.n_workers = min(n_workers, mp.cpu_count())
        self.seed = seed
        
        self.experiments: Dict[str, Experiment] = {}
        self.results: Dict[str, ExperimentResult] = {}
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "animations"), exist_ok=True)
    
    def register(self, experiment: Experiment):
        """Register an experiment to run."""
        self.experiments[experiment.name] = experiment
    
    def register_defaults(self):
        """Register all default experiments."""
        from karma_economy.experiments.genesis import GenesisExperiment
        from karma_economy.experiments.inequality import InequalityExperiment
        from karma_economy.experiments.crisis import CrisisExperiment
        from karma_economy.experiments.evolution import EvolutionExperiment
        from karma_economy.experiments.oracle import OracleExperiment
        from karma_economy.experiments.policy import PolicyExperiment
        
        self.register(GenesisExperiment(seed=self.seed))
        self.register(InequalityExperiment(seed=self.seed))
        self.register(CrisisExperiment(seed=self.seed))
        self.register(EvolutionExperiment(seed=self.seed))
        self.register(OracleExperiment(seed=self.seed))
        self.register(PolicyExperiment(seed=self.seed))
    
    def run_experiment(self, name: str) -> ExperimentResult:
        """Run a single experiment by name."""
        if name not in self.experiments:
            return ExperimentResult(
                name=name,
                success=False,
                runtime_seconds=0,
                error=f"Experiment '{name}' not found"
            )
        
        experiment = self.experiments[name]
        
        try:
            experiment.setup()
            result = experiment.run()
            
            # Generate figures
            figures_dir = os.path.join(self.output_dir, "figures")
            figures = experiment.generate_figures(figures_dir)
            result.figures = figures
            
            experiment.teardown()
            
            self.results[name] = result
            return result
            
        except Exception as e:
            return ExperimentResult(
                name=name,
                success=False,
                runtime_seconds=0,
                error=str(e)
            )
    
    def run_all(
        self,
        parallel: bool = True,
        progress_bar: bool = True,
    ) -> Dict[str, ExperimentResult]:
        """
        Run all registered experiments.
        
        Args:
            parallel: Whether to run experiments in parallel
            progress_bar: Whether to show progress bar
            
        Returns:
            Dictionary of experiment name -> result
        """
        if not self.experiments:
            self.register_defaults()
        
        experiment_names = list(self.experiments.keys())
        
        if parallel and len(experiment_names) > 1:
            # Run in parallel
            # Note: We run experiments sequentially to avoid pickling issues
            # But each experiment can use internal parallelism
            pass
        
        # Run sequentially (safer for now)
        iterator = experiment_names
        if progress_bar:
            iterator = tqdm(iterator, desc="Running experiments", unit="exp")
        
        for name in iterator:
            if progress_bar:
                iterator.set_postfix(experiment=name)
            result = self.run_experiment(name)
            self.results[name] = result
        
        return self.results
    
    def get_summary(self) -> dict:
        """Get summary of all results."""
        return {
            'total_experiments': len(self.results),
            'successful': sum(1 for r in self.results.values() if r.success),
            'failed': sum(1 for r in self.results.values() if not r.success),
            'total_runtime': sum(r.runtime_seconds for r in self.results.values()),
            'experiments': {
                name: {
                    'success': r.success,
                    'runtime': r.runtime_seconds,
                    'n_figures': len(r.figures),
                    'error': r.error,
                }
                for name, r in self.results.items()
            }
        }
    
    def save_results(self, path: Optional[str] = None):
        """Save all results to JSON."""
        path = path or os.path.join(self.output_dir, "results.json")
        
        data = {
            'summary': self.get_summary(),
            'experiments': {
                name: result.to_dict()
                for name, result in self.results.items()
            }
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def generate_all_figures(self) -> List[str]:
        """Generate figures for all experiments."""
        all_figures = []
        figures_dir = os.path.join(self.output_dir, "figures")
        
        for name, experiment in self.experiments.items():
            try:
                figures = experiment.generate_figures(figures_dir)
                all_figures.extend(figures)
            except Exception as e:
                print(f"Error generating figures for {name}: {e}")
        
        return all_figures
