from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import csv, importlib, json
import numpy as np

NAMES = ("C1","C2","K","DR","eta")
LOW = np.array([32.,64.,3.,.10,.00001])
HIGH = np.array([128.,256.,7.,.50,.01])
KERNELS = np.array([3,5,7])
METRICS = ("Dice","IoU","RRC","SSIM","HR")

def decode(x):
    x = np.clip(np.asarray(x,dtype=float),LOW,HIGH)
    return {"C1":int(round(x[0])),"C2":int(round(x[1])),
            "K":int(KERNELS[np.argmin(abs(KERNELS-x[2]))]),
            "DR":float(x[3]),"eta":float(x[4])}
def encode(p): return np.array([p[n] for n in NAMES],dtype=float)
def fitness(metrics):
    missing=[m for m in METRICS if m not in metrics]
    if missing: raise ValueError(f"Evaluator missing metrics: {missing}")
    vals=np.array([float(metrics[m]) for m in METRICS])
    if not np.all(np.isfinite(vals)) or np.any(vals<0) or np.any(vals>1):
        raise ValueError("Fitness metrics must be finite values in [0,1].")
    j=float(vals.mean()); return j,1-j

@dataclass
class Candidate:
    position: np.ndarray
    j: float
    f: float
    metrics: dict

class WalrusOptimizer:
    """Three-phase WaOA reconstruction. Evaluator signature: evaluator(theta, context)."""
    def __init__(self,evaluator:Callable,population_size=20,iterations=50,seed=2026,context=None):
        if population_size<2 or iterations<1: raise ValueError("Population >=2 and iterations >=1 required.")
        self.evaluator=evaluator; self.n=population_size; self.iterations=iterations
        self.rng=np.random.default_rng(seed); self.seed=seed; self.context=context or {}
        self.population=[]; self.best=None; self.history=[]; self.evaluations=0
    def evaluate(self,x):
        p=decode(np.clip(x,LOW,HIGH)); metrics=self.evaluator(p,self.context)
        j,f=fitness(metrics); self.evaluations+=1
        return Candidate(encode(p),j,f,{k:float(metrics[k]) for k in METRICS})
    def update_best(self):
        candidate=min(self.population,key=lambda c:c.f)
        if self.best is None or candidate.f<self.best.f:
            self.best=Candidate(candidate.position.copy(),candidate.j,candidate.f,dict(candidate.metrics))
    def initialise(self):
        self.population=[self.evaluate(self.rng.uniform(LOW,HIGH)) for _ in range(self.n)]
        self.update_best()
    def phase1(self):
        strongest=self.best.position.copy()
        for i,current in enumerate(self.population):
            rand=self.rng.random(len(NAMES)); iv=self.rng.integers(1,3,len(NAMES))
            proposal=self.evaluate(np.clip(current.position+rand*(strongest-iv*current.position),LOW,HIGH))
            if proposal.f<current.f:self.population[i]=proposal
        self.update_best()
    def phase2(self):
        for i,current in enumerate(self.population):
            k=int(self.rng.choice([j for j in range(self.n) if j!=i]))
            dest=self.population[k]; rand=self.rng.random(len(NAMES)); iv=self.rng.integers(1,3,len(NAMES))
            if dest.f<current.f: x=current.position+rand*(dest.position-iv*current.position)
            else: x=current.position+rand*(current.position-dest.position)
            proposal=self.evaluate(np.clip(x,LOW,HIGH))
            if proposal.f<current.f:self.population[i]=proposal
        self.update_best()
    def phase3(self,t):
        # Retains the printed source-paper expression supplied with the project.
        lb,ub=LOW/float(t),HIGH/float(t)
        for i,current in enumerate(self.population):
            rand=self.rng.random(len(NAMES))
            x=current.position+lb+(ub-rand*lb)
            proposal=self.evaluate(np.clip(x,LOW,HIGH))
            if proposal.f<current.f:self.population[i]=proposal
        self.update_best()
    def optimise(self):
        self.initialise()
        for t in range(1,self.iterations+1):
            self.phase1(); self.phase2(); self.phase3(t)
            self.history.append({"iteration":t,"best_J":self.best.j,"best_F":self.best.f,
                                 **decode(self.best.position),"evaluation_count":self.evaluations})
            print(f"Iteration {t}/{self.iterations} | best J={self.best.j:.6f}")
        return self.best

def load_evaluator(spec):
    if ":" not in spec: raise ValueError("Use module:function format.")
    mod,fn=spec.split(":",1); obj=getattr(importlib.import_module(mod),fn)
    if not callable(obj): raise TypeError("Evaluator is not callable.")
    return obj

def save_optimisation(optimizer,best,output):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    if optimizer.history:
        with (out/"wo_convergence_history.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(optimizer.history[0]));writer.writeheader();writer.writerows(optimizer.history)
    record={"algorithm":"three-phase Walrus Optimization Algorithm reconstruction",
            "objective":"maximise mean(Dice, IoU, RRC, SSIM, HR)","best_parameters":decode(best.position),
            "best_metrics":best.metrics,"best_J":best.j,"population_size":optimizer.n,
            "iterations":optimizer.iterations,"new_run_seed":optimizer.seed,
            "function_evaluations":optimizer.evaluations,"historical_result":False}
    (out/"wo_best_solution.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
