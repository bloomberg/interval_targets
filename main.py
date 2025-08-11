import argparse
import itertools
import logging
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.io import arff
from sklearn.model_selection import train_test_split
from torch.nn.utils import spectral_norm
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm



# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


### Dataset ###

DATASET_CONFIGS = {
    "abalone": {
        "path": "dataset/abalone/abalone.data",
        "loader_func": pd.read_csv,
        "loader_kwargs": {"header": None},
        "names": ["Sex", "Length", "Diameter", "Height", "Whole weight", "Shucked weight", "Viscera weight", "Shell weight", "Rings"],
        "target_col": "Rings",
        "drop_cols": [],
    }
}

def load_data(name: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Loads a dataset using a configuration-driven approach."""
    if name in DATASET_CONFIGS:
        config = DATASET_CONFIGS[name]
        df = config["loader_func"](config["path"], names=config.get("names"), **config["loader_kwargs"])
        y = df[config["target_col"]]
        X = df.drop(columns=[config["target_col"]] + config["drop_cols"])
    else:
        # Fallback for .arff files
        path = os.path.join('dataset', name, f'{name}.arff')
        data, _ = arff.loadarff(path)
        df = pd.DataFrame(data)
        y = df.iloc[:, 0].reset_index(drop=True)
        X = df.iloc[:, 1:].reset_index(drop=True)
    return X, y

def preprocess_data(X: pd.DataFrame, y: pd.Series) -> Tuple[torch.Tensor, torch.Tensor]:
    """Performs one-hot encoding and converts data to PyTorch tensors."""
    X = pd.get_dummies(X).astype(float)
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)
    return X_tensor, y_tensor

def normalize_features(X_train, X_val, X_test, epsilon=1e-8):
    """Normalizes feature sets based on training set statistics."""
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0)
    
    std_safe = std + epsilon
    
    X_train_norm = (X_train - mean) / std_safe
    X_val_norm = (X_val - mean) / std_safe
    X_test_norm = (X_test - mean) / std_safe
    
    return X_train_norm, X_val_norm, X_test_norm

def normalize_targets(y_train, y_val, y_test, y_scale=None, epsilon=1e-8):
    """Normalizes target values based on training set statistics."""
    if y_scale is None:
        return y_train, y_val, y_test
    
    mean = y_train.mean()
    std = y_train.std() + epsilon
    
    y_train_norm = y_scale * (y_train - mean) / std
    y_val_norm = y_scale * (y_val - mean) / std
    y_test_norm = y_scale * (y_test - mean) / std
    
    return y_train_norm, y_val_norm, y_test_norm

def train_val_test_split_data(X, y, train_size=0.6, val_size=0.2, random_state=42):
    """Splits data into train, validation, and test sets."""
    test_size = 1.0 - train_size - val_size
    if test_size < 0:
        raise ValueError("train_size and val_size must sum to less than 1.0")
        
    X_train, X_rem, y_train, y_rem = train_test_split(
        X, y, train_size=train_size, random_state=random_state
    )
    
    val_rem_size = val_size / (val_size + test_size)
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_rem, y_rem, train_size=val_rem_size, random_state=random_state
    )
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def generate_interval(y, q_range=(0, 30), p_range=(0, 1)):
    """Generates a random interval [l, u] around a true value y."""
    n = y.shape[0]
    q_min, q_max = q_range
    p_min, p_max = p_range
    
    q = q_min + torch.rand(n) * (q_max - q_min)
    p = p_min + torch.rand(n) * (p_max - p_min)
    
    lower_bound = y - (1 - p) * q
    upper_bound = y + p * q
    return lower_bound, upper_bound

def expand_interval(l, u, scale=0):
    """Expands an interval by a given scale factor."""
    interval_size = u - l
    return l - scale * interval_size, u + scale * interval_size

### Loss function ###
def interval_loss(y_pred, l, u, base_loss="l1", method="projection"):
    """Calculates loss for predictions that should fall within an interval."""
    y_pred, l, u = y_pred.reshape(-1), l.reshape(-1), u.reshape(-1)
    
    if base_loss == "l1":
        loss_l, loss_u = (y_pred - l).abs(), (y_pred - u).abs()
    elif base_loss == "l2":
        loss_l, loss_u = (y_pred - l).square(), (y_pred - u).square()
    else:
        raise NotImplementedError(f"Base loss '{base_loss}' not implemented.")

    if method == "projection":
        return ((y_pred < l) * loss_l + (y_pred > u) * loss_u).mean()
    elif method == "minmax":
        mid = 0.5 * (l + u)
        return ((y_pred <= mid) * loss_u + (y_pred > mid) * loss_l).mean()
    else:
        raise NotImplementedError(f"Interval loss method '{method}' not implemented.")

def multiple_targets_loss(y_pred, targets, base_loss='l1', method='max', temperature=1.0):
    """Calculates loss against multiple pseudo-labels."""
    y_pred = y_pred.reshape(-1, 1)
    targets = targets.reshape(y_pred.shape[0], -1)
    
    if base_loss == 'l1':
        loss_matrix = (y_pred - targets).abs()
    elif base_loss == 'l2':
        loss_matrix = (y_pred - targets).square()
    else:
        raise NotImplementedError(f"Base loss '{base_loss}' not implemented.")
    
    if method == 'max':
        return loss_matrix.max(dim=1).values.mean()
    elif method == 'mean':
        return loss_matrix.mean(dim=1).mean()
    elif method == 'softmax':
        return (F.softmax(loss_matrix / temperature, dim=1) * loss_matrix).sum(dim=1).mean()
    else:
        raise NotImplementedError(f"Aggregation method '{method}' not implemented.")


### Model ###
class MLP(nn.Module):
    """A standard Multi-Layer Perceptron."""
    def __init__(self, input_size: int, hidden_layers: List[int], output_size: int, **kwargs):
        super().__init__()
        layers = []
        in_size = input_size
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(in_size, hidden_size))
            layers.append(nn.ReLU())
            in_size = hidden_size
        layers.append(nn.Linear(in_size, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class LipMLP(nn.Module):
    """An MLP with spectral normalization to enforce a Lipschitz constraint."""
    def __init__(self, input_size: int, hidden_layers: List[int], output_size: int, lip_constant: float, **kwargs):
        super().__init__()
        self.lip_constant = lip_constant
        self.layers = nn.ModuleList()
        
        in_size = input_size
        for hidden_size in hidden_layers:
            self.layers.append(spectral_norm(nn.Linear(in_size, hidden_size)))
            in_size = hidden_size
        self.layers.append(spectral_norm(nn.Linear(in_size, output_size)))
    
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return self.lip_constant * x

### Training ###

def _create_optimizer_and_scheduler(model, config, dataloader, use_scheduler):
    """Helper to create optimizer and optional scheduler."""
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0001))
    scheduler = None
    if use_scheduler:
        scheduler = OneCycleLR(optimizer, max_lr=0.1, steps_per_epoch=len(dataloader), epochs=config['num_epochs'])
    return optimizer, scheduler

def train_generic(model, config, dataloader, loss_calculator, use_scheduler=False, device="cpu"):
    """A generic training loop."""
    optimizer, scheduler = _create_optimizer_and_scheduler(model, config, dataloader, use_scheduler)
    model.to(device)
    model.train()
    
    for epoch in range(config['num_epochs']):
        for batch in dataloader:
            batch_data = [item.to(device) for item in batch]
            
            optimizer.zero_grad()
            y_pred = model(batch_data[0])
            loss = loss_calculator(y_pred, *batch_data[1:])
            loss.backward()
            optimizer.step()
            
            if scheduler:
                scheduler.step()
    return model

def train_interval_model(model, config, dataloader, loss_method, use_scheduler, device):
    """Trains a model using interval-based loss."""
    loss_calc = lambda y_pred, l, u: interval_loss(y_pred, l, u, config["base_loss"], loss_method)
    return train_generic(model, config, dataloader, loss_calc, use_scheduler, device)

def train_pseudo_label_model(model, config, dataloader, agg_method, use_scheduler, device):
    """Trains a model using pseudo-label loss."""
    loss_calc = lambda y_pred, pseudo_y: multiple_targets_loss(y_pred, pseudo_y, config["base_loss"], agg_method)
    return train_generic(model, config, dataloader, loss_calc, use_scheduler, device)

### Evaluation ###
def evaluate_model(model, dataloader, metric="MAE", device="cpu"):
    """Evaluates the model on a dataset."""
    model.to(device)
    model.eval()
    total_loss = 0
    count = 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X).reshape(-1)
            
            if metric == "MAE":
                loss = (y_pred - y).abs().sum().item()
            elif metric == "RMSE":
                loss = (y_pred - y).square().sum().item()
            else:
                raise NotImplementedError(f"Metric '{metric}' not supported.")
                
            total_loss += loss
            count += len(y)

    if count == 0: return 0.0
    
    if metric == "MAE":
        return total_loss / count
    elif metric == "RMSE":
        return (total_loss / count) ** 0.5

def get_pseudo_labels(train_loader, datasets_to_predict, config, model_type, num_models=10, device='cpu'):
    """Generates pseudo-labels by training multiple models."""
    input_size = datasets_to_predict[next(iter(datasets_to_predict))].shape[1]
    all_outputs = {key: [] for key in datasets_to_predict}

    for _ in tqdm(range(num_models), desc="Generating Pseudo-Labels", leave=False):
        use_scheduler = (model_type == 'LipMLP')
        model_args = {'lip_constant': config['lip_constant']}
        
        if model_type == 'MLP':
            model = MLP(input_size, config['hidden_size'], 1, **model_args)
        elif model_type == 'LipMLP':
            model = LipMLP(input_size, config['hidden_size'], 1, **model_args)
        else:
            raise NotImplementedError(f"Model type '{model_type}' not implemented for pseudo-labeling.")

        train_interval_model(model, config, train_loader, loss_method='projection', use_scheduler=use_scheduler, device=device)
        
        model.eval()
        with torch.no_grad():
            for name, X_data in datasets_to_predict.items():
                all_outputs[name].append(model(X_data.to(device)))
    
    results = {name: torch.stack(outputs, dim=1).squeeze().cpu() for name, outputs in all_outputs.items()}
    return results

def get_avg_interval_size(pseudo_y):
    """Calculates the average size of the pseudo-label intervals."""
    if pseudo_y.dim() < 2: return 0.0
    max_val = pseudo_y.max(dim=1).values
    min_val = pseudo_y.min(dim=1).values
    return (max_val - min_val).mean().item()


### Utility ###

def set_seed(seed: int):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_config_grid(configs: Dict[str, List]) -> List[Dict]:
    """Generates a list of all hyperparameter combinations for a grid search."""
    keys, values = zip(*configs.items())
    all_combinations = list(itertools.product(*values))
    return [dict(zip(keys, combo)) for combo in all_combinations]

### Main function

def main(args):
    """Main function to run the experiments."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Combine configurations for grid search
    interval_configs = get_config_grid({
        "q_range": list(zip(args.q_min, args.q_max)),
        "p_range": list(zip(args.p_min, args.p_max)),
        "interval_padding_scale": args.interval_padding_scale
    })
    train_configs = get_config_grid({
        "lr": args.lr,
        "num_epochs": args.num_epochs,
        "base_loss": args.base_loss,
        "method": args.method,
        "use_lip_mlp": args.use_lip_mlp,
        "lip_constant": args.lip_constant,
        "experiment_type": args.experiment_type,
        "k": args.k,
        "hidden_size": [tuple(args.hidden_size)]
    })

    results = []
    for data_name in args.data_names:
        logger.info(f"--- Processing Dataset: {data_name} ---")
        X, y = load_data(name=data_name)
        X, y = preprocess_data(X, y)

        for seed in tqdm(range(args.num_seed), desc=f"Seeds for {data_name}"):
            set_seed(seed)
            X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split_data(X, y)

            X_train, X_val, X_test = normalize_features(X_train, X_val, X_test)
            y_train, y_val, y_test = normalize_targets(y_train, y_val, y_test, y_scale=args.y_scale)
            
            for ic in interval_configs:
                l_train, u_train = generate_interval(y_train, q_range=ic["q_range"], p_range=ic["p_range"])
                l_train, u_train = expand_interval(l_train, u_train, scale=ic['interval_padding_scale'])

                train_loader = DataLoader(TensorDataset(X_train, l_train, u_train), batch_size=512, shuffle=True)
                val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512)
                test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=512)
                
                for tc in train_configs:
                    full_config = {**ic, **tc, "seed": seed, "data_name": data_name}
                    
                    if tc['experiment_type'] == 'test_MAE':
                        model_args = {'lip_constant': tc['lip_constant']}
                        
                        if 'minmax_pl' in tc['method']:
                            pl_model_type = 'LipMLP' if tc['use_lip_mlp'] == 'PL' else 'MLP'
                            pl_results = get_pseudo_labels(train_loader, {'train': X_train}, tc, pl_model_type, num_models=tc['k'], device=device)
                            pseudo_y_train = pl_results['train']
                            
                            agg_method = tc['method'].split('_')[-1]
                            pl_train_loader = DataLoader(TensorDataset(X_train, pseudo_y_train), batch_size=512, shuffle=True)
                            
                            model = MLP(input_size=X_train.shape[1], hidden_layers=tc['hidden_size'], output_size=1, **model_args)
                            train_pseudo_label_model(model, tc, pl_train_loader, agg_method, use_scheduler=False, device=device)

                        else: 
                            use_scheduler = (tc['use_lip_mlp'] == 'projection')
                            model_class = LipMLP if use_scheduler else MLP
                            model = model_class(input_size=X_train.shape[1], hidden_layers=tc['hidden_size'], output_size=1, **model_args)
                            train_interval_model(model, tc, train_loader, loss_method=tc['method'], use_scheduler=use_scheduler, device=device)

                        full_config["val_MAE"] = evaluate_model(model, val_loader, "MAE", device)
                        full_config["test_MAE"] = evaluate_model(model, test_loader, "MAE", device)
                        results.append(full_config)
                        
                    elif tc['experiment_type'] == 'interval_size':
                        pl_model_type = 'LipMLP' if tc['use_lip_mlp'] == 'PL' else 'MLP'
                        datasets = {'train': X_train, 'val': X_val, 'test': X_test}
                        pl_results = get_pseudo_labels(train_loader, datasets, tc, pl_model_type, num_models=tc['k'], device=device)
                        
                        full_config["train_gap"] = get_avg_interval_size(pl_results['train'])
                        full_config["val_gap"] = get_avg_interval_size(pl_results['val'])
                        full_config["test_gap"] = get_avg_interval_size(pl_results['test'])
                        results.append(full_config)

    df = pd.DataFrame(results)
    df.to_csv(f"{args.name}.csv", index=False)
    logger.info(f"Results saved to {args.name}.csv")
    print(df.head())


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Interval Learning Experiments")
    parser.add_argument("--name", type=str, default="experiment_results", help="Filename for the output CSV.")
    parser.add_argument("--num_seed", type=int, default=10, help="Number of random seeds to run.")
    parser.add_argument("--data_names", nargs="+", type=str, default=["abalone", "concrete"], help="List of datasets to use.")
    
    # Interval Generation
    parser.add_argument("--q_max", nargs="+", type=int, default=[30], help="Maximum interval size.")
    parser.add_argument("--q_min", nargs="+", type=int, default=[0], help="Minimum interval size.")
    parser.add_argument("--p_max", nargs="+", type=float, default=[1.0], help="Maximum p-value for interval generation.")
    parser.add_argument("--p_min", nargs="+", type=float, default=[0.0], help="Minimum p-value for interval generation.")
    parser.add_argument("--interval_padding_scale", nargs="+", type=float, default=[0.0], help="Scale for padding the interval.")

    # Training Hyperparameters
    parser.add_argument("--lr", nargs="+", type=float, default=[0.001], help="Learning rate(s).")
    parser.add_argument("--num_epochs", nargs="+", type=int, default=[50], help="Number of training epochs.")
    parser.add_argument("--base_loss", nargs="+", type=str, default=["l1"], choices=["l1", "l2"], help="Base loss function.")
    parser.add_argument("--method", nargs="+", type=str, default=["projection"], help="Training method.")
    parser.add_argument("--hidden_size", nargs="+", type=int, default=[20, 30, 10], help="Hidden layer sizes for MLP.")
    
    # Special Methods
    parser.add_argument("--use_lip_mlp", nargs="+", type=str, default=["None"], help="Methods to use LipMLP for ('PL', 'projection').")
    parser.add_argument("--lip_constant", nargs="+", type=float, default=[10.0], help="Lipschitz constant for LipMLP.")
    parser.add_argument("--k", nargs="+", type=int, default=[5], help="Number of models for pseudo-labeling (PL) methods.")
    
    # Experiment Control
    parser.add_argument("--experiment_type", nargs="+", type=str, default=["test_MAE"], choices=["test_MAE", "interval_size"])
    parser.add_argument("--y_scale", type=float, default=None, help="Value to scale normalized targets by.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)