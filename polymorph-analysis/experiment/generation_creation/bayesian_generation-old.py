import os
import json
import numpy as np

import torch

from botorch import fit_gpytorch_model
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.acquisition.objective import ScalarizedObjective
from botorch.acquisition import qExpectedImprovement
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.transforms import unnormalize
from botorch.utils.sampling import sample_simplex

from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood



if __name__ == '__main__':
    import gentools as gtools
else:
    from generation_creation import gentools as gtools

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

def get_bounds(x_dimensions):
    bounds = torch.zeros(2, x_dimensions, **tkwargs)
    bounds[1] = 1
    return bounds

def get_mc_points(x_dimensions, mc_samples):

    mc_points = np.random.dirichlet([1 for _ in range(x_dimensions)],mc_samples)
    mc_points = torch.from_numpy(mc_points).to(device='cuda')
    return mc_points

def normalize_to_one(x):
    sum_x = torch.sum(x, axis=1).reshape(x.shape[0], 1)
    new_x = x / sum_x
    return new_x

def get_final_dimension(x):
    x[:, -1] = 1-x[:,:-1].sum(axis=1)
    return x

def unpack_dataset(dataset):
    res = []
    for exp_dict in dataset.values():   # iterate reactions
        for exp in exp_dict.values():
            res.append(list(exp.values()))
    res = np.array(res)
    res = torch.Tensor(res).to(device='cuda')
    return res

def init_data(input_dataset, scores_dataset):
    X = unpack_dataset(input_dataset)
    Y = unpack_dataset(scores_dataset)

    X = normalize_to_one(X)

    X = X[:Y.shape[0]]
    X = X.to(dtype=torch.float64)
    return X, Y

def get_inequality_constraint(x_dimensions):
    """
    inequality constraints: 
      A list of tuples (dimension indices, coefficients, rhs)
      sum(X[indices[i]] * coefficients[i]) >= rhs

      inequality contraint ensures that -1.0*x[0] + -1.0*x[1] + -1.0*x[2] + ... + 0*x[n] >= -upper_tolerance
                               i.e 1.0*x[0] + 1.0*x[1] + 1.0*x[2] + ... + 0 <= upper_tolerance
      the final dimension is set to 0, then later recalculated to be 1-sum("all other values")
    """
    inequality_constraint = (torch.tensor(range(x_dimensions)).to(device='cuda'), torch.tensor([-1.0]*(x_dimensions-1)+[0.0]).to(device='cuda'),torch.tensor(-1).to(device='cuda'))
    return inequality_constraint

def initialize_model(train_x, train_obj, model=None):
    # define models for objective and constraint
    model = SingleTaskGP(train_x, train_obj, outcome_transform=Standardize(m=train_obj.shape[-1])).cuda()
    mll = ExactMarginalLogLikelihood(model.likelihood, model).cuda()

    return model, mll

def get_acquisition_function(model, x_dimensions, y_dimensions, mc_samples):
    weights = sample_simplex(y_dimensions, **tkwargs).squeeze()
    objective = ScalarizedObjective(weights)
    # set of mc_points used for approximating the integral: NIPV(x)
    # Allows wegithing of regions of X using non-uniform sampling.  
    mc_points = get_mc_points(x_dimensions, mc_samples) 

    sampler = SobolQMCNormalSampler(num_samples=mc_samples)

    acq_func = qNegIntegratedPosteriorVariance(
        model=model,
        mc_points = mc_points,
        sampler=sampler,
        objective = objective
        )

    return acq_func


def optimise_expected_improvement(input_dataset, scores_dataset, config):

    x_dimensions = len(config['experiment']['solvents'])
    y_dimensions = len(config['detectors']['specific']['thing_classes'])

    target = config['strategy']['params']['target']
    target_idx = config['detectors']['specific']['thing_classes'].index(target)

    print("generating for expected improvement")
    print(f"Number of previous reactions: {len(scores_dataset.keys())*config['experiment']['gen_size']}")
    print(f"Input parameters: {x_dimensions} ({config['experiment']['solvents']}).")
    print(f"Output parameters: {y_dimensions} ({config['detectors']['specific']['thing_classes']}).")
    print(f"Target improvement: {target}")

    X, Y = init_data(input_dataset, scores_dataset)
    optimise_Y = Y[:, target_idx].unsqueeze(-1)

    model, mll = initialize_model(X, optimise_Y)
    fit_gpytorch_model(mll).cuda()

    best_Y = optimise_Y.min().cuda()

    mc_samples = torch.tensor(config['strategy']['params']['mc_samples'])
    max_iter = torch.tensor(config['strategy']['params']['max_iter'])
    raw_samples = torch.tensor(config['strategy']['params']['raw_samples'])
    num_restarts = torch.tensor(config['strategy']['params']['num_restarts'])
    gen_size = torch.tensor(config['experiment']['gen_size'])

    sampler = SobolQMCNormalSampler(num_samples=mc_samples).cuda()
    acq_func = qExpectedImprovement(model=model, 
                                    best_f=best_Y, 
                                    sampler=sampler).cuda()
                 
    inequality_constriant = get_inequality_constraint(x_dimensions)
    bounds = get_bounds(x_dimensions).cuda()

    print("Generating Experiments..")
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=bounds,
        q=gen_size,
        num_restarts=num_restarts,
        inequality_constraints = [inequality_constriant],
        raw_samples=raw_samples, 
        options=   {"batch_limit": mc_samples, 
                    "maxiter": max_iter, 
                    "nonnegative": True},
        sequential=False,
        verbose=2
    )
    print(candidates)
    print("Finished generating experiments.")
    new_x =  unnormalize(candidates.detach(), bounds=bounds).cpu().numpy()
    new_x = get_final_dimension(new_x)
    new_x *= config['experiment']['volume']
    return new_x

def optimise_exploration(input_dataset, scores_dataset, config):

    x_dimensions = len(config['experiment']['solvents'])
    y_dimensions = len(config['detectors']['specific']['thing_classes'])

    print(f"Number of previous reactions: {len(scores_dataset.keys())*config['experiment']['gen_size']}")
    print(f"Input parameters: {x_dimensions} ({config['experiment']['solvents']}).")
    print(f"Output parameters: {y_dimensions} ({config['detectors']['specific']['thing_classes']}).")

    X, Y = init_data(input_dataset, scores_dataset)

    model = initialize_model(X, Y)

    mc_samples = config['strategy']['params']['mc_samples']
    acq_func  = get_acquisition_function(model, x_dimensions, y_dimensions, mc_samples)

    inequality_constriant = get_inequality_constraint(x_dimensions)

    # set the min and max values for a each individual input parameter (always [0,1])
    bounds = get_bounds(x_dimensions) 
    print(inequality_constriant)
    print(bounds)
    print("Generating Experiments..")
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=bounds,
        q=config['experiment']['gen_size'],
        num_restarts=config['strategy']['params']['num_restarts'],
        inequality_constraints = [inequality_constriant],
        raw_samples=config['strategy']['params']['raw_samples'], 
        options={"batch_limit": mc_samples, "maxiter": 100, "nonnegative": True},
        sequential=False,
    )
    print("Finished generating experiments.")

    new_x =  unnormalize(candidates.detach(), bounds=bounds).cpu().numpy()
    sys.exit()

    new_x = get_final_dimension(new_x)
    new_x *= config['experiment']['volume']
    return new_x

def create_optimisation_generation(config, input_dataset, scores_dataset):

    distribution = optimise_expected_improvement(input_dataset, scores_dataset, config)
    
    generation = []
    for item in distribution:
        xp = {s:v for s,v in zip(config['experiment']['solvents'], item)}
        generation.append(xp)
    generation = {f"xp_{i+1}": exp for i, exp in enumerate(generation)}
    
    return generation


def create_exploration_generation(config, input_dataset, scores_dataset):

    distribution = optimise_exploration(input_dataset, scores_dataset, config)
    
    generation = []
    for item in distribution:
        xp = {s:v for s,v in zip(config['experiment']['solvents'], item)}
        generation.append(xp)
    generation = {f"xp_{i+1}": exp for i, exp in enumerate(generation)}
    
    return generation

def make_generation(root_dir, optimisation_type='exploration'):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))
    print(optimisation_type)
    if optimisation_type == 'exploration':
        generation = create_exploration_generation(config, input_dataset, scores_dataset)
    elif optimisation_type == 'optimisation':
        generation = create_optimisation_generation(config, input_dataset, scores_dataset)

    return generation

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")

    args = parser.parse_args()
    make_generation(args.root)
