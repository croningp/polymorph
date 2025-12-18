import os
import torch
import torch

from botorch.fit import fit_gpytorch_model
from botorch.test_functions import Hartmann

import numpy as np
from scipy.stats import multivariate_normal as mvn


import numpy as np
from matplotlib import pyplot as plt
from botorch.models import FixedNoiseGP, ModelListGP
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

from botorch import fit_gpytorch_model
from botorch.acquisition.monte_carlo import qExpectedImprovement, qNoisyExpectedImprovement
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.exceptions import BadInitialCandidatesWarning

import time
import warnings

from botorch.acquisition.objective import ConstrainedMCObjective

from botorch.optim import optimize_acqf


norm = lambda x: (5*mvn([0,0], [1,1]).pdf(x) - 
                    5*mvn([0,0], [0.25,0.25]).pdf(x) +
                    0.5*mvn([0,0], [0.01,0.01]).pdf(x) +
                    5*mvn([0.25,0.25], [0.25,0.05]).pdf(x))
                                            
exp = lambda x: norm(x) + np.random.normal(-0.01,0.01, x.shape[0])

GRID = np.dstack(np.mgrid[-1:1:.01, -1:1:.01]) 
MIN, MAX = norm(GRID).min(), norm(GRID).max()

print(MIN, MAX)
SCALE = plt.Normalize(MIN, MAX)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.double
SMOKE_TEST = os.environ.get("SMOKE_TEST")


NOISE_SE = 0.5
train_yvar = torch.tensor(NOISE_SE**2, device=device, dtype=dtype)

def scale(x):
    return (x-MIN)/(MAX-MIN)


def generate_initial_data(n=10):
    # generate training data
    # train_x = torch.rand(n, 2, device=device, dtype=dtype)
    train_x = torch.tensor(np.random.uniform(-1,1, [n,2])).cuda()
    train_obj = torch.tensor(exp(train_x.cpu().numpy())).unsqueeze(-1)
    train_con = train_obj
    best_observed_value = train_con.max()

    return train_x, train_obj, train_con, best_observed_value
        
def initialize_model(train_x, train_obj, train_con, state_dict=None):
    # define models for objective and constraint
    model_obj = FixedNoiseGP(train_x, train_obj, train_yvar.expand_as(train_obj)).to(train_x)
    model_con = FixedNoiseGP(train_x, train_con, train_yvar.expand_as(train_con)).to(train_x)
    # combine into a multi-output GP model
    model = ModelListGP(model_obj, model_con)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    # load state dict if it is passed
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return mll, model



def optimize_acqf_and_get_observation(acq_func):
    """Optimizes the acquisition function, and returns a new candidate and a noisy observation."""
    # optimize
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=bounds,
        q=BATCH_SIZE,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,  # used for intialization heuristic
        options={"batch_limit": 5, "maxiter": 200},
    )
    # observe new values 
    new_x = candidates.detach()
    
    new_obj = torch.tensor(exp(new_x.cpu().numpy())).unsqueeze(-1)
    new_con = new_obj
    return new_x, new_obj, new_con


def update_random_observations():
    """Simulates a random policy by taking a the current list of best values observed randomly,
    drawing a new random point, observing its value, and updating the list.
    """
    rand_x = torch.tensor(np.random.uniform(-1,1, [BATCH_SIZE,2])).cuda()
    new_obj = torch.tensor(exp(rand_x.cpu().numpy())).unsqueeze(-1)
    new_con = new_obj
      
    return rand_x, new_obj, new_con


def plot(x, y=None, cmap='coolwarm', ax=None, show=False):
    if ax is None:
        fig, ax = plt.subplots(1,1, figsize=(6,6))
    if y is not None:
        ax.scatter(*x.T, c=y, cmap = 'coolwarm', edgecolor='k', norm=SCALE)
    else:
        ax.scatter(*x.T, edgecolor='k')
    ax.set_aspect('equal')
    if show:
        plt.show()     

def obj_callable(Z):
    return Z[..., 0]


def constraint_callable(Z):
    return Z[..., 1]


# define a feasibility-weighted objective for optimization
constrained_obj = ConstrainedMCObjective(
    objective=obj_callable,
    constraints=[constraint_callable],
)


bounds = torch.tensor([[-1.0] * 2, [1.0] * 2], device=device, dtype=dtype)

BATCH_SIZE = 6 if not SMOKE_TEST else 2
NUM_RESTARTS = 10 if not SMOKE_TEST else 2
RAW_SAMPLES = 512 if not SMOKE_TEST else 32


warnings.filterwarnings('ignore', category=BadInitialCandidatesWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)



N_TRIALS = 3 if not SMOKE_TEST else 2
N_BATCH = 10 if not SMOKE_TEST else 2
MC_SAMPLES = 512 if not SMOKE_TEST else 32


verbose = True

best_observed_all_ei, best_observed_all_nei, best_observed_all_rnd = [], [], []


# average over multiple trials
for trial in range(1, N_TRIALS + 1):
    
    print(f"\nTrial {trial:>2} of {N_TRIALS} ", end="")
    best_observed_ei, best_observed_nei, best_observed_rnd = [], [], []
    all_ei, all_nei, all_rnd = [], [], []

    
    # call helper functions to generate initial training data and initialize model
    train_x_rnd, train_obj_rnd, train_con_rnd, best_observed_value_rnd = generate_initial_data(n=10)
    train_x_ei, train_obj_ei, train_con_ei, best_observed_value_ei = train_x_rnd, train_obj_rnd, train_con_rnd, best_observed_value_rnd
    train_x_nei, train_obj_nei, train_con_nei, best_observed_value_nei = train_x_ei, train_obj_ei, train_con_ei, best_observed_value_rnd
    

    mean_observed_value_rnd = train_con_rnd.mean()
    mean_observed_value_ei = train_con_ei.mean()
    mean_observed_value_nei = train_con_nei.mean()

    mll_ei, model_ei = initialize_model(train_x_ei, train_obj_ei, train_con_ei)
    mll_nei, model_nei = initialize_model(train_x_nei, train_obj_nei, train_con_nei)
    
    best_observed_rnd.append(best_observed_value_rnd)
    best_observed_ei.append(best_observed_value_ei)
    best_observed_nei.append(best_observed_value_nei)

    print(best_observed_value_nei)

    if verbose:
        print(
            "\nBatch 0: best_value (random, qEI, qNEI) = "
            f"({best_observed_value_rnd:>4.2f}, {best_observed_value_ei:>4.2f}, {best_observed_value_nei:>4.2f}), "
            f"\nBatch 0: mean_value (random, qEI, qNEI) = "
            f"({mean_observed_value_rnd:>4.4f}, {mean_observed_value_ei:>4.2f}, {mean_observed_value_nei:>4.4f}), "
                
        )
        fig, axes = plt.subplots(1,3, figsize=(12,6))
        # axes[0].scatter(*GRID.T, c=scale(norm(GRID)))
        # axes[1].scatter(*GRID.T, c=scale(norm(GRID)))
        # axes[2].scatter(*GRID.T, c=scale(norm(GRID)))

        # plot(train_x_rnd.cpu().numpy(), train_con_rnd, ax=axes[0])
        # plot(train_x_ei.cpu().numpy(), train_con_ei, ax=axes[1])
        # plot(train_x_nei.cpu().numpy(), train_con_nei,  ax=axes[2], show=True)
    else:
        print(".", end="")


    

    # run N_BATCH rounds of BayesOpt after the initial random batch
    for iteration in range(1, N_BATCH + 1):    
        t0 = time.time()
        
        # fit the models
        fit_gpytorch_model(mll_ei)
        fit_gpytorch_model(mll_nei)
        
        # define the qEI and qNEI acquisition modules using a QMC sampler
        qmc_sampler = SobolQMCNormalSampler(num_samples=MC_SAMPLES)
        
        # for best_f, we use the best observed noisy values as an approximation
        qEI = qExpectedImprovement(
            model=model_ei, 
            best_f=(train_con_ei.max()),
            sampler=qmc_sampler, 
            objective=constrained_obj,
        )
        
        qNEI = qNoisyExpectedImprovement(
            model=model_nei, 
            X_baseline=train_x_nei,
            sampler=qmc_sampler, 
            objective=constrained_obj,
        )
        
        # optimize and get new observation
        new_x_rnd, new_obj_rnd, new_con_rnd = update_random_observations()
        new_x_ei, new_obj_ei, new_con_ei = optimize_acqf_and_get_observation(qEI)
        new_x_nei, new_obj_nei, new_con_nei = optimize_acqf_and_get_observation(qNEI)

        # update training points
        train_x_rnd = torch.cat([train_x_rnd, new_x_rnd])
        train_obj_rnd = torch.cat([train_obj_rnd, new_obj_rnd])
        train_con_rnd = torch.cat([train_con_rnd, new_con_rnd])

        train_x_ei = torch.cat([train_x_ei, new_x_ei])
        train_obj_ei = torch.cat([train_obj_ei, new_obj_ei])
        train_con_ei = torch.cat([train_con_ei, new_con_ei])

        train_x_nei = torch.cat([train_x_nei, new_x_nei])
        train_obj_nei = torch.cat([train_obj_nei, new_obj_nei])
        train_con_nei = torch.cat([train_con_nei, new_con_nei])

        # update progress
        best_value_rnd = train_con_rnd.max().item()
        best_value_ei = train_con_ei.max().item()
        best_value_nei = train_con_nei.max().item() 

        best_observed_rnd.append(best_value_rnd)
        best_observed_ei.append(best_value_ei)
        best_observed_nei.append(best_value_nei)

        # reinitialize the models so they are ready for fitting on next iteration
        # use the current state dict to speed up fitting
        mll_ei, model_ei = initialize_model(
            train_x_ei, 
            train_obj_ei, 
            train_con_ei, 
            model_ei.state_dict(),
        )
        mll_nei, model_nei = initialize_model(
            train_x_nei, 
            train_obj_nei, 
            train_con_nei, 
            model_nei.state_dict(),
        )
        
        mean_observed_value_rnd = train_con_rnd.mean()
        mean_observed_value_ei = train_con_ei.mean()
        mean_observed_value_nei = train_con_nei.mean()

        t1 = time.time()
        
        if verbose:
            print(
                f"\n\nBatch {iteration:>2}: best_value (random, qEI, qNEI) = "
                f"({best_value_rnd:>4.4f}, {best_value_ei:>4.2f}, {best_value_nei:>4.4f}), "
                f"\nBatch {iteration:>2}: mean_value (random, qEI, qNEI) = "
                f"({mean_observed_value_rnd:>4.4f}, {mean_observed_value_ei:>4.4f}, {mean_observed_value_nei:>4.4f}), "
                f"time = {t1-t0:>4.2f}.", end=""
            )
            # fig, axes = plt.subplots(1,3, figsize=(12,6))
            # axes[0].scatter(*GRID.T, c=scale(norm(GRID)))
            # axes[1].scatter(*GRID.T, c=scale(norm(GRID)))
            # axes[2].scatter(*GRID.T, c=scale(norm(GRID)))

            # plot(new_x_rnd.cpu().numpy(), new_con_rnd, ax=axes[0])
            # plot(new_x_ei.cpu().numpy(), new_con_ei, ax=axes[1])
            # plot(new_x_nei.cpu().numpy(),new_con_nei,  ax=axes[2], show=True)
        else:
            print(".", end="")
    best_observed_all_ei.append(best_observed_ei)
    best_observed_all_nei.append(best_observed_nei)
    best_observed_all_rnd.append(best_observed_rnd)




def ci(y):
    return 1.96 * y.std(axis=0) / np.sqrt(N_TRIALS)


GLOBAL_MAXIMUM = MAX


iters = np.arange(N_BATCH + 1) * BATCH_SIZE
y_ei = np.asarray(best_observed_all_ei)
y_nei = np.asarray(best_observed_all_nei)
y_rnd = np.asarray(best_observed_all_rnd)

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.errorbar(iters, y_rnd.mean(axis=0), yerr=ci(y_rnd), label="random", linewidth=1.5)
ax.errorbar(iters, y_ei.mean(axis=0), yerr=ci(y_ei), label="qEI", linewidth=1.5)
ax.errorbar(iters, y_nei.mean(axis=0), yerr=ci(y_nei), label="qNEI", linewidth=1.5)
plt.plot([0, N_BATCH * BATCH_SIZE], [GLOBAL_MAXIMUM] * 2, 'k', label="true best objective", linewidth=2)

ax.set(xlabel='number of observations (beyond initial points)', ylabel='best objective value')
ax.legend(loc="lower right")
plt.show()