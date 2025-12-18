from scipy.stats import multivariate_normal
import os
import json
from botorch import fit_gpytorch_model
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.acquisition.objective import ScalarizedObjective
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.sampling import sample_simplex

from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.acquisition.monte_carlo import qExpectedImprovement, qNoisyExpectedImprovement

import numpy as np
import torch
import matplotlib.pyplot as plt

import scipy as sp
from scipy.stats import norm
from scipy.stats import multivariate_normal
from scipy.stats import linregress

from pprint import pprint
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

np.set_printoptions(precision=2, suppress=True)

def to_np(X):
    return X.cpu().detach().numpy().T

def random(batchsize, x_dimensions=1):
    return np.random.uniform(0,np.pi*2,(batchsize, x_dimensions))

def plot_generation_2d(all_xs, all_ys, objective, prediction, variance, error, y_dimensions, meshgrid,  show=False, outpath=None):

    fig, axes = plt.subplots(2,2*y_dimensions, figsize=(8*y_dimensions,10))
    exp_name, gen = os.path.split(outpath)
    k, v, n = *exp_name.split('-')[1:], ''.join(gen.split('.')[0][3:])
    fig.suptitle(f'{k}: {v}\nGeneration {n}')
    headers = [['objective', 'prediction'], ['variance', 'error']]
    for idx in range(y_dimensions):
        for jdx, row in enumerate(headers):
            for kdx, name in enumerate(row):
                data = eval(f"{name}.T[idx]")
                im = axes[jdx, idx*2+kdx].tricontourf(*meshgrid.T, data, levels=14, cmap='coolwarm')
                axes[jdx, idx*2+kdx].tricontour(*meshgrid.T, data, levels=14, linewidths=0.5, linestyles='solid', colors='k')
                axes[jdx, idx*2+kdx].set_title(f'Y{idx}\n{name} heatmap')
                for ldx, (xs, ys) in enumerate(zip(all_xs, all_ys)):
                    axes[jdx, idx*2+kdx].scatter(*xs.T, edgecolor='k', label= f"Generation {ldx+1}")
                axes[jdx, idx*2+kdx].set_aspect('equal')
                fig.colorbar(im, ax=axes[jdx, idx*2+kdx], location='bottom')
                # axes[jdx, idx*2+kdx].colorbar(data) #THIS LINE
    if outpath:
        plt.savefig(outpath)
    if show:
        plt.show()
    plt.close('all')

def plot_generation_1d(all_xs, all_ys, objective, posterior, variance, error, meshgrid, show=False, outpath=None):

    lower = to_np(posterior.mvn.confidence_region()[0])
    upper = to_np(posterior.mvn.confidence_region()[1])
    mean = to_np(posterior.mean).squeeze()

    fig = plt.figure(figsize=(16,8))

    gs = fig.add_gridspec(3,1)
    ax1 = fig.add_subplot(gs[0,0])
    ax1_ = ax1.twinx()
    ax1.plot(meshgrid, variance, color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_ylabel('Variance')
    ax1_.plot(meshgrid, error, color='r')
    ax1_.tick_params(axis='y', labelcolor='r')
    ax1_.set_ylabel('Error')

    ax2 = fig.add_subplot(gs[1:,0])
    ax2.set_ylim(-2,2)

    ax2.plot(meshgrid, mean, label='Prediction')
    ax2.plot(meshgrid, objective, c='k', label='objective')
    ax2.fill_between(meshgrid, lower,upper, alpha=0.1, label="Variance")

    for idx, (xs, ys) in enumerate(zip(all_xs, all_ys)):
        ax2.scatter(xs, ys, label= f"Generation {idx+1}")
    ax2.legend(loc=1)

    if outpath:
        plt.savefig(outpath)
    if show:
        plt.show()
    plt.close('all')

def plot_error_change(variances, errors, outpath=None):
    fig, axes = plt.subplots(2, variances.shape[1], figsize=(12,8))
    fig = plt.figure(figsize=(16,8))

    gs = fig.add_gridspec(2,variances.shape[1])

    for idx, (variance, error) in enumerate(zip(variances.T, errors.T)):
        ax1 = fig.add_subplot(gs[0,idx])
        ax1.plot(np.log(error), color='r')
        ax1.set_title(f'y{idx} error')
        ax1.tick_params(axis='y')
        ax1.set_ylabel('Error (log)')
        ax1.set_xlabel('Generation')
        ax1.annotate("Initial error: {:.3f}".format(error[0]), 
                xy=(0, np.log(error[0])), xycoords='data',
                xytext= (0.2,0.95), textcoords='axes fraction',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
        ax1.annotate("Final error: {:.3f}".format(error[-1]), 
                xy=(params['generations']-1, np.log(error[-1])), xycoords='data',
                xytext= (0.5,0.05), textcoords='axes fraction',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

        ax2 = fig.add_subplot(gs[1,idx])
        ax2.plot(np.log(variance), color='b')
        ax2.tick_params(axis='y')
        ax2.set_title(f'y{idx} variance')
        ax2.set_ylabel('Variance  (log)')
        ax2.set_xlabel('Generation')
        ax2.annotate("Initial variance: {:.3f}".format(variance[0]), 
            xy=(0, np.log(variance[0])), xycoords='data',
            xytext= (0.2,0.95), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
        ax2.annotate("Final variance: {:.3f}".format(variance[-1]), 
            xy=(params['generations']-1, np.log(variance[-1])), xycoords='data',
            xytext= (0.5,0.05), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

    plt.tight_layout()
    if outpath:
        plt.savefig(outpath)
    plt.close('all')

def plot_best(best_ys, outpath=None):
    fig, axes = plt.subplots(1, best_ys.shape[1], figsize=(12,4))
    for idx, (ax, y_dim) in enumerate(zip(fig.axes, best_ys.T)):
        ax.plot(y_dim)
        ax.set_xlabel('Generation number')
        ax.set_ylabel('Best score')
        ax.set_title(f'Best scores for y{idx}')
    plt.tight_layout()
    
    if outpath:
        plt.savefig(outpath)
    plt.close('all')

def integrated_variance(x1, x2, model):
    posterior = model.posterior(torch.tensor([[x1, x2]]).to(device='cuda'))
    var = to_np(posterior.variance)[0][0]
    return var

def integrated_error(x1, x2, model, obj_params):
    posterior = model.posterior(torch.tensor([[x1, x2]]).to(device='cuda'))
    mean = to_np(posterior.mean).squeeze()
    obj = obj_func(np.array([[x1, x2]]), obj_params).squeeze()
    return abs(mean-obj)

def fit_model(all_xs, all_ys):
    all_xs = np.concatenate(all_xs)
    all_ys = np.concatenate(all_ys)

    X = torch.tensor(all_xs).cuda()
    Y = torch.tensor(all_ys).cuda()

    ###fit model
    model = SingleTaskGP(X, Y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)
    return model

def qNIPV(model, bounds, params):
    weights = sample_simplex(params['y_dimensions']).cuda().double().squeeze()
    objective = ScalarizedObjective(weights)
    mc_points = torch.tensor(np.random.uniform(0, np.pi*2,(params['mc_points'], params['x_dimensions']))).cuda()
    acq_func = qNegIntegratedPosteriorVariance(
        model=model,
        mc_points = mc_points,
        objective=objective
        )
    
    X, _ = optimize_acqf(
        acq_function=acq_func,
        bounds= bounds,
        q=params['batch_size'],
        num_restarts=params['num_restart'],
        raw_samples=params['raw_samples'], 
        options=   {"batch_limit": params['batch_limit'], 
                    "maxiter": params['maxiter'], 
                    "nonnegative": False},
        sequential=False
        )
    xs = to_np(X.T).squeeze()
    return xs


def get_data(meshgrid, model, y_dimensions, resolution):

    # operations in cuda done in batch

    predictions = np.empty((0, y_dimensions))
    variances = np.empty((0, y_dimensions))

    batch_size = resolution
    batches = int(meshgrid.shape[0] / batch_size)
    for batch in range(batches):
        coords = meshgrid[batch*batch_size:(batch+1)*batch_size]
        posterior = model.posterior(torch.tensor(coords).to(device='cuda'))
        prediction = to_np(posterior.mean.T).squeeze()
        variance = to_np(posterior.variance.T).squeeze()
        predictions = np.append(predictions, prediction, axis=0)
        variances = np.append(variances, variance, axis=0)
    return predictions, variances

# bunch of functions to simulate an arbitrary objective function
def obj_func(x, y_dimensions, obj_params, verbose=False):
    y = np.array([np.sin(x[:,0])-np.cos(x[:,1])])
    for y_dim in range(y_dimensions-1):
        y = np.append(y, [np.sin(x[:,0])], axis=0)
    for idx, (rand_means, rand_scale, rand_vars) in enumerate(obj_params):
        if verbose:
            print(f"Calculating objective {idx+1} of {y_dimensions}")
        for jdx, (mean, sign, var) in enumerate(zip(rand_means, rand_scale, rand_vars)):
            if verbose:
                print(f"    Calculating Gaussian {jdx+1} of {len(rand_means)}")
            modifier =  sign*multivariate_normal.cdf(x, mean, var)
            y[idx] += modifier
    return y.T

def obj_func_noisy(x, y_dimensions, obj_params, noise=0.05):
    y = obj_func(x, y_dimensions, obj_params)
    y += np.random.normal(0, noise, y.shape)
    return y

def get_objective_parameters(params):
    obj_params =  []
    np.random.seed(params['seed2'])
    for idx in range(params['y_dimensions']):
        rand_means  = random(params['complexity'], params['x_dimensions']) # mean
        rand_scale = np.random.uniform(3,-3, params['complexity']) # scale
        rand_vars = np.random.uniform(0,1, (params['complexity'],params['x_dimensions'])) # variance   
        obj_params.append([rand_means, rand_scale, rand_vars])
    return obj_params


def get_new_xs(idx, params, bounds=None, model=None):
    if idx == 0:
        xs = random(params['batch_size'], params['x_dimensions'])
    else:
        if params['acquisition_function'] == 'random':
            xs =random(params['batch_size'], params['x_dimensions'])
        elif params['acquisition_function'] == 'qNIPV':
            xs = qNIPV(model, bounds, params)
    return xs


def plot(all_xs, all_ys, objectives, prediction, variance, error, params, meshgrid=None, outpath=None):
    if params['x_dimensions'] == 1:
        plot_generation_1d(all_xs, all_ys, objectives, prediction, variance, error, meshgrid=meshgrid, outpath=outpath)
    elif params['x_dimensions'] == 2:
        plot_generation_2d(all_xs, all_ys, objectives, prediction, variance, error, params['y_dimensions'], meshgrid=meshgrid, outpath=outpath)
    else:
        pass

def main(params, outdir='./exp-1', meshgrid = None, obj_params = None, objectives= None):

    # min and max xs    
    bounds = torch.stack([torch.ones(params['x_dimensions'])*params['min_x'], torch.ones(params['x_dimensions'])*params['max_x']]).cuda()

    if meshgrid is None:
        linspace = np.linspace(params['min_x'],params['max_x'], params['resolution']) # x values for objective function
        xs = np.meshgrid(*[linspace]*params['x_dimensions'])
        meshgrid = np.dstack([x.flatten() for x in xs]).squeeze()
    if obj_params is None:
        obj_params = get_objective_parameters(params)
    if objectives is None:
        print(f"Constructing objectives (x{params['y_dimensions']}).")
        print(f"Resolution = {meshgrid.shape[0]} points per objective.") 
        objectives = obj_func(meshgrid, params['y_dimensions'], obj_params, verbose=True) # y values for objective function 

    # data to collect
    variances = np.empty((0, params['y_dimensions']))
    errors = np.empty((0, params['y_dimensions']))
    all_xs = np.empty((0,params['batch_size'], params['x_dimensions']))
    all_ys = np.empty((0,params['batch_size'], params['y_dimensions']))
    best_ys = np.empty((0, params['y_dimensions']))

    #saving
    os.makedirs(outdir, exist_ok=True)
    json.dump(params, open(os.path.join(outdir, 'params.json'), 'w'), indent=1)

    # set seed for reproducibility
    np.random.seed(params['seed1'])
    for idx in range(0,params['generations']):
        print(f"Generation: {idx}")
        ## get_new_points based on model

        xs = get_new_xs(idx, params, bounds, model)
        ys = obj_func_noisy(xs, params['y_dimensions'], obj_params)

        all_xs = np.append(all_xs, [xs], axis=0)
        all_ys = np.append(all_ys, [ys], axis=0)
        
        this_best = ys.max(axis=0)
        if idx > 0:
            this_best = np.array([i if i > j else j for i, j  in zip(best_ys[-1], this_best)])
        best_ys = np.append(best_ys, [this_best], axis=0)
            
        model = fit_model(all_xs, all_ys)
        
        prediction, variance = get_data(meshgrid, model, params['y_dimensions'], params['resolution'])
        error = abs(prediction-objectives)
        outpath = os.path.join(outdir, f'gen{idx}.png')

        plot(all_xs, all_ys, objectives, prediction, variance, error, params, meshgrid=meshgrid, outpath=outpath)

        variances = np.append(variances, [variance.mean(axis=0)], axis=0)
        errors = np.append(errors, [error.mean(axis=0)], axis=0)

    name = outdir.split('-')[-1]
    outpath = os.path.join(outdir, f'{name}_variance_error.png')
    plot_error_change(variances, errors, outpath)
    outpath = os.path.join(outdir, f'{name}_improvement.png')
    plot_best(best_ys, outpath)

    return errors, variances

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument('-o', '--outdir', default='./')
    parser.add_argument('-b', '--batch_size', default=20, type=int)
    parser.add_argument('-m', '--mc_points', default=32, type=int)
    parser.add_argument('-n', '--noise', default=0.05, type=float)
    parser.add_argument('-r', '--num_restart', default=20, type=int)
    parser.add_argument('-s', '--raw_samples', default=20, type=int)
    parser.add_argument('-l', '--batch_limit', default=20, type=int)
    parser.add_argument('-i', '--maxiter', default=20, type=int)
    parser.add_argument('-g', '--generations', default=10, type=int)
    parser.add_argument('-a', '--acquisition_function', default='qNIPV')
    parser.add_argument('--min_x', default=0, type=int)
    parser.add_argument('--max_x', default=np.pi*2, type=int)
    parser.add_argument('-x', '--x_dimensions', default=4, type=int)
    parser.add_argument('-y', '--y_dimensions', default=3, type=int)
    parser.add_argument('-c', '--complexity', default=10, type=int)

    parser.add_argument('-p', '--params', default='', type=str)
    parser.add_argument('--resolution', default=6, type=int)
    parser.add_argument('--seed1', default=1701, type=int)
    parser.add_argument('--seed2', default=1701, type=int)
    parser.add_argument('--rootdir', default='Z:\group\Edward Lee\Projects\polymorph cracker\code\polymorph-analysis-plots')


    args = parser.parse_args()

    if args.params:
        params = json.read(open(args.params, 'r'))
    else:
        params = {
            'batch_size': args.batch_size,
            'mc_points': args.mc_points,
            'num_restart': args.num_restart,
            'raw_samples': args.raw_samples,
            'batch_limit': args.batch_limit,
            'maxiter': args.maxiter, 
            'generations': args.generations,
            'seed1':args.seed1,
            'seed2':args.seed2,
            'min_x': args.min_x,
            'max_x': args.max_x,
            'x_dimensions':args.x_dimensions,
            'y_dimensions':args.y_dimensions,
            'complexity':args.complexity,
            'acquisition_function':args.acquisition_function,
            'acquisition_function':args.acquisition_function,
            'noise':args.noise,
            'resolution':args.resolution
            }

    # modified parameters to iterate through
    test_params = [('acquisition_function', 'random'), ('acquisition_function', 'qNIPV')]
    # test_params = [('batch_size', 5), ('batch_size', 10), ('batch_size', 20), ('batch_size', 25)]
    # test_params = [('generations', 20), ('generations', 10), ('generations', 5), ('generations', 4)]
    test_params = [('noise', 0), ('noise', 0.05), ('noise', 0.1), ('noise', 0.25)]
 

    # resolutions = [50, 20, 10, 5]
    # parameters to define the objective function
    obj_params = get_objective_parameters(params) 


    # construction of n dimensional meshgrid
    linspace = np.linspace(params['min_x'],params['max_x'], params['resolution']) 
    xs = np.meshgrid(*[linspace]*params['x_dimensions'])
    meshgrid = np.dstack([x.flatten() for x in xs]).squeeze()

    # objective evaluated at each coordinate on the meshgrid. True response.
    objectives = obj_func(meshgrid, params['y_dimensions'], obj_params, verbose=True) 
    
    # meshgrid = None
    # obj_params = None
    # objectives = None

    df_var = pd.DataFrame() # dataframe of variances (from posterior model)
    df_err = pd.DataFrame() # dataframe of errors (difference between posterior mean and true response)

    all_col_names = []
    # iterate through modified params
    for idx, (k, v) in enumerate(test_params):
        print(f'{k}: {v}')
        # copy original parameter dictionary, name the experiment
        new_params, exp_name = dict(params), f'{args.outdir}-{k}' 
        # update copied dict with new params. update experiment name based on experiment
        if k != 'baseline':
            new_params[k], exp_name = v, exp_name+f'-{v}'
        # new_params['resolution'] = r
        outdir = os.path.join(args.rootdir, args.outdir, exp_name) # define location to save data
        #run the optimisation base on parameters
        errors, variances = main(new_params, outdir, meshgrid, obj_params, objectives)
        col_names = []
        for idx, (error, variance) in enumerate(zip(errors.T, variances.T)):
            col_name = f'{k}-{v}-y{idx}'
            df_err = pd.concat([df_err, pd.DataFrame({col_name:list(error)})], axis=1)
            df_var = pd.concat([df_var, pd.DataFrame({col_name:list(variance)})], axis=1)
            col_names.append(col_name)
        all_col_names.append(col_names)
    
    fig = plt.figure(figsize=(12,8))
    gs = fig.add_gridspec(2,params['y_dimensions'])
    linspace =np.linspace(0, params['generations']-1, params['generations']*10, endpoint=True)
    xs = range(params['generations'])

    for idx, (df, df_name)  in enumerate(zip([df_err, df_var], ['error', 'variance'])):
        for y_idx, experiments in enumerate(zip(*all_col_names)):
            ax = fig.add_subplot(gs[idx,y_idx])
            for exp_idx, experiment in enumerate(experiments):
                ys = np.log(df[experiment])
                param, value, y = experiment.split('-')

                fit = np.poly1d(np.polyfit(xs, ys, 1))
                if params['generations'] > 3:
                    fit = np.poly1d(np.polyfit(xs, ys, 3))        
                ax.plot(linspace, fit(linspace), linestyle='dashed')
                
                ax.legend(loc='upper right')
                ax.scatter(xs, ys, label=f'{param}: {value}')
                ax.set_xlabel('Generation')
                ax.set_ylabel('Score (log)')
                ax.set_title(f'{y}: {df_name}')

    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'plots.png'))

    fig = plt.figure(figsize=(params['y_dimensions']*4,len(test_params)*3))
    gs = fig.add_gridspec(len(all_col_names),params['y_dimensions'])

    for y_idx, experiments in enumerate(zip(*all_col_names)):
        for exp_idx, experiment in enumerate(experiments):
            ax = fig.add_subplot(gs[exp_idx,y_idx])
            xs = df_err[experiment]
            ys =df_var[experiment]
            res  = linregress(xs, ys)

            ax.scatter(xs, ys)
            ax.plot(xs, res.intercept + res.slope*xs)
            ax.annotate(f"Slope: y = {res.slope:.2f}x + {res.intercept:.2f}", xy= (0.1,0.9),xycoords='axes fraction')
            ax.annotate(f"R-squared: {res.rvalue**2:.6f}", xy= (0.1,0.85),xycoords='axes fraction')
            ax.set_xlabel('Error')
            ax.set_ylabel('Variance')
            ax.set_title(f'{experiment}')

    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'correlation.png'))

    df_err.to_csv(os.path.join(args.outdir, 'error.csv'))
    df_var.to_csv(os.path.join(args.outdir,'variance.csv'))