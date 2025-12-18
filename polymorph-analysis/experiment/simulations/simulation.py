
import numpy as np
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
from collections import defaultdict
import pprint
pp = pprint.PrettyPrinter(indent=1)
np.set_printoptions(suppress=4, precision=3)
# import phase_diagram

INITIAL_VOLUME = 1  # Volume of solvent at the experiment start. Unitless
INITIAL_MOLES = 1   # Moles of compound at the experiment start. Unitless
EVAPORATION_RATE = 0.001 # decrease in volume each timestep
DURATION = 1        # Duration of experiment. Unitless
KBT = 1             # Boltzmann constant * Temperature. Unitless

# set up x axis
TIMESTEP = EVAPORATION_RATE # so that the experiment finishes when evaporation is complete
TIMEPOINTS = np.linspace(0,DURATION, int(1/TIMESTEP))[:-1] # ignore last point when volume = 0

CMAP = 'autumn' # nice red-orange-yellow color for each polymorph

colors = ['red', 'orange', 'yellow', 'purple', 'green', 'gray']


def run_simulation(solvent_ratios, polymorphs):

    """
    solvent_ratios: list -> list of 3 floats that sum to 1. Represents the fraction of each solvent used
    polymorphs: dict -> dictionary containing dictionary for each polymorph. Each polymorph dictionary contains:
        'mean': list -> list of 3 floats that sum to 1. Represents the solvent fractions that achieve maximum solubility
        'cov': list -> list of 3 floats. Represents the covariance of gaussian distribution describing solubility at different solvent fractions
        'scale': float -> scales solubility at each point by this number.
        'nucleation_size': float. Represents the initial size of a freshly nucleated crystal, relative to the number of moles in solution
        'growth_rate': float. Represents intrinsic factors affecting crystal growth, such as energy gain from forming new phase
    """

    # solution parameters that change over time
    volume = INITIAL_VOLUME
    moles_in_solution = INITIAL_MOLES
    crystallised_moles = 0

    #dictionaries to hold results
    polymorph_results = {pname: defaultdict(list) for pname in polymorphs.keys()}
    solution_results = defaultdict(list)

    # Calculate the crystallisation barrier for each polymorph
    # this is based on energy barrier under the set crystallisation conditions
    # assumption is that the barrier is highest at 'mean' and decreases with 'covariance'. 
    # the absolute barrier height is modified by the constant 'barrier' value.
    # The higher the barrier, the less likely the polymorph
    # Absolute likelihood is calculated when compound concentration is calculated
    for k, v in polymorphs.items():
        polymorphs[k]['barrier_constant'] =  (v['interfacial_energy']**3)*(v['molar_volume']**2)
        print(solvent_ratios, v['mean'])
        polymorphs[k]['max_concentration'] =  multivariate_normal.pdf(solvent_ratios, mean=v['mean'], cov=v['cov'])*v['saturation_scale'] 
        # print(k, '\t' 'barrier_constant', polymorphs[k]['barrier_constant'])
        # print(k, '\t', 'max_concentration',polymorphs[k]['max_concentration'])
    for idx, time in enumerate(TIMEPOINTS):
        # calculate new solution volume
        volume = max(volume-EVAPORATION_RATE, 0)            

        #calculate new solution concentration
        if volume > 0 and moles_in_solution > 0:
            concentration = moles_in_solution / volume
        else:
            concentration = 0
        # print(concentration)

        # check progress of each polymorph at this solution concentration
        for k, v in polymorphs.items():
            # sum of all current polymorph crystal sizes
            crystallised_moles = sum([sum(v['crystal_sizes']) for v in polymorph_results.values()])
            # calculate remaining moles in solution
            moles_in_solution = INITIAL_MOLES - crystallised_moles 
            if concentration > 0.0001:      
                # increase size of all existing crystals          
                if len(polymorph_results[k]['crystal_sizes']) > 0:
                    for jdx, _ in enumerate(polymorph_results[k]['crystal_sizes']):
                        # increase is a function of solution saturation and growth rate
                        new_size = polymorph_results[k]['crystal_sizes'][jdx] * (1+concentration*v['growth_constant'])
                        growth_amount = new_size - polymorph_results[k]['crystal_sizes'][jdx]
                        actual_growth_amount = min(growth_amount, moles_in_solution)
                        polymorph_results[k]['crystal_sizes'][jdx] += actual_growth_amount
                        moles_in_solution -= actual_growth_amount
                        crystallised_moles += actual_growth_amount
                        if volume > 0 and moles_in_solution > 0:
                            concentration = moles_in_solution / volume
                            if concentration < 0.0001:
                                concentration = 0
                        else:
                            concentration = 0
                # saturation = solution con / solubility of this polymorph with this ratio of solvents
                polymorph_results[k]['saturation_ratio'].append(concentration/v['max_concentration'])

                if polymorph_results[k]['saturation_ratio'][idx] > 1:
                    polymorph_results[k]['saturation_ratio_ln^2'].append(np.log(polymorph_results[k]['saturation_ratio'][idx])**2)
                    polymorph_results[k]['barrier'].append(v['barrier_constant']/polymorph_results[k]['saturation_ratio_ln^2'][idx])
                    polymorph_results[k]['rate'].append(v['rate_constant']*np.exp(-polymorph_results[k]['barrier'][idx])*TIMESTEP)
                else:
                    polymorph_results[k]['saturation_ratio_ln^2'].append(0)
                    polymorph_results[k]['barrier'].append(0)
                    polymorph_results[k]['rate'].append(0)
                    
                polymorph_results[k]['probability'].append(polymorph_results[k]['rate'][idx]*np.exp(-polymorph_results[k]['rate'][idx]))
                polymorph_results[k]['probability (%)'].append(polymorph_results[k]['rate'][idx]*100)

                rand = np.random.random() # random value between 0 and 1

                
                # nucleation occurs if the crystallisation probability is greater than the random value
                polymorph_results[k]['nucleation_event'].append(polymorph_results[k]['probability'][idx]>rand)

                if polymorph_results[k]['nucleation_event'][idx]:
                    # if nucleation occurs, add a new crystal of this polymorph with a set size
                    polymorph_results[k]['crystal_sizes'].append(INITIAL_MOLES*v['nucleation_size'])
                    # note the time of crystallisation for plotting
                    polymorph_results[k]['crystallisation_times'].append(time)
                    # crystallised moles has now increased by the size of this new crystal
                    crystallised_moles += v['nucleation_size']
            else:
                #if concentration is 0, then these parameters are 0 by default 
                polymorph_results[k]['saturation_ratio'].append(0)
                polymorph_results[k]['saturation_ratio_ln'].append(0)
                polymorph_results[k]['barrier'].append(0)
                polymorph_results[k]['rate'].append(0)
                polymorph_results[k]['saturation'].append(0)
                polymorph_results[k]['probability'].append(0)
                polymorph_results[k]['probability (%)'].append(0)
                polymorph_results[k]['nucleation_event'].append(False)
            # update crystal moles regardless of solution concentration

            # for z in ['saturation_ratio', 'saturation_ratio_ln^2', 'barrier', 'rate', 'probability']:
            #     print(k,  z, polymorph_results[k][z][0])
            polymorph_results[k]['crystallised_moles'].append(sum(polymorph_results[k]['crystal_sizes']))
        #total crystallised moles is the sum of all moles of each crystal in each polymorph        
        crystallised_moles = sum([sum(v['crystal_sizes']) for v in polymorph_results.values()])
        # calculate remaining moles in solution
        moles_in_solution = INITIAL_MOLES - crystallised_moles 
        
        #update solution parameters
        solution_results['volume'].append(volume)
        solution_results['concentration'].append(concentration)
        solution_results['moles_in_solution'].append(moles_in_solution)
        solution_results['crystallised_moles'].append(crystallised_moles)
        sum_of_initial_probabilities = sum(polymorph_results[i]['probability'][0] for i in polymorphs.keys())
        theoretical_probabilities = {k:(polymorph_results[k]['probability'][0]/sum_of_initial_probabilities) for k, v in polymorphs.items()}
        # print("sum:", sum_of_initial_probabilities)
        # print("probs:", theoretical_probabilities)
    return polymorph_results, solution_results


def plot_one_reaction(investiged_point, polymorphs, polymorph_results, solution_results):
    fig = plt.figure(figsize=(10,10))

    ax = fig.add_subplot(211)
    p = ['{:.2f}'.format(i) for i in investiged_point]
    ax.set_title(f"Simulation of crystallisation and solution conditions at \nsolvent ratios: {p} for polymorphs {list(polymorphs.keys())}")
    
    solution_plots = []

    names = ['volume', 'concentration', 'crystallised_moles', 'moles_in_solution']
    colors = [(0.1,0.1,0.1), (0.4,0.4,0.4),( 0.1,0.1,0.1), (0.4,0.4,0.4)]
    styles = ['solid', 'solid', 'dashed', 'dashed']
    solution_labels = ['solution volume', 'solution concentration', 'total crystallised fraction', 'total uncrystallised fraction']

    for name, color, style, label in zip(names, colors, styles, solution_labels):
        plot, = ax.plot(TIMEPOINTS, solution_results[name], c=color, linestyle=style, label=label)
        solution_plots.append(plot)

    solution_legend = plt.legend(solution_plots, solution_labels, loc=2)    
    plt.gca().add_artist(solution_legend)

    names = polymorphs.keys()
    colors = [plt.get_cmap(CMAP)(i/len(names), alpha=0.9) for i in range(len(names))]
    to_plot = ['crystallised_moles', 'probability (%)']
    styles = ['solid', 'dashed', 'dashdot', 'dotted']
    
    crystal_growth_plots = []
    crystal_growth_labels = []

    nucleation_plots = []
    nucleation_labels = []
    colors = ['red', 'orange', 'yellow', 'purple', 'green', 'gray']

    for idx, (name, color) in enumerate(zip(names, colors)):
        for data, style in zip(to_plot, styles):
            plot, = ax.plot(TIMEPOINTS, polymorph_results[name][data], linestyle=style, c=color)#,label=f'{name}: {data}')
            crystal_growth_plots.append(plot)
            crystal_growth_labels.append(f'{name}: {data}')
        plot = ax.scatter(polymorph_results[name]['crystallisation_times'],[0.5 for _ in polymorph_results[name]['crystallisation_times']], color=color)
        nucleation_plots.append(plot)
        nucleation_labels.append(f'{name} nucleation')

    polymorph_legend = plt.legend(crystal_growth_plots, crystal_growth_labels, loc=1)    
    plt.gca().add_artist(polymorph_legend)

    nucleation_legend = plt.legend(nucleation_plots, nucleation_labels, loc='lower right')    
    plt.gca().add_artist(nucleation_legend)

    ax.set_xlabel('time')
    ax.set_ylabel('normalised variable')
    # sum_of_solubilities = sum([i['rate_constant']*i['barrier_constant']/i['solubility'] for i in polymorphs.values()])
    sum_of_initial_probabilities = sum(polymorph_results[i]['probability'][0] for i in polymorphs.keys())
    theoretical_probabilities = {k:(polymorph_results[k]['probability'][0]/sum_of_initial_probabilities) for k, v in polymorphs.items()}

    ax2 = fig.add_subplot(223)
    ax2.set_title(f'Theoretical proportion of each polymorph\nat this solvent combination')
    ax2.pie(theoretical_probabilities.values(),labels=theoretical_probabilities.keys(), colors=colors,autopct='%1.1f%%')
    ax3 = fig.add_subplot(224)
    ax3.set_title(f'Simulated final proportion of each\npolymorph at this combination in this run')
    ax3.pie(final_proportions.values(),labels=final_proportions.keys(), colors=colors,autopct='%1.1f%%', normalize=True)
    plt.tight_layout()
    return fig

def run_full_xp(n_iteration, n_selected_per_iteration, n_sampling, init_X):
    X = init_X
    all_info = []
    for solvents in X:
        res = run_simulation(solvents, polymorphs)[0]
        ratios = {k:np.array(v['crystallised_moles'][-1]) for k, v in res.items()}
        all_info.append(ratios)
    return all_info

def generate_random_X(n_samples):
    return np.random.dirichlet([1,1,1],n_samples)

def generate_pct_marker_sections(pcts):

    r1 = 0
    r2 = 0
    xys = []
    for  pct in pcts:
        r2 += pct 
        x = np.cos(2 * np.pi * np.linspace(r1,r2))
        y = np.sin(2 * np.pi * np.linspace(r1,r2))
        xy = np.row_stack([[0, 0], np.column_stack([x, y])])
        r1 += pct
        xys.append(xy.copy())
    return xys

def get_all_marker_sections(uncertainty_all_info):
    all_markers = []
    for point in uncertainty_all_info:
        all_markers.append(generate_pct_marker_sections(point.values()))
    return all_markers

def normalise_proportions(proportions):
    if sum(proportions.values()) < 1:
        proportions['uncrystallised'] = INITIAL_MOLES-sum(proportions.values())
    return proportions

if __name__ == '__main__':
    import json
    import os
    seed = 1
    print(f'Random Seed: {seed}')
    np.random.seed(seed)
    phasemap_resolution = 50
    configfile = '/mnt/d/projects/Polymorph/simulations/1701/exp_config.json'
    config = json.load(open(configfile))
    polymorphs = config['simulation']
    # polymorphs = json.load(open('5-polymorphs.json', 'r'))
    N_ITERATION = 2
    N_SELECTED= 10
    N_SAMPLING = 1000
    N_START = 2
    all_points = generate_random_X(N_START)
    print('Phase data:')
    # pp.pprint(polymorphs)
    all_data = []
    outdir = './simulations/0.333'
    os.makedirs(outdir, exist_ok=True)
    all_points = [[1/3,1/3,1/3] for i in range(10)]
    for idx, investiged_point in enumerate(all_points):
        pp.pprint('Point investigated: ({:.2f},{:.2f},{:.2f})'.format(*investiged_point))

        polymorph_results, solution_results = run_simulation(investiged_point, polymorphs)
        final_proportions = {k:v['crystallised_moles'][-1]/INITIAL_MOLES for k, v in polymorph_results.items()}
        final_proportions = normalise_proportions(final_proportions)
        fig= plot_one_reaction(investiged_point, polymorphs, polymorph_results, solution_results)
        outname = f'{idx}.png'
        save_name = os.path.join(outdir, outname)
        fig.axes[0].set_ylim([0,1.5])
        plt.savefig(save_name)
        all_data.append(final_proportions)
        plt.close()

    # all_markers = get_all_marker_sections(all_data)
    # print(all_data)

    # data = phase_diagram.generate_phasemap_data(polymorphs, resolution=phasemap_resolution, include_combined=True)
    # figs = phase_diagram.plot_data(data, np.array(all_points), phasemap_resolution, markers=all_markers, show_favoured=True)
    # figs[0].suptitle(f'Heatmap of polymorph probability at different solvent ratios and\n \
    #     results of simulated crystallisation experiments at different solvent ratios\n \
    #     n = {N_START}, seed = {seed}'  )
    # save_name = os.path.join(outdir, 'phase_data.png')

    # plt.savefig(save_name)
    # r = []
    # for exp in all_data:
    #     r.append(exp['R'])
    #     r = []
    # for exp in all_data:
    #     r.append(exp['R'])
    # print(r)
    # print(np.mean(r))
    # plt.show()
    # plt.close('all')
    # plt.title('violin of experiments with final red fraction for 100 experiments')
    # plt.violinplot(r)
    # plt.show()