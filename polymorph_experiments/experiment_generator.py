import json
import random
import argparse
import numpy as np
from pathlib import Path
from scipy.stats import dirichlet
from typing import Dict, List, Tuple

# Create a data folder if it doesn't exist already
DATA_FOLDER = Path(".").resolve() / "data"
DATA_FOLDER.mkdir(exist_ok=True)

def write_json(data: Dict, savepath: Path, name: str):
    """Writes a JSON file to disk

    Args:
        data (Dict): Data to write
        savepath (Path): path to save file to
        name (str): Name of the file
    """

    filename = savepath / name
    with open(filename, "w") as fd:
        json.dump(data, fd, indent=4)

def generate_dataset(
    *solvents, volume: int = 1, experiment_total: int = 216
) -> List[List[Tuple[str, int]]]:
    """Generates combinations of X numbered solvents.

    Args:
        solvents (str): Solvents to use
        volume (float): Volume of all the solvents
        experiment_total (int): Total number of experiments to generate

    Returns:
        List[List[Tuple[str, int]]]: List of solvent combinations
    """

    alpha = tuple([1 for _ in solvents])
    distribution = [
        dirichlet.rvs(alpha, 1, np.random)[0] * volume
        for _ in range(experiment_total)
    ]

    xps = []
    for item in distribution:
        xp = {}
        for solvent, volume in zip(solvents, item):
            xp[solvent] = volume
        xps.append(xp)

    return xps

def make_dataset(
    *solvents, volume: int = 1, experiment_total: int = 216
) -> Dict:
    """Creates the dataset to use for the experiment

    Args:
        solvents (str, variable): Solvents to use to build the dataset
        volume (int): Volume of the total solvents. Defaults to 1.
        experiment_total (int): Total number of experiments.
        Defaults to 216.

    Returns:
        Dict: Generated Dataset
    """

    # Normalise and shuffle
    dataset = generate_dataset(
        *solvents, volume=volume, experiment_total=experiment_total
    )
    random.shuffle(dataset)

    # Convert to a dictionary
    return {
        f"xp_{i+1}": exp
        for (i, exp) in enumerate(dataset)
    }

def create_folder(root: Path, folder_name: str) -> Path:
    """Creates a folder, ignoring if it already exists or not

    Args:
        root (Path): Root path
        folder_name (str): Name of the new folder

    Returns:
        Path: New folder path
    """

    path = root / folder_name
    path.mkdir(exist_ok=True)

    return path

def create_experiments(
    xp_folder: Path, dataset: Dict, organic_solvent: float = 1
):
    """Creates all the experiment folders for an experimental run
    Each experiment is saved in it's own folder.

    Args:
        xp_folder (Path): Name of the experiment
        dataset (Dict): Dataset to use to build the experiments
        organic_solvent (float): Volume of the organic. Defaults to 1.
    """

    # Write the dataset to the root of the experiment
    write_json(dataset, xp_folder, "dataset.json")

    # Iterate through each experiment in the dataset
    for i, xp_values in enumerate(dataset.values()):
        # Create an experimental number and folder
        xp_number = f"{i:04d}"
        xp_path = xp_folder / xp_number
        xp_path.mkdir(exist_ok=True)

        # Create the experiment to save to disk
        xp = {"organic": organic_solvent}
        for solvent, volume in xp_values.items():
            xp[solvent] = volume

        # Write to disk
        write_json(xp, xp_path, "experiment.json")

def main():
    """Run script
    """

    # Argument parser for CLI args
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-s", "--solvents",
        nargs="+", required=True, help="Solvents to use"
    )
    parser.add_argument(
        "-n", "--name",
        type=str, required=True, help="Name of the experiment"
    )
    parser.add_argument(
        "-o", "--organic",
        type=float, default=1, help="Volume of organic to include"
    )
    parser.add_argument(
        "-v", "--volume",
        type=int, default=1, help="Total volume to use for remaining solvents"
    )
    parser.add_argument(
        "-x", "--experiments",
        type=int, default=216, help="Total number of experiments to generate"
    )
    args = parser.parse_args()

    # Create experimental folder
    xp_folder = create_folder(DATA_FOLDER, args.name)
    dataset = make_dataset(
        *args.solvents, volume=args.volume, experiment_total=args.experiments
    )

    # Create all sub experimental folders
    create_experiments(xp_folder, dataset, organic_solvent=args.organic)


main()
