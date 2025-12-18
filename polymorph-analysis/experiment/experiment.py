import json
import time
import threading
from pathlib import Path
from typing import Dict, List
from argparse import ArgumentParser, Namespace

# import polymorphcracker.constants as cst
# from polymorphcracker import PolymorphManager

# Local constants
SECOND = 1
MINUTE = 60
HOUR = 60 * 60

class Experiment:
    """Class to represent an experiment.
    Calls on the system to perform a full sequence of operations.
    Dispenses each experiment into a vial, wait for crystallisation and images
    the results

    Args:
        xp_args (Namespace): Parsed arguments from the command line
    """

    def __init__(self, xp_args: Namespace):
        # Name of the experiment
        self.name = xp_args.experiment

        # Crystallisation time for the run
        self.xtl_time = xp_args.xtl_time

        # Platform manager
        # self.manager = PolymorphManager(xp_args.config)

        # Logger from the system
        self.logger = self.manager.logger

        # Root experiment folder
        self.xp_folder = xp_args / self.name

        # Experiment paths
        self.experiments = self.load_experiments()

    def load_experiments(self) -> List[Path]:
        """Loads experiments that have to be performed.
        Experiments with vertain files present are ignored as they are
        considered complete.
        The resulting list is spliced into batches of size 24

        Returns:
            List[Path]: Batches of experiments to perform
        """

        # Filter all experiments to perform
        # Ignores paths that contain images, video, or info files
        all_xps = sorted([
            folder for folder in self.xp_folder.iterdir()
            if folder.is_dir() and (
                not (folder / "video.avi").exists() or not
                (folder / "image.png").exists() or not
                (folder / "info.json").exists()
            )
        ])

        # Batch experiments into batches of 24
        return list(chunks(all_xps, 24))

    def single_experiment(self, xp: Path):
        """Dispense a single experiment and stir.

        Args:
            xp (Path): Path to the experiment
        """

        stir_thread = threading.Thread(
            target=self.manager.stir_and_clean, args=(4,)
        )
        self.logger.info("Starting stir and clean routine")
        stir_thread.start()

        # Load the XP file
        xp_info = read_json(xp / "experiment.json")
        self.logger.info(f"Running experiment: {xp_info}")

        # Iterate through pumps and dispense values
        self.manager.triconts.controller.parallel_transfer(
            xp_info, from_valve="E", to_valve="I", wait=True
        )

        # Leaving this in for now in case parallel sucks
        # for pump, volume in xp_info.items():
        #     self.manager.dispense(pump, volume, in_valve="E", out_valve="I")

        # Turn the wheel
        stir_thread.join()
        self.manager.turn_wheel("WHEEL")

    def dispense_experiments(self, batch: List):
        """Iterate through each experiment in a batch and dispense them

        Args:
            batch (List): Batch of experiments to perform
        """

        # Execute each experiment
        for xp in batch:
            self.single_experiment(xp)

    def image_samples(self, batch: List):
        """Image each experiment in a batch and save to disk

        Args:
            batch (List): Batch of experiments to image
        """

        # Move the sample into the imaging position and wait
        # for crystallisation
        self.logger.info("Starting imaging.")
        self.manager.move_to_image_position()
        self.manager.wait(self.xtl_time * SECOND)
        self.manager.let_there_be_light()
        
        # Iterate through each experiment in a batch
        for xp in batch:
            # Build the image name
            img_name = f"{self.name}_{xp.parts[-1]}_{self.xtl_time}Hrs"

            # Call the imaging server to take an image and turn the wheel
            self.logger.info(f"Taking image: {img_name}.png")
            self.manager.image_wheel(img_name, str(xp))
            time.sleep(5)
            self.manager.turn_wheel("WHEEL")
            time.sleep(5)
        self.manager.let_there_be_dark()
        self.manager.turn_wheel("WHEEL", 4)

    def run(self):
        """Run the platform.
        """

        # Iterate through each batch of experiments
        for batch in self.experiments:
            # Dispense and stir each experiment in the batch
            self.dispense_experiments(batch)

            # Image each experiment in the batch
            #self.image_samples(batch)

            # Pause here for vial replacement (Full wheel)
            input("Press enter to continue...")

def read_json(path: Path) -> Dict:
    """Reads a JSON file

    Args:
        path (Path): Path to the file

    Returns:
        Dict: JSON data
    """

    with open(path) as fd:
        return json.load(fd)

def write_json(data: Dict, filename: Path):
    """Write a JSON file to disk

    Args:
        data (Dict): Data to write
        filename (Path): Path to save file
    """

    with open(filename, "w") as fd:
        json.dump(data, fd)

def chunks(data: List, chunk_size: int) -> List:
    """Splits a list into evenly sized chunks

    Args:
        data (List): Data to split
        chunk_size (int): Size of the chunk

    Yields:
        List: Chunk of the list
    """

    for i in range(0, len(data), chunk_size):
        yield data[i:i + chunk_size]

def parse_arguments() -> Namespace:
    """Creates an argument parser for CLI arguments

    Returns:
        Namespace: Parsed arguments
    """

    parser = ArgumentParser()

    # Experiment name
    parser.add_argument(
        "-xp",
        "--experiment",
        type=str,
        required=True,
        help="Name of the experiment"
    )

    # Platform configuration
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Platform configuration file",
        default="./configs/platform_configuration.json"
    )

    # Crystallisation time
    parser.add_argument(
        "-x",
        "--xtl_time",
        type=int,
        default=2,
        help="Crystallisation time of the solutions"
    )

    return parser.parse_args()


def main():
    """Launch the experiment
    """

    xp_args = parse_arguments()
    Experiment(xp_args).run()

if __name__ == '__main__':
    main()
