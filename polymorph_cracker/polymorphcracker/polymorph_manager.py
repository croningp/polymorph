"""
Manager class for acculcation of routines specific to the polymorph platform. This will currently include the vial handling functions that will later be moved to a
separate module class for general usage.

The system without the vial handling is simply a MWP with a Pi camera and overhead stirring module

"""

# system imports
import time
from pathlib import Path
from typing import Tuple, Dict

# platform imports
from modularwheel import ModularManager
from .constants import polymorph_constants as cst
from .modules import ArduCamPiClient

class PolymorphManager(ModularManager):
    """
    Simply routines that operate multiple hardware groups to perform repeating actions. This 
    inherates from the ModularManager class on the base modular wheel software.

    """
    def __init__(
        self,
        platform_configuration: Dict,
        **kwargs
    ):
        super().__init__(platform_configuration, **kwargs)

        self.camera_client = ArduCamPiClient(cst.IMAGING_SERVER)

        self.home_all()
        self.go_to_h_stir_postion()

        # Make a VialHandling class
        # self.vial_handler = VialHandler(self.wheel)

    def home_all(self):
        self.wheel.home_motor(cst.STIRRING_VERTICAL)
        self.wheel.home_motor(cst.STIRRING_HORZ)
        # self.vial_handler.home_all()

    def activate_overhead_stir(self, stop: bool = False):
        """
        Overhead stirring fan

        Args:
            stop (bool): Stop the fan stirring (sets the stir rate to 0).
 
        """
        if stop:
            self.set_stir_rate(cst.OVERHEAD_STIRRER, 0)
            return
        self.wheel.write_analog(cst.OVERHEAD_STIRRER, 45)

    def home_overhead_stirrer(self):
        """
        Homes both the vertical and hoizontal motion of the stirring MSD, alligning it over the cleaning vial

        """
        self.wheel.home_motor(cst.STIRRING_VERTICAL)
        self.wheel.home_motor(cst.STIRRING_HORZ)

    def go_to_h_stir_postion(self):
        """
        Simply will allow the stirring unit to reach the stirring position from any current
        position, home vertical, home horizontal, move to known horizontal location over the vial
        """
        self.home_overhead_stirrer()
        self.wheel.move_motor_to_position(cst.STIRRING_HORZ, cst.STIRRING_H_POSITION) # Confirm

    def start_and_lower_stirrer(self):
        self.wheel.move_motor_to_position(cst.STIRRING_VERTICAL, cst.STIRRING_V1_POSITION) # Confirm
        self.activate_overhead_stir()
        time.sleep(2)
        self.wheel.move_motor_to_position(cst.STIRRING_VERTICAL, cst.STIRRING_V2_POSITION)

    def stir_and_clean(self, stir_time: int):
        """
        This function moves the H-MSD for overhead stirring from its home position at the 
        clean station to the vial, performs the stirring and return to its cleaning station 
        home which then contains clean fresh solvent. 
        """
        # Lower and stir
        self.start_and_lower_stirrer()
        # Stir for time
        time.sleep(stir_time)
        # Stop stirring
        self.activate_overhead_stir(stop=True)
        time.sleep(2)
        # Home the stirrer
        self.home_overhead_stirrer()
        # Move to cleaning position
        self.wheel.move_motor_to_position(cst.STIRRING_VERTICAL, cst.CLEANING_LOWER_POSITION)
        # Begin stirring again
        self.activate_overhead_stir()
        # Stir for a third of original time
        time.sleep(int(stir_time / 3))
        # Move just above the cleaning water line
        self.wheel.move_motor_to_position(cst.STIRRING_VERTICAL, cst.CLEANING_HALF_POSITION)
        # Stir to dry stirrer
        time.sleep(2)
        # Stop the stirrer
        self.activate_overhead_stir(stop=True)
        # Home the motor
        self.home_overhead_stirrer()
        # Move back to sample position
        self.go_to_h_stir_postion()
    
    def stir_without_clean(self, stir_time: int):
        """
        In the case of using a sequence that involves dissolving all the pre-loaded solids in X solvent before 
        adding the anti-solvents, there is no need to wash the stirring mechanism in between as the constituents
        of each vial will likely be precising the same. This function allows us to allign the stirrer once and 
        simply move up and down into each vessel before cleaning after each is complete.
        """
        self.start_and_lower_stirrer()
        time.sleep(stir_time)
        self.activate_overhead_stir(stop=True)
        self.home_overhead_stirrer()

    def move_to_image_position(self, position: int = 4):
        """
        Moves a sample to the image station. On this system, that is 4
        positions back from the start

        Args:
            position (int): Number of positions from starting position to
            image station
        """
        self.reverse_wheel(cst.WHEEL)
        self.turn_wheel(cst.WHEEL, n_turns=position)
        self.reverse_wheel(cst.WHEEL)
    
    def let_there_be_light(self):
        """
        Turns on the lights below the wheel
        """
        self.set_stir_rate("lights", 30)
    
    def let_there_be_dark(self):
        """
        Turns off the lights below the wheel
        """
        self.set_stir_rate("lights", 0)

    """
    *** START OF CODE CONCERNING THE VIAL HANDLING SYSTEM ***
    """

    def home_vial_handling_y_axis(self):
        """
        Homes the y axis motors of the vial handling system
        """
        self.wheel.home_motor(cst.YM1, wait = False)
        self.wheel.home_motor(cst.YM2)

    def home_vial_handling_apparatus(self):
        """
        Homes the vial handling axis motors
        """
        self.wheel.home_motor("z_motor")
        self.wheel.home_motor("x_motor", wait = False)
        self.wheel.home_motor("gripper_motor")
        self.wheel.home_motor(cst.WHEEL, wait = False)
        self.home_vial_handling_y_axis()

    def move_vial_handling_y_motors(self, position):
        """
        As the Y-direction motors on the vial hanlding unit are to be moved at the same time, this function
        if to be called when any motion in the Y direction is needed to avoid contantly calling both motors
        """
        self.wheel.move_motor_to_position(cst.YM1, position, wait = False)
        self.wheel.move_motor_to_position(cst.YM2, position)

    def go_to_wheel_wheel_vial_position(self):
        """
        If gripper is at z_home position, move to the x-y coordinates of the vial removal position
        on the wheel
        """
        self.wheel.home_motor("z_motor")
        self.move_vial_handling_y_motors(cst.WHEEL_VIAL_REMOVAL_Y)
        print("Reminder to test if the RAMPs can handle doing these both actions concurrently (3 motor movement(doubtful))")
        self.wheel.move_motor_to_position("x_motor", cst.WHEEL_VIAL_REMOVAL_X)
    
    def go_to_storage_vial_location(self, destination):
        """
        Sends the vial handler to a position on the shelving/mantle storage.
        """
        self.wheel.home_motor("z_motor")
        x = self.calc_x_position(destination)
        y = self.hexagonal_grid_y_calc(destination)
        self.move_vial_handling_y_motors(y)
        self.wheel.move_motor_to_position("x_motor", x)

    def pick_up_vial(self, pick_up_height):
        """
        General lower, grip vial and home motion. The vaiable input is intended to accomodate the different
        Z height values of different positions. These are listed in the constants.
        """
        self.wheel.home_motor("gripper_motor")
        self.wheel.move_motor_to_position("z_motor", pick_up_height)
        self.wheel.move_motor_to_position("gripper_motor", cst.GRIPPER_GRIP)
        self.wheel.home_motor("z_motor")
    
    def get_vial_from_wheel(self):
        """
        Moves to wheel pick up position and gets the vial. Moves from any position to the wheel removal 
        location, grips vials and homes. This will leave the vial in the homed Z position over the 
        wheel removal position awaiting drop off position info
        """
        self.go_to_wheel_vial_removal_position()
        self.pick_up_vial(cst.WHEEL_VIAL_REMOVAL_Z)

    def drop_vial(self, destination_height):
        """
        General lower, release vial and home motion. Opposing action of "pick_up_vial" above function
        """
        self.wheel.move_motor_to_position("z_motor", destination_height)
        self.wheel.home_motor("gripper_motor")
        self.wheel.home_motor("z_motor")

    def get_coordinates(self, position):
        """
        This function will take a dict of numbered positions(keys) on the mantle/shelf, the coordinates (val)
        it needs to reach to deliver/pick-up vial. Written for general use, inputs from user are the dict{} 
        representing the grid of positions in generic integer format and the number of motor steps between each 
        position both x and y to be added to the constants.py file
        """
        coordinates= {
             1: (0,0),  2: (0,1),  3: (0,2),  4: (0,3),  5: (0,4),  6: (0,5),
             7: (1,0),  8: (1,1),  9: (1,2), 10: (1,3), 11: (1,4), 12: (1,5),
            13: (2,0), 14: (2,1), 15: (2,2), 16: (2,3), 17: (2,4), 18: (2,5),
            19: (3,0), 20: (3,1), 21: (3,2), 22: (3,3), 23: (3,4), 24: (3,5), 
            25: (4,0), 26: (4,1), 27: (4,2), 28: (4,3), 29: (4,4), 30: (4,5),
            31: (5,0), 32: (5,1), 33: (5,2), 34: (5,3), 35: (5,4), 36: (5,5),
            37: (6,0), 38: (6,1), 39: (6,2), 40: (6,3), 41: (6,4), 42: (6,5),
            43: (7,0), 44: (7,1), 45: (7,2), 46: (7,3), 47: (7,4), 48: (7,5)
        }
        return coordinates[position]

    def calc_x_position(self, destination):
        """
        This function will take in the desired position for the next vial, calc the X position to move to based
        on the home/vial 1 positions. This can be used as is for square grid position arrays.
        """
        grid_position = self.get_coordinates(destination)

        # Get x_position in grid and translate to position in steps for the motor
        x_grid_position = grid_position[0]
        x_position_to_move_to = ((x_grid_position*cst.SINGLE_X_MOVE) + cst.VIAL_1_XPOSITION)
        return x_position_to_move_to

    def calc_y_position(self, destination):
        """ 
        This function will take in the desired position for the next vial, calc the Y position to move to based
        on the home/vial 1 positions. This can be used as is for square grid position arrays
        """
        grid_position = self.get_coordinates(destination)

        # Repeat for y_postion
        y_grid_position = grid_position[1]
        y_position_to_move_to = ((y_grid_position*cst.SINGLE_Y_MOVE)+ cst.VIAL_1_YPOSITION)
        return y_position_to_move_to

    def hexagonal_grid_y_calc(self, destination):
        """        
        Taking row 1 vial 1 (0,0 coodinates) as the base position to calc the step position needed for each 
        subsequent vial coordinate, this hexagonal correction is needed because in a hexagonal grid the row 2 vial 1 (1, 0 coordinates)
        position will not just be an x axis position movement away. Given the rows are staggered, there is an additional
        y motion number of steps between odd and even number rows. Reason this is done here is because i need to know
        the x position to know if the y needs to be modified and so it cant be done in either the x or the y calc functions
        """

        # Get the coords again
        grid_position = self.get_coordinates(destination)
        x = grid_position[0]
        y_position = self.calc_y_position()

        if (x % 2) != 0:
            return y_position
        else:
            corrected_y_position = (y_position + cst.HEXAGONAL_ADDITION)
            return corrected_y_position
    
    def deliver_vial_to_intermediate_position(self):
        """
        If the vial being moved is the first of the wheel reactions the destination will be either
        1 or 25 on the shelf. As these positions will be full at this moment, the vial must be 
        held at the intermediate position until the new vials are all moved to the wheel.
        """
        self.move_vial_handling_y_motors(cst.INTERMEDIATE_VIAL_POSITION_Y)
        self.wheel.move_motor_to_position("x_motor", cst.INTERMEDIATE_VIAL_POSITION_X)
        self.drop_vial(cst.INTERMEDIATE_VIAL_POSITION_Z)
    
    def deliver_vial_from_intermediate_position(self, destination):
        """
        Will remove the vial at the intermediate storage position and bring it to a destination
        """
        self.wheel.home_motor("z_motor")
        self.move_vial_handling_y_motors(cst.INTERMEDIATE_VIAL_POSITION_Y)
        self.wheel.move_motor_to_position("x_motor", cst.INTERMEDIATE_VIAL_POSITION_X)
        self.pick_up_vial(cst.INTERMEDIATE_VIAL_POSITION_Z)
        self.go_to_wheel_wheel_vial_position()
        self.drop_vial(cst.WHEEL_VIAL_REMOVAL_Z)
        
    def deliver_vial_to_position(self, destination, destination_height):
        """
        This function will begin at any position with a vial being held at the Z_motor home position
        """
        x = self.calc_x_position(destination)
        y = self.hexagonal_grid_y_calc(destination)

        self.move_vial_handling_y_motors(y)
        self.wheel.move_motor_to_position("x_motor", x)
        self.drop_vial(destination_height) # At this point the gripper will be empty and the Z-motor home position

    def make_way(self, wheel_number):
        """
        As all 72 available positions will be occupied by either current reaction vials (24 on wheel) or
        else storage vials (48 on storage shelf) The first movement of a vial will not have an empty position
        to be place in, so this takes the first vial from the shelf at position 1 or 25 and places it in an 
        intermediate position. This leaves a space to begin the transfer loop. When over the vial at the 
        intermediate position is placed on the final emptied slot on the wheel
        """
        if wheel_number == "1":
            pick_up = 1
            self.go_to_storage_vial_location(pick_up)
            self.pick_up_vial(cst.SHELF_VIAL_POSITION_Z)
            self.deliver_vial_to_intermediate_position()
        elif wheel_number == "2":
            pick_up = 25
            self.go_to_storage_vial_location(pick_up)
            self.pick_up_vial(cst.SHELF_VIAL_POSITION_Z)
            self.deliver_vial_to_intermediate_position()

    def transfer_reactions(self, wheel_number: str):
        """
        This function will transfer 24 complete reactions to the storage shelf and replenish 24 wheel with 24 empty vials
        """
        self.home_vial_handling_apparatus()
        self.make_way(wheel_number)
        if wheel_number == "1":
            first = 1
            last = 25
        elif wheel_number == "2":
            first = 25
            last = 49
        for vial in range(first, last):
            self.go_to_wheel_wheel_vial_position()
            self.pick_up_vial(cst.WHEEL_VIAL_REMOVAL_Z)
            self.go_to_storage_vial_location(vial)
            self.drop_vial(cst.SHELF_VIAL_POSITION_Z)
            self.go_to_storage_vial_location(vial + 1)
            self.pick_up_vial(cst.SHELF_VIAL_POSITION_Z)
            self.go_to_wheel_wheel_vial_position()
            self.drop_vial(cst.WHEEL_VIAL_REMOVAL_Z)
            self.turn_wheel(1)
        self.deliver_vial_from_intermediate_position()
        print("24 reactions moved")       



    # Series of events:
        # 1. Move vial 1 position to removal point using the home wheel command and new endstop location
        # 2. Remove the empty vial from position 1 or 25 on the shelf and put it in the intermediate position. 
        #Loop begins
        # 3. Remove reaction vial 1 from the wheel and place in the 1 position of the shelf.
        # 4. Take the empty vial from position 2
        # 5. Place in the vial one position on the wheel
        # 6. Turn wheel
        #Loop ends with next stage being a repeat of 3. at the next vial position
        # 7. Remove reaction vial 2 from the wheel and place in the 2 position of the shelf
        #

    """
    *** END OF CODE CONCERNING THE VIAL HANDLING SYSTEM ***
    """

    def image_wheel(
        self,
        filename: str,
        savepath: str,
        video: bool = False,
        video_time: int = 10
    ):
        """Obtains an image or video from the wheel camera.

        Args:
            filename (str): Name of the file
            savepath (str): Path to save the file (on host machine)
            video (bool, optional): Image or video flag. Defaults to False.
            video_time (int, optional): Record time if video. Defaults to 10.
        """

        if video:
            self.camera_client.video(
                cst.WHEEL_CAMERA, video_time, filename, savepath
            )
        else:
            self.camera_client.image(
                cst.WHEEL_CAMERA, filename, savepath
            )

    def image_shelf(
        self,
        filename: str,
        savepath: str,
        video: bool = False,
        video_time: int = 10
    ):
        """Obtains an image or video from the shelf camera

        Args:
            filename (str): Name of the file
            savepath (str): Path to save the file (on host machine)
            video (bool, optional): Image or video flag. Defaults to False.
            video_time (int, optional): Record time if video. Defaults to 10.
        """

        if video:
            self.camera_client.video(
                cst.SHELF_CAMERA, video_time, filename, savepath
            )
        else:
            self.camera_client.image(
                cst.SHELF_CAMERA, filename, savepath
            )

    def live_feed(self, camera_id: str, feed_time: int = 60):
        """Take a live feed from a specific camera

        Args:
            camera_id (str): Camera ID
            feed_time (int, optional): Time to record for. Defaults to 60.
        """

        self.camera_client.live_feed(camera_id, feed_time)

    def wait(self, wait_time: int):
        """Waits for a specific time

        Args:
            wait_time (int): Time to wait for
        """

        time.sleep(wait_time)


# Pseudo code sequence
#
# Home everything
# Move stirrer into horizontal position
#
# For each vial (24):
    # Dispense a single solvent
    # Lower the stirrer into position
    # Stir the vial for 20-30 secs
    # Home the stirrer
    # Turn the wheel

