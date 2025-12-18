"""
Constants for the polymorph platform
"""

# Motor Names:
    # Wheel devices
WHEEL = "wheel"
OVERHEAD_STIRRER = "stir_fan"
STIRRING_VERTICAL = "stirring_v"
STIRRING_HORZ = "stirring_h"
    # Vial handling devices
YM1 = "y_motor_1"
YM2 = "y_motor_2"

# Motor positions
    # Wheel devices
STIRRING_H_POSITION = 109100
STIRRING_V1_POSITION = 34000
STIRRING_V2_POSITION = 38500
CLEANING_LOWER_POSITION = 30000
CLEANING_HALF_POSITION = 24000
    #Vial handling devices
WHEEL_VIAL_REMOVAL_X = 128000
WHEEL_VIAL_REMOVAL_Y = 3750
WHEEL_VIAL_REMOVAL_Z = 32500
GRIPPER_GRIP = 800 # The point at which the gripper will have sufficient contact with the vial (might have several for different vials)
INTERMEDIATE_VIAL_POSITION_X = 1000
INTERMEDIATE_VIAL_POSITION_Y = 1000
INTERMEDIATE_VIAL_POSITION_Z = 1000
STORAGE_Y_VIAL_1 = 70400
STORAGE_X_VIAL_1 = 246000
SHELF_VIAL_POSITION_Z = 42000
SINGLE_X_MOVE = 33750
SINGLE_Y_MOVE = 23950
VIAL_1_YPOSITION = 100
VIAL_1_XPOSITION = 100
HEXAGONAL_ADDITION = 11975 
"""
This is an additional number of steps need to add to the y position of 0,0 vial position that will be needed for even number rows on the shelf. This
is simply due to the staggeered hexagon shape.
"""


# Imaging Server
IMAGING_SERVER = "172.20.52.151"
POLYMORPH_IP = "130.209.53.182"
SHELF_CAMERA = "A"
WHEEL_CAMERA = "C"
