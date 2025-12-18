from polymorphcracker import PolymorphManager
import time
t = PolymorphManager("configs/platform_configuration.json")
for i in range(100):
    t.wheel.home_motor("stirring_v")
    t.wheel.home_motor("stirring_h")
    t.wheel.move_motor_to_position("stirring_v",5000)
    time.sleep(1)
    t.wheel.move_motor_to_position("stirring_v",35000)
    time.sleep(2)
    #t.wheel.move_motor_to_position("stirring_v",0)

