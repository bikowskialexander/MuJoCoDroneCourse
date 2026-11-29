
import numpy as np
import mujoco
import mujoco.viewer
import time 
import mujoco_menagerie
import random
import math 
import cv2 as cv

from PID import PID, PI_D

from Helpers import ControllerSAC, Hyperparameters

# Constants
COURSE_PATH = "Scene/course.xml"
GRAVITY = 9.81 
STARTING_POSITION = np.array([0, 0, 0])

K_P = 2.5
K_I = 0.0
K_D = 3.5

# Drone Specifics
YAW_TO_THRUST_RATIO = 0.0201
DRONE_MIN_THROTTLE = 0.0
DRONE_MAX_THROTTLE = 12.0
DRONE_MASS = 1.325
DRONE_RADIUS = 0.50

# For Gates
GATE_OFFSET = np.array([0, 0, 0])
GATE_CENTER_OFFSET = np.array([0, 0.0, 0])

# For landing pad 
LANDING_PAD_POSITION = np.array([5.0, 0, 0])
LANDING_PAD_LANDING_OFFSET = 1.0 
LANDING_PAD_HEIGHT_LANDING_OFFSET = 0.1


class PID_Controllers:
    def __init__(self, setheight=2.0) -> None:
        self.pid = PID(0.8, 0.5, 0.55)
        self.pid.setpoint = setheight

        # Used for target velocity 
        self.outer_pids = {
            "x":PID(0.6, 0.0, 1.25, min_value=-0.3, max_value=0.3),
            "y":PID(0.6, 0.0, 1.25, min_value=-0.3, max_value=0.3),
            "z":PID(6.0, 0.5, 5.0)
        }

        # Orientation 
        self.inner_pids = {
            "roll":PI_D(K_P, 0.0, K_D),
            "pitch":PI_D(K_P, 0.0, K_D),
            "yaw":PI_D(0.8, 0.0, 0.20)
        }

        # Yaw
        self.target_yaw = 0.0

        # Tracker 
        self.counter = 0

    # Used for hovering when already level only
    def pid_to_setheight(self, current):
        output = self.pid(current)
        return np.clip(output, DRONE_MIN_THROTTLE, DRONE_MAX_THROTTLE)
    
    def _get_imu_positions(self, model, data):
        imu_site_id = model.site("drone/imu").id
        imu_pos = data.site_xpos[imu_site_id].copy()
        return imu_pos

    def get_drone_height(self, model, data):
        return self._get_imu_positions(model, data)[2]
    
    def get_drone_x(self, model, data):
        return self._get_imu_positions(model, data)[0]
    
    def get_drone_y(self, model, data):
        return self._get_imu_positions(model, data)[1]
    
    # Gets the roll, pitch, and yaw
    def _get_imu_orientations(self, model, data):
        imu_id = model.site("drone/imu").id
        
        # Get Rotation Matrix
        R = data.site_xmat[imu_id].copy().reshape((3,3))

        # Extract roll, pitch, and yaw
        roll  = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
        yaw   = np.arctan2(R[1, 0], R[0, 0])

        return roll, pitch, yaw 
    
    # Outer PID loop
    # Used to get the target pitch, roll, and thrust
    def do_outer_pids(self, model, data, target):

        # Get dt
        dt = 2*model.opt.timestep

        # Get Position
        position = self._get_imu_positions(model, data)

        # Set Targets
        self.outer_pids['x'].setpoint = target[0]
        self.outer_pids['y'].setpoint = target[1]
        self.outer_pids['z'].setpoint = target[2]

        # Get Orientations
        yaw = self._get_imu_orientations(model, data)[2]
        global_x = self.outer_pids['x'](position[0], dt=dt)
        global_y = self.outer_pids['y'](position[1], dt=dt)
        c, s = np.cos(yaw), np.sin(yaw)

        # Calculate targets for inner PIDs
        self.target_pitch = c*global_x + s*global_y
        self.target_roll = s*global_x - c*global_y
        self.target_thrust = DRONE_MASS*GRAVITY + self.outer_pids['z'](position[2], dt=dt)

    def _get_imu_orientation_velocity(self, model, data):
        imu_id = model.site("drone/imu").id
        velocity = np.zeros((6,))
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, imu_id, velocity, flg_local=1)
        return velocity[0], velocity[1], velocity[2]

    def do_inner_pids(self, model, data):

        # Get dt
        dt = model.opt.timestep

        # Get needed orientations
        roll, pitch, yaw = self._get_imu_orientations(model, data)

        # Set targets
        self.inner_pids['roll'].setpoint = self.target_roll
        self.inner_pids['pitch'].setpoint = self.target_pitch
        
        # Set yaw target to zero 
        # Can be changed if the agent needs to turn the camera
        self.inner_pids['yaw'].setpoint = self.target_yaw 

        # Change D term for pitch and roll 
        x_angular_velocity, y_angular_velocity, z_angular_velocity = self._get_imu_orientation_velocity(model, data)

        # Calculate with PID 
        self.torque_x = self.inner_pids['roll'](roll, x_angular_velocity, dt=dt)
        self.torque_y = self.inner_pids['pitch'](pitch, y_angular_velocity, dt=dt)
        self.torque_z = self.inner_pids['yaw'](yaw, z_angular_velocity, dt=dt)

    def get_thrusts(self):
        
        # Set M 
        # Used for f = M^-1 * w
        # where f is a vector of the thrusts
        r = YAW_TO_THRUST_RATIO
        M = np.array([[1, 1, 1, 1],
                      [-0.18, 0.18, 0.18, -0.18],
                      [0.14, 0.14, -0.14, -0.14],
                      [-r, r, -r, r]]).reshape((4,4))
        
        # Calculate w using torques from inner PID
        w = np.array([self.target_thrust, self.torque_x, self.torque_y, self.torque_z]).reshape((4,1))

        # Calculate thrusts
        thrust_vector = np.linalg.inv(M) @ w 
        thrust_vector = np.clip(thrust_vector, DRONE_MIN_THROTTLE, DRONE_MAX_THROTTLE)

        return thrust_vector
    
    def do_thrust_process(self, model, data, target):
        if self.counter % 2 == 0:
            self.do_outer_pids(model, data, target)
        self.do_inner_pids(model, data)
        thrusts = self.get_thrusts()
        self.counter += 1 
        return thrusts
        
# Loads the gate spec and position
def load_gate_model(gate_pos):
    gate_spec = mujoco.MjSpec.from_file("Scene/gate.xml")
    return gate_spec, gate_pos + GATE_OFFSET

# Will return true if the first gate is crossed
def check_first_gate_crossing(first_gate_position, position):
    position = np.array(position)
    first_gate_position = np.array(first_gate_position) - GATE_OFFSET - GATE_CENTER_OFFSET
    distance = np.linalg.norm(first_gate_position - position)
    if distance < DRONE_RADIUS:
        return True
    return False 

# Hide the gate by setting the alpha to zerocounter
def remove_gate_from_course(gate_prefix, model):
    geom = model.geom(gate_prefix + 'gate')
    geom.rgba[3] = 0.0 

def set_up_camera(viewer, model):
    drone_id = model.body("drone/x2").id
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = drone_id
    viewer.cam.distance = 3.0
    viewer.cam.azimuth = 0.0
    viewer.cam.elevation = -20.0

def if_at_landing_pad(model, data, pid_controller):
    drone_position = pid_controller._get_imu_positions(model, data)
    drone_without_z = drone_position[0:2]
    landing_pad_without_z = LANDING_PAD_POSITION[0:2]
    distance = np.linalg.norm(drone_without_z - landing_pad_without_z)
    if distance < LANDING_PAD_LANDING_OFFSET:
        if math.fabs(drone_position[2] - LANDING_PAD_POSITION[2]) < LANDING_PAD_HEIGHT_LANDING_OFFSET:
            return True 
    return False

def get_deterministic_target(gates, pid_controllers, model, data):
    target = [4.5, 0, LANDING_PAD_LANDING_OFFSET]
    if len(gates) > 0:
        target = gates[0][1] - GATE_OFFSET - GATE_CENTER_OFFSET
    else:
        distance = np.linalg.norm(pid_controllers._get_imu_positions(model, data) - LANDING_PAD_POSITION)
        if distance < LANDING_PAD_LANDING_OFFSET:
            target = LANDING_PAD_POSITION
    return target

def training_setup():
    hyperparameters = Hyperparameters.HyperparameterData()
    hyperparameters.neurons = [1, 1, 1, 4]
    policy = ControllerSAC.PolicySAC(hyperparameters)

    return hyperparameters, policy 

def get_camera_image(model, data):
    renderer = mujoco.Renderer(model)
    renderer.update_scene(data, camera="camera/front_cam")
    return renderer.render()

def main():

    # Gate Positions
    gate_positions = [
        [2, 2, 2],
        [5, 2, 2],
        [7, 2, 2],
        [8, 4, 1],
        [8, 8, 1],
        [10, 10, 1],
        [12, 11, 2],
        [16, 11, 5],
        [18, 9, 6],
        [18, 6, 10],
        [16, 2, 10],
        [10, 0, 10],
        [8, 0, 8]
    ]

    # Load Model
    drone_spec = mujoco_menagerie.get('skydio_x2').spec()

    # Load Camera
    camera_spec = mujoco.MjSpec.from_file("Scene/camera.xml")

    # Load gates 
    gates = []
    for gate_position in gate_positions:
        gates.append(load_gate_model(gate_position))
    gate_prefixes = []

    # Load Course
    course_spec = mujoco.MjSpec.from_file(COURSE_PATH)

    # Course
    spawn_frame = course_spec.worldbody.add_frame(pos=[0, 0, 0])

    # Attach drone and camera
    course_spec.attach(drone_spec, prefix="drone/", frame=spawn_frame)
    course_spec.attach(camera_spec, prefix="camera/", frame=spawn_frame)

    # Attach gate
    counter = 0
    for counter, (gate_spec, gate_pos) in enumerate(gates):
        prev_pos = gates[counter - 1][1] if counter > 0 else STARTING_POSITION

        x_change = gate_pos[0] - prev_pos[0] - GATE_OFFSET[0] - GATE_CENTER_OFFSET[0]
        y_change = gate_pos[1] - prev_pos[1] - GATE_OFFSET[1] - GATE_CENTER_OFFSET[1]

        angle = np.arctan2(y_change, x_change)

        frame = course_spec.worldbody.add_frame(pos=gate_pos, euler=[0, 0, angle])

        gate_prefix = f"gates_{counter}/"
        course_spec.attach(gate_spec, prefix=gate_prefix, frame=frame)
        gate_prefixes.append(gate_prefix)

    # Create entire Model
    model = course_spec.compile()
    data = mujoco.MjData(model)

    # Set Up Helper PID
    pid_controllers = PID_Controllers()

    training_setup()

    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter('recording.mp4', fourcc, 24, (240, 320))

    # Main Loop init
    with mujoco.viewer.launch_passive(model, data) as viewer:

        # Make the viewer follow the drone 
        set_up_camera(viewer, model)

        # Main Loop running
        while viewer.is_running():

            # Get Time
            step_start = time.perf_counter()

            # Set Camera
            viewer.sync()

            # Check Gates
            if len(gates) > 0:
                drone_position = pid_controllers._get_imu_positions(model, data)
                hit_gate = check_first_gate_crossing(gates[0][1], drone_position)
                if hit_gate:
                    remove_gate_from_course(gate_prefixes[0], model)
                    gate_prefixes.pop(0)
                    gates.pop(0)

            # Check Landing Pad
            engine_off = False
            if len(gates) == 0:
                if if_at_landing_pad(model, data, pid_controllers):
                    engine_off = True 

            # Calculate Target
            image = get_camera_image(model, data)
            out.write(image)
            target = get_deterministic_target(gates, pid_controllers, model, data)

            # Used PID to get to target
            thrusts = pid_controllers.do_thrust_process(model, data, target)

            # Set data to control
            # If engines should be off 
            # This typically happens when at the landing pad
            if engine_off:
                data.ctrl[:] = 0.0

            # If engines should be on
            else:
                for i in range(thrusts.shape[0]):
                    data.ctrl[i] = thrusts[i,0]

            # Take a step
            mujoco.mj_step(model, data)

            with viewer.lock():
                viewer.sync()

            elapsed = time.perf_counter() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    out.release()


if __name__ == "__main__":
    main()
