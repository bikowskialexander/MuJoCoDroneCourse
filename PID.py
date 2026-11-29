
# ================================================
#
#   PID.py
#   File contains the PID and PI_D classes
#
# ================================================

class PID:
    def __init__(self, kp, ki, kd, setpoint=0.0, max_value=None, min_value=None) -> None:

        # Parameters
        self.kp = kp 
        self.ki = ki 
        self.kd = kd 
        self.setpoint = setpoint
        self.max = max_value  
        self.min = min_value 

        # Internal
        self.reset()

    def reset(self):
        self.integral = 0.0 
        self.prior_error = None 

    def calculate_equation(self, error, integral, derivative, kp=None, ki=None, kd=None):
        
        # Set K terms
        # Used if special term is needed for 
        # child class of PID 
        if kp is None:
            kp = self.kp 
        if ki is None:
            ki = self.ki 
        if kd is None:
            kd = self.kd 

        # Calculate Main 
        pid_equation_result = kp*error + ki*integral + kd*derivative

        # Do Bounds
        if self.max is not None and pid_equation_result > self.max:
            pid_equation_result = self.max
        if self.min is not None and pid_equation_result < self.min:
            pid_equation_result = self.min

        return pid_equation_result
    
    def calculate_error(self, current):
        return self.setpoint - current
    
    def calculate_integral(self, error, dt):
        return self.integral + error * dt 

    def __call__(self, current, dt=0.01):
        error = self.calculate_error(current)

        # Calculate integral 
        self.integral = self.calculate_integral(error, dt)

        # Calculate derivative 
        if self.prior_error is None:
            self.prior_error = error 
        derivative = (error - self.prior_error)/dt 

        # Calculate main
        pid_equation_result = self.calculate_equation(error, self.integral, derivative)
        
        # Set prior error
        self.prior_error = error 

        # Return result
        return pid_equation_result
    
class PI_D(PID):
    def __call__(self, current, rate, dt=0.01):

        # Calculate Error
        error = self.calculate_error(current)

        # Calculate Integral 
        self.integral = self.calculate_integral(error, dt)

        # Calculate derivative
        derivative = -rate 

        # Calculate and return PI_D
        pi_d_result = self.calculate_equation(error, self.integral, derivative) 
        return pi_d_result
