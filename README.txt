# Chevalier–Parker Hydrodynamic Solver

This project numerically solves the self-similar hydrodynamic flow equations
from Chevalier (1982) and Parker (1963). It integrates the coupled ODEs using
a fourth-order Runge–Kutta (RK4) method to compute the profiles of velocity,
pressure, density, sound speed, and radius across shocked regions in
supernova–circumstellar medium interactions.

The script automatically:
- Solves the Chevalier (1982) similarity equations (inner ejecta region)
- Solves the Parker (1963) wind solutions (outer region)
- Matches the two solutions at the contact discontinuity
- Constructs physical profiles across both shocks
- Saves tabulated results to `Results.txt`
- Produces log-scaled plots of density, velocity, and pressure

-------------------------------------------------------------------------------------------------------------------------

# Features

- Full implementation of Chevalier (1982) Eqs. (5–15, 18–22)
- Full implementation of Parker (1963) Eqs. (8.13–8.23)
- Explicit RK4 integrator for each ODE system
- Automatic evaluation of shock scaling and matching constants
- Produces output suitable for verification against Table 1 of Chevalier (1982)
- Configurable input parameters (n, s, step size)

-------------------------------------------------------------------------------------------------------------------------

# Usage

Run the solver from the command line:

python src/solver.py

You will be prompted for:
- n — ejecta density power-law index (n > 5)  
- s — ambient medium density index (0 or 2)  
- h — RK4 step size  

Output includes:
- A plot of ρ, u, and p vs radius  
- A text file containing the full tabulated solution  
- Matching parameters (A, ρ₂/ρ₁, u₂/u₁, etc.)

-------------------------------------------------------------------------------------------------------------------------

# References

- Chevalier, R. A. (1982). *Self-similar solutions for the interaction of stellar ejecta with an external medium.* ApJ.
- Parker, E. N. (1963). *Interplanetary Dynamical Processes.* Oxford University Press.

