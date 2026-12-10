from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.SHAP.shapely_values import causal_shapely_values
from src.SHAP.Utils.value_functions import causal_value_function

from itertools import combinations

### Sampler, X1 = U1, X2 = X1 + U2, where U1,U2 i.i.d. ~ N(0,1)
def sampler(N, rng, fixed=None):
    fixed = {} if fixed is None else fixed

    # Sample the original distribution
    noise1 = rng.normal(loc=0.0, scale=1.0, size=N)
    noise2 = rng.normal(loc=0.0, scale=1.0, size=N)


    #Noise Reduction
    noise1 = noise1 - np.mean(noise1)
    noise2 = noise2 - np.mean(noise2)

    # Assignment function for intervention on set "fixed"
    def assign(name, natural_values):
        if name in fixed:
            return np.full(N, fixed[name])
        return natural_values

    # Assign values to each feature, applying interventions if specified, recording causal effects
    X1 = assign("X1",noise1)
    X2 = assign("X2",noise2)


    return {
        "X1": X1,
        "X2": X2,
    }

### Feature Set
F = ["X1", "X2"]

### Helper Function for Coalitions without feature j
def coalitions_without_j(F, j):
    remaining = [feature for feature in F if feature != j]

    return [
        set(S)
        for size in range(len(remaining) + 1)
        for S in combinations(remaining, size)
    ]

### Linear Function f(x1,x2) = 1*x1 + 3*x2
c = np.array([1,3])
lin_basis = [
    lambda features: features["X1"],
    lambda features: features["X2"],
]

def f(features):
    return np.dot(c, np.array([features["X1"], features["X2"]]))

### Mu Vector and Matrix Computation
def mu(j,S):
    S_and_j = S.copy()
    S_and_j[j] = 1
    return np.array([causal_value_function(S_and_j, sampler, psi, N=100000, seed=0)-
                     causal_value_function(S,sampler,psi,N=100000,seed = 0) 
                     for psi in lin_basis])


def mu_matrix(j):
    return np.array([mu(F[j], {feature: 1 for feature in S}) for S in coalitions_without_j(F, F[j])])

D = np.array([
    mu_matrix(j) @ c
    for j in range(len(F))
])

### Numerical Result of D
print("D = \n", D)




