from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.SHAP.shapely_values import causal_shapely_values
from src.SHAP.interventional_contribution import causal_intervention_effect

### Sampler, X1 = U1, X2 = X1 + U2, where U1,U2 i.i.d. ~ N(0,1)
def sampler(N, rng, fixed=None):
    fixed = {} if fixed is None else fixed

    # Sample the original distribution
    noise1 = rng.normal(loc=0.0, scale=1.0, size=N)


    #Noise Reduction
    noise1 = noise1 - np.mean(noise1)

    # Assignment function for intervention on set "fixed"
    def assign(name, natural_values):
        if name in fixed:
            return np.full(N, fixed[name])
        return natural_values

    # Assign values to each feature, applying interventions if specified, recording causal effects
    X1 = assign("X1",noise1)
    X2 = assign("X2",2*X1)


    return {
        "X1": X1,
        "X2": X2,
    }

### Linear Test Function: f(X1,X2) = c_1*X1 + c_2*3*X2
### Basis Functions: (X1,X_2), Input: (x1,x2) = (1,1)
lin_basis = [
    lambda features: features["X1"],
    lambda features: features["X2"],
]

lin_A = np.array([
    causal_shapely_values((1,1),sampler,psi,100000,0) for psi in lin_basis
]).T

### Kernel Rank Test
print("A = \n", lin_A)
if np.linalg.matrix_rank(lin_A) == lin_A.shape[0]:
    print("Linear A is full row rank")
else:
    print("Linear A is not full row rank")
    