from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.SHAP.shapely_values import causal_shapely_values
from src.SHAP.interventional_contribution import causal_intervention_effect

### Sampler, X1 = U1, X2 = X1 + U2, where U1,U2 i.i.d. ~ N(0,1)
def two_feature_sampler(N, rng, fixed=None):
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
    X2 = assign("X2",2*X1 + noise2)


    return {
        "X1": X1,
        "X2": X2,
    }

### Linear Test Function: f(X1,X2) = c_0*1 + c_1*X1 + c_2*3*X2
### Basis Functions: (1,X1,X_2), Input: (x1,x2) = (1,1)
lin_basis = [
    lambda features: np.ones_like(features["X1"]),
    lambda features: features["X1"],
    lambda features: features["X2"],
]

lin_A = np.array([
    causal_shapely_values((1,1),two_feature_sampler,psi,100000,0) for psi in lin_basis
]).T

### Kernel Rank Test
print("A = \n", lin_A)
if np.linalg.matrix_rank(lin_A) == lin_A.shape[0]:
    print("Linear A is full row rank")
else:
    print("Linear A is not full row rank")


### Dummy CIE X_1 = 100 -> X_1 = 10000, Membership Test
d = np.array([
    causal_intervention_effect({"X1": 100}, {"X2": 10000}, two_feature_sampler, psi,1000)
    for psi in lin_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(lin_A.T, d, rcond=None)
d_projected = lin_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy linear function with (c_0,c_1,c_2) = (1,2,3)
### Dummy Linear Function
coeff_vector = np.array([1,2,3])
def linear_function(features):
    return 1 + 2 * features["X1"] + 3 * features["X2"]
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,linear_function,1000,0)
reconstructed_target = np.dot(lam, SHAP_values) 
print("Reconstructed CIE for dummy function f =", reconstructed_target)


