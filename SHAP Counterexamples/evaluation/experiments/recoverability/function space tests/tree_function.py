from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.SHAP.shapely_values import causal_shapely_values
from src.SHAP.interventional_contribution import causal_intervention_effect

### Sampler, (X1 ~ N(0,1), X2 ~ N(0,1)), independent features
def two_feature_sampler(N, rng, fixed=None):
    fixed = {} if fixed is None else fixed

    # Sample the original distribution
    noise1 = rng.normal(loc=0.0, scale=1.0, size=N)
    noise2 = rng.normal(loc=0.0, scale=1.0, size=N)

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

### Tree Test Function: f(X1,X2) = c_0*1 + c_1*L00 + c_2*L01 + c_3*L10 + c_4*L11
### Basis Functions: (1,L00,L01,L10,L11), Input: (x1,x2) = (1,1)
### Fixed depth-two tree: split on X1 at 0, then on X2 at 0; 0 means <= 0, 1 means > 0.
tree_basis = [
    lambda features: np.ones_like(features["X1"]),
    lambda features: ((features["X1"] <= 0) & (features["X2"] <= 0)).astype(float),
    lambda features: ((features["X1"] <= 0) & (features["X2"] > 0)).astype(float),
    lambda features: ((features["X1"] > 0) & (features["X2"] <= 0)).astype(float),
    lambda features: ((features["X1"] > 0) & (features["X2"] > 0)).astype(float),
]

tree_A = np.array([
    causal_shapely_values((1,1),two_feature_sampler,psi,1000,0) for psi in tree_basis
]).T

### Kernel Rank Test
print("A = \n", tree_A)
if np.linalg.matrix_rank(tree_A) == tree_A.shape[0]:
    print("Tree A is full row rank")
else:
    print("Tree A is not full row rank")

### -------------------------------------------------------------------------------------------------
### Recoverability Failure
### Dummy CIE X_1 = -1 -> X_1 = 2, Membership Test
print("-------------------------------------------------------------------------------------------------")
print("Recoverability Failure Test: X_1 = -1 -> X_1 = 2")
d = np.array([
    causal_intervention_effect({"X1": -1}, {"X1": 2}, two_feature_sampler, psi,1000)
    for psi in tree_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(tree_A.T, d, rcond=None)
d_projected = tree_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy Tree function with (c_0,c_1,c_2,c_3,c_4) = (1,2,3,4,5)
### Dummy Tree Function
coeff_vector = np.array([1,2,3,4,5])
def tree_function(features):
    return (1 + 2 * ((features["X1"] <= 0) & (features["X2"] <= 0))
            + 3 * ((features["X1"] <= 0) & (features["X2"] > 0))
            + 4 * ((features["X1"] > 0) & (features["X2"] <= 0))
            + 5 * ((features["X1"] > 0) & (features["X2"] > 0)))
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,tree_function,1000,0)
reconstructed_target = np.dot(lam, SHAP_values) 
print("Reconstructed CIE for dummy function f =", reconstructed_target)
print("-------------------------------------------------------------------------------------------------")
### -------------------------------------------------------------------------------------------------

### -------------------------------------------------------------------------------------------------
### Recoverability Success
### Dummy CIE X_1 = 1 -> X_2 = 1 (which is done in the SHAP computation), Membership Test
print("-------------------------------------------------------------------------------------------------")
print("Recoverability Success Test: X_1 = 1 -> X_2 = 1")
d = np.array([
    causal_intervention_effect({"X1": 1}, {"X2": 1}, two_feature_sampler, psi,1000)
    for psi in tree_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(tree_A.T, d, rcond=None)
d_projected = tree_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy Tree function with (c_0,c_1,c_2,c_3,c_4) = (1,2,3,4,5)
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,tree_function,1000,0)
reconstructed_target = np.dot(lam, SHAP_values) 
print("Reconstructed CIE for dummy function f =", reconstructed_target)
print("-------------------------------------------------------------------------------------------------")
### -------------------------------------------------------------------------------------------------