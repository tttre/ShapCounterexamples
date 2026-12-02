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

### ReLU Test Function: f(X1,X2) = c_0*1 + c_1*ReLU(X1) + c_2*ReLU(X2) + c_3*ReLU(X1-1) + c_4*ReLU(X2-1) + c_5*ReLU(X1+X2)
### Basis Functions: (1,ReLU(X1),ReLU(X2),ReLU(X1-1),ReLU(X2-1),ReLU(X1+X2)), Input: (x1,x2) = (1,1)
relu_basis = [
    lambda features: np.ones_like(features["X1"]),
    lambda features: np.maximum(0, features["X1"]),
    lambda features: np.maximum(0, features["X2"]),
    lambda features: np.maximum(0, features["X1"] - 1),
    lambda features: np.maximum(0, features["X2"] - 1),
    lambda features: np.maximum(0, features["X1"] + features["X2"]),
]

relu_A = np.array([
    causal_shapely_values((1,1),two_feature_sampler,psi,1000,0) for psi in relu_basis
]).T

### Kernel Rank Test
print("A = \n", relu_A)
if np.linalg.matrix_rank(relu_A) == relu_A.shape[0]:
    print("ReLU A is full row rank")
else:
    print("ReLU A is not full row rank")

### -------------------------------------------------------------------------------------------------
### Recoverability Failure
### Dummy CIE X_1 = 100 -> X_1 = 10000, Membership Test
print("-------------------------------------------------------------------------------------------------")
print("Recoverability Failure Test: X_1 = 100 -> X_1 = 10000")
d = np.array([
    causal_intervention_effect({"X1": 100}, {"X1": 10000}, two_feature_sampler, psi,1000)
    for psi in relu_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(relu_A.T, d, rcond=None)
d_projected = relu_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy ReLU function with (c_0,c_1,c_2,c_3,c_4,c_5) = (1,2,3,4,5,6)
### Dummy ReLU Function
coeff_vector = np.array([1,2,3,4,5,6])
def relu_function(features):
    return (1 + 2 * np.maximum(0, features["X1"]) + 3 * np.maximum(0, features["X2"])
            + 4 * np.maximum(0, features["X1"] - 1) + 5 * np.maximum(0, features["X2"] - 1)
            + 6 * np.maximum(0, features["X1"] + features["X2"]))
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,relu_function,1000,0)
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
    for psi in relu_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(relu_A.T, d, rcond=None)
d_projected = relu_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy ReLU function with (c_0,c_1,c_2,c_3,c_4,c_5) = (1,2,3,4,5,6)
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,relu_function,1000,0)
reconstructed_target = np.dot(lam, SHAP_values) 
print("Reconstructed CIE for dummy function f =", reconstructed_target)
print("-------------------------------------------------------------------------------------------------")
### -------------------------------------------------------------------------------------------------