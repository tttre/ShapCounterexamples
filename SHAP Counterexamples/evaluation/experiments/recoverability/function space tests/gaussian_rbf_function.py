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

### Gaussian RBF Test Function: f(X1,X2) = c_0*1 + c_1*R00 + c_2*R10 + c_3*R01 + c_4*Rm10 + c_5*R0m1
### Basis Functions: (1,R00,R10,R01,Rm10,R0m1), Input: (x1,x2) = (1,1)
### R_ab = exp(-((X1-a)^2 + (X2-b)^2)/2); fixed length scale 1 and centers (0,0),(1,0),(0,1),(-1,0),(0,-1).
gaussian_rbf_basis = [
    lambda features: np.ones_like(features["X1"]),
    lambda features: np.exp(-0.5 * (features["X1"] ** 2 + features["X2"] ** 2)),
    lambda features: np.exp(-0.5 * ((features["X1"] - 1) ** 2 + features["X2"] ** 2)),
    lambda features: np.exp(-0.5 * (features["X1"] ** 2 + (features["X2"] - 1) ** 2)),
    lambda features: np.exp(-0.5 * ((features["X1"] + 1) ** 2 + features["X2"] ** 2)),
    lambda features: np.exp(-0.5 * (features["X1"] ** 2 + (features["X2"] + 1) ** 2)),
]

gaussian_rbf_A = np.array([
    causal_shapely_values((1,1),two_feature_sampler,psi,1000,0) for psi in gaussian_rbf_basis
]).T

### Kernel Rank Test
print("A = \n", gaussian_rbf_A)
if np.linalg.matrix_rank(gaussian_rbf_A) == gaussian_rbf_A.shape[0]:
    print("Gaussian RBF A is full row rank")
else:
    print("Gaussian RBF A is not full row rank")

### -------------------------------------------------------------------------------------------------
### Recoverability Failure
### Dummy CIE X_1 = -1 -> X_1 = 2, Membership Test
print("-------------------------------------------------------------------------------------------------")
print("Recoverability Failure Test: X_1 = -1 -> X_1 = 2")
d = np.array([
    causal_intervention_effect({"X1": -1}, {"X1": 2}, two_feature_sampler, psi,1000)
    for psi in gaussian_rbf_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(gaussian_rbf_A.T, d, rcond=None)
d_projected = gaussian_rbf_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)


### Reconstruction Check on dummy Gaussian RBF function with (c_0,c_1,c_2,c_3,c_4,c_5) = (1,2,3,4,5,6)
### Dummy Gaussian RBF Function
coeff_vector = np.array([1,2,3,4,5,6])
def gaussian_rbf_function(features):
    return (1 + 2 * np.exp(-0.5 * (features["X1"] ** 2 + features["X2"] ** 2))
            + 3 * np.exp(-0.5 * ((features["X1"] - 1) ** 2 + features["X2"] ** 2))
            + 4 * np.exp(-0.5 * (features["X1"] ** 2 + (features["X2"] - 1) ** 2))
            + 5 * np.exp(-0.5 * ((features["X1"] + 1) ** 2 + features["X2"] ** 2))
            + 6 * np.exp(-0.5 * (features["X1"] ** 2 + (features["X2"] + 1) ** 2)))
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,gaussian_rbf_function,1000,0)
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
    for psi in gaussian_rbf_basis
])
print("Linear Functional Vector d =", d)
lam, *_ = np.linalg.lstsq(gaussian_rbf_A.T, d, rcond=None)
d_projected = gaussian_rbf_A.T @ lam
residual = np.linalg.norm(d - d_projected)

### Numerical membership test
atol, rtol = 1e-10, 1e-8
tolerance = atol + rtol * np.linalg.norm(d)
recoverable = residual <= tolerance
print("d is in row space within tolerance:", recoverable)

### Reconstruction Check on dummy Gaussian RBF function with (c_0,c_1,c_2,c_3,c_4,c_5) = (1,2,3,4,5,6)
### Actual CIE for dummy function f
CIE = np.dot(coeff_vector, d)
print("Actual CIE for dummy function f =", CIE)
SHAP_values = causal_shapely_values((1,1),two_feature_sampler,gaussian_rbf_function,1000,0)
reconstructed_target = np.dot(lam, SHAP_values) 
print("Reconstructed CIE for dummy function f =", reconstructed_target)
print("-------------------------------------------------------------------------------------------------")
### -------------------------------------------------------------------------------------------------