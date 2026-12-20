"""
MASTER VERIFICATION - BULLETPROOF EDITION
Reproduces every numerical claim in the paper to operator-norm precision.
"""
import numpy as np
from scipy.linalg import logm, expm, fractional_matrix_power
from scipy.optimize import brentq

I = 1j
sigma = [None,
         np.array([[0.0, 1.0], [1.0, 0.0]]),
         np.array([[0.0, -I], [I, 0.0]]),
         np.array([[1.0, 0.0], [0.0, -1.0]])]

def state(rv):
    return 0.5*(np.eye(2) + rv[0]*sigma[1] + rv[1]*sigma[2] + rv[2]*sigma[3])

def K(rho):
    return -logm(rho)

def variance(rho, O):
    m = np.real(np.trace(rho @ O))
    m2 = np.real(np.trace(rho @ O @ O))
    return m2 - m**2

def matpow(M, p):
    return expm(p * logm(M))

print("="*72)
print("MASTER VERIFICATION (BULLETPROOF) FOR")
print("'A Modular Speed Limit on the Qubit'")
print("Bharath G. Srivats")
print("="*72)

results = {}

# CHECK 1: Theorem T1
print("\n[1] Theorem T1: rho^(it) = e^(i*phi) * exp(it*eta*n.sigma)")
max_err = 0
for V in [0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95]:
    p = (1+V)/2
    eta = np.arctanh(V)
    for t in [0.5, 1.0, 2.0, np.pi]:
        LHS = np.diag([p**(I*t), (1-p)**(I*t)])
        phi = (t/2) * np.log(p*(1-p))
        RHS = np.exp(I*phi) * np.diag([np.exp(I*t*eta), np.exp(-I*t*eta)])
        max_err = max(max_err, np.max(np.abs(LHS - RHS)))
results[1] = max_err < 1e-13
print(f"  28 (V,t) pairs, max error: {max_err:.2e} --> {'PASS' if results[1] else 'FAIL'}")

# CHECK 2: Off-axis rotation
print("\n[2] Corollary T1.precess: rotation by 2*eta*t in (e1,e2) plane")
max_err = 0
for V in [0.1, 0.3, 0.5, 0.7, 0.9]:
    p = (1+V)/2
    eta = np.arctanh(V)
    for t in [0.5, 1.0, 2.0]:
        rho_it = np.diag([p**(I*t), (1-p)**(I*t)])
        rho_minus_it = np.diag([p**(-I*t), (1-p)**(-I*t)])
        sx_e = rho_it @ sigma[1] @ rho_minus_it
        sx_p = np.cos(2*t*eta)*sigma[1] - np.sin(2*t*eta)*sigma[2]
        max_err = max(max_err, np.max(np.abs(sx_e - sx_p)))
results[2] = max_err < 1e-13
print(f"  Max error: {max_err:.2e} --> {'PASS' if results[2] else 'FAIL'}")

# CHECK 3: Theorem T2 cross-state variance
print("\n[3] Theorem T2: Var_E(K_M) = eta_M^2 (1 - r^2 cos^2 theta)")
max_err = 0
for V_M in [0.3, 0.7]:
    for n_axis in [(1,0,0), (0,0,1), (1/np.sqrt(2), 0, 1/np.sqrt(2))]:
        nx, ny, nz = n_axis
        norm = np.sqrt(nx**2+ny**2+nz**2)
        nx, ny, nz = nx/norm, ny/norm, nz/norm
        rho_M = state([V_M*nx, V_M*ny, V_M*nz])
        eta_M = np.arctanh(V_M)
        K_M = K(rho_M)
        for r_vec in [(0.5,0,0), (0,0.7,0), (0,0,0.5), (0.3,0.3,0.3), (0.5,0.5,0.7)]:
            rx, ry, rz = r_vec
            if rx**2+ry**2+rz**2 > 1.001: continue
            rho_E = state(r_vec)
            n_dot_r = nx*rx + ny*ry + nz*rz
            var_p = eta_M**2 * (1 - n_dot_r**2)
            max_err = max(max_err, abs(variance(rho_E, K_M) - var_p))
results[3] = max_err < 1e-13
print(f"  30 (rho_M, rho_E) pairs, max error: {max_err:.2e} --> {'PASS' if results[3] else 'FAIL'}")

# CHECK 4: Channel data-processing (CORRECT theorem)
# Var_rho(Phi*(K_M)) <= Var_{Phi(rho)}(K_M)
print("\n[4] Theorem monot: Var_rho(Phi*(K_M)) <= Var_{Phi(rho)}(K_M) for all CPTP")
np.random.seed(42)
def random_cptp(n_kraus, d=2):
    Ks = []
    for _ in range(n_kraus):
        Kk = np.random.randn(d, d) + 1j*np.random.randn(d, d)
        Ks.append(Kk)
    M = sum(Kk.conj().T @ Kk for Kk in Ks)
    M_inv_sqrt = np.linalg.inv(np.linalg.cholesky(M).conj().T)
    return [Kk @ M_inv_sqrt for Kk in Ks]

def apply_channel(rho, Ks):
    return sum(Kk @ rho @ Kk.conj().T for Kk in Ks)

def apply_dual(A, Ks):
    return sum(Kk.conj().T @ A @ Kk for Kk in Ks)

violations = 0
for trial in range(1000):
    V_M = np.random.uniform(0.1, 0.95)
    n_hat = np.random.randn(3); n_hat = n_hat/np.linalg.norm(n_hat)
    rho_M = state(V_M*n_hat)
    K_M = K(rho_M)
    r = np.random.uniform(0.1, 0.95)
    m_hat = np.random.randn(3); m_hat = m_hat/np.linalg.norm(m_hat)
    rho_E = state(r*m_hat)
    n_kraus = np.random.choice([2, 3, 4])
    Ks = random_cptp(n_kraus)
    var_rho_PhisK = variance(rho_E, apply_dual(K_M, Ks))
    var_Phirho_K = variance(apply_channel(rho_E, Ks), K_M)
    if var_rho_PhisK > var_Phirho_K + 1e-10:
        violations += 1
results[4] = violations == 0
print(f"  1000 random CPTP, violations: {violations} --> {'PASS' if results[4] else 'FAIL'}")

# CHECK 5: Theorem integ saturation along precession
print("\n[5] Theorem integ: Bures distance saturates along precession orbit")
V_M = 0.5
eta_M = np.arctanh(V_M)
rho_M = state([0, 0, V_M])
rho_E0 = 0.5*(np.eye(2) + sigma[1])
K_M_op = K(rho_M)

def bures_dist(r1, r2):
    sqrt1 = fractional_matrix_power(r1, 0.5)
    inner = sqrt1 @ r2 @ sqrt1
    sqrt_inner = fractional_matrix_power(inner, 0.5)
    F = np.real(np.trace(sqrt_inner))**2
    return 2*np.arccos(np.sqrt(min(F, 1.0)))

max_dev = 0
for t in [0.5, 1.0, np.pi/(4*eta_M), np.pi/(2*eta_M)]:
    U_t = expm(-I*t*K_M_op)
    rho_E_t = U_t @ rho_E0 @ U_t.conj().T
    d_B = bures_dist(rho_E0, rho_E_t)
    bound = 2*eta_M*t
    ratio = d_B/bound if bound > 0 else 0
    max_dev = max(max_dev, abs(ratio - 1.0))
results[5] = max_dev < 0.01
print(f"  Max deviation from saturation: {max_dev:.4f} --> {'PASS' if results[5] else 'FAIL'}")

# CHECK 6: Saturation ratio formula r*sin(theta)/sqrt(1-r^2*cos^2(theta))
print("\n[6] Saturation ratio: r*sin(theta)/sqrt(1 - r^2*cos^2(theta))")
max_err = 0
for V_M in [0.3, 0.5, 0.7, 0.9]:
    eta_M = np.arctanh(V_M)
    K_M_tl = -eta_M * sigma[3]
    for r in [0.3, 0.5, 0.7, 0.9, 1.0]:
        for theta_deg in [30, 45, 60, 90, 120]:
            theta = np.deg2rad(theta_deg)
            m = np.array([np.sin(theta), 0, np.cos(theta)])
            rho_E = state(r*m)
            n = np.array([0, 0, 1])
            if abs(np.sin(theta)) < 1e-8:
                continue
            k = np.cross(n, m)/np.sin(theta)
            O_sat = k[0]*sigma[1] + k[1]*sigma[2] + k[2]*sigma[3]
            comm = K_M_tl @ O_sat - O_sat @ K_M_tl
            d_O_dt = abs(np.real(I*np.trace(rho_E @ comm)))
            var_O = variance(rho_E, O_sat)
            var_KM = eta_M**2 * (1 - r**2*np.cos(theta)**2)
            bound = 2*np.sqrt(var_KM*var_O)
            ratio_actual = d_O_dt/bound if bound > 1e-10 else 0
            ratio_predicted = r*np.sin(theta)/np.sqrt(1 - r**2*np.cos(theta)**2)
            max_err = max(max_err, abs(ratio_actual - ratio_predicted))
results[6] = max_err < 1e-10
print(f"  V_M={{0.3,0.5,0.7,0.9}} x r={{0.3,0.5,0.7,0.9,1.0}} x theta={{30,45,60,90,120}}, max err: {max_err:.2e} --> {'PASS' if results[6] else 'FAIL'}")

# CHECK 7: Orthogonal pure state — min fidelity = cos^2(theta) for theta != pi/2
print("\n[7] Theorem tau-orth: orthogonal pure state iff theta=pi/2; min fidelity = cos^2(theta)")
V_M = 0.5
eta_M = np.arctanh(V_M)
rho_M = state([0, 0, V_M])
K_M_op = K(rho_M)

rho_E_eq = 0.5*(np.eye(2) + sigma[1])
t_orth = np.pi/(2*eta_M)
U_t = expm(-I*t_orth*K_M_op)
rho_E_t = U_t @ rho_E_eq @ U_t.conj().T
F_eq = np.real(np.trace(fractional_matrix_power(fractional_matrix_power(rho_E_eq,0.5)@rho_E_t@fractional_matrix_power(rho_E_eq,0.5),0.5)))**2
print(f"  At theta=90°: fidelity at tau_perp = {F_eq:.4f} (should be 0)")

m_60 = np.array([np.sin(np.pi/3), 0, np.cos(np.pi/3)])
rho_E_60 = 0.5*(np.eye(2) + m_60[0]*sigma[1] + m_60[2]*sigma[3])
F_60 = np.real(np.trace(fractional_matrix_power(fractional_matrix_power(rho_E_60,0.5)@(U_t@rho_E_60@U_t.conj().T)@fractional_matrix_power(rho_E_60,0.5),0.5)))**2
print(f"  At theta=60°: fidelity at tau_perp = {F_60:.4f} (should be cos^2(60°)=0.25)")
results[7] = F_eq < 0.001 and abs(F_60 - 0.25) < 0.01
print(f"  --> {'PASS' if results[7] else 'FAIL'}")

# CHECK 8: Operator-norm bound saturation
print("\n[8] Theorem opnorm: ||[K_M, O]||_op = 2*eta_M for orthogonal Pauli")
max_err = 0
for V_M in [0.5, 0.7, 0.9]:
    eta_M = np.arctanh(V_M)
    K_M_tl = -eta_M*sigma[3]
    for O in [sigma[1], sigma[2]]:
        comm = K_M_tl @ O - O @ K_M_tl
        op_norm = np.linalg.norm(comm, ord=2)
        expected = 2*eta_M
        max_err = max(max_err, abs(op_norm - expected))
results[8] = max_err < 1e-10
print(f"  Max error: {max_err:.2e} --> {'PASS' if results[8] else 'FAIL'}")

# CHECK 9: Bloch precession formula
print("\n[9] Theorem prec: Bloch precession formula for general (n,m)")
max_err = 0
np.random.seed(42)
# Test 1: original grid configuration
for V_M in [0.5, 0.7]:
    eta_M = np.arctanh(V_M)
    n_hat = np.array([0., 0., 1.])
    for theta_deg in [60, 90]:
        theta = np.deg2rad(theta_deg)
        m_hat = np.array([np.sin(theta), 0., np.cos(theta)])
        cos_th = np.dot(n_hat, m_hat)
        sin_th = np.sqrt(1-cos_th**2) if abs(1-cos_th**2) > 1e-12 else 1
        e_1 = (m_hat - cos_th*n_hat)/sin_th
        e_2 = np.cross(n_hat, e_1)
        for r in [0.5, 0.9]:
            rho_E0 = state(r*m_hat)
            for t in [0.5, 1.0, 2.0]:
                rho_M = state(V_M*n_hat)
                U_t = expm(-I*t*K(rho_M))
                rho_E_t = U_t @ rho_E0 @ U_t.conj().T
                rx_t = np.real(np.trace(rho_E_t @ sigma[1]))
                ry_t = np.real(np.trace(rho_E_t @ sigma[2]))
                rz_t = np.real(np.trace(rho_E_t @ sigma[3]))
                actual = np.array([rx_t, ry_t, rz_t])
                predicted = r*cos_th*n_hat + r*sin_th*(np.cos(2*eta_M*t)*e_1 - np.sin(2*eta_M*t)*e_2)
                err = np.linalg.norm(actual - predicted)
                max_err = max(max_err, err)
# Test 2: 50 random orientations (n, m, V, r, t)
for _ in range(50):
    n_hat_r = np.random.randn(3); n_hat_r /= np.linalg.norm(n_hat_r)
    m_hat_r = np.random.randn(3); m_hat_r /= np.linalg.norm(m_hat_r)
    cos_th = n_hat_r @ m_hat_r
    if abs(cos_th) > 0.999: continue
    sin_th = np.sqrt(1 - cos_th**2)
    e_1_r = (m_hat_r - cos_th*n_hat_r)/sin_th
    e_2_r = np.cross(n_hat_r, e_1_r)
    V_M = np.random.uniform(0.3, 0.95)
    eta_M = np.arctanh(V_M)
    r = np.random.uniform(0.3, 0.95)
    t = np.random.uniform(-2, 2)
    rho_M = state(V_M*n_hat_r)
    rho_E0 = state(r*m_hat_r)
    U_t = expm(-I*t*K(rho_M))
    rho_E_t = U_t @ rho_E0 @ U_t.conj().T
    actual = np.array([np.real(np.trace(rho_E_t @ sigma[i+1])) for i in range(3)])
    predicted = r*cos_th*n_hat_r + r*sin_th*(np.cos(2*eta_M*t)*e_1_r - np.sin(2*eta_M*t)*e_2_r)
    err = np.linalg.norm(actual - predicted)
    max_err = max(max_err, err)
results[9] = max_err < 1e-13
print(f"  Max error: {max_err:.2e} --> {'PASS' if results[9] else 'FAIL'}")

# CHECK 10: Work formula
print("\n[10] Theorem work: W = 2*r*sin(theta)*(h.e_1)")
max_err = 0
for V_M in [0.5, 0.7]:
    eta_M = np.arctanh(V_M)
    rho_M = state([0, 0, V_M])
    n_hat = np.array([0,0,1])
    for theta_deg in [60, 90]:
        theta = np.deg2rad(theta_deg)
        m_hat = np.array([np.sin(theta), 0., np.cos(theta)])
        cos_th = np.dot(n_hat, m_hat)
        sin_th = np.sqrt(1-cos_th**2)
        e_1 = (m_hat - cos_th*n_hat)/sin_th
        for r in [0.7, 1.0]:
            rho_E0 = state(r*m_hat)
            for h_vec in [np.array([1,0,0]), np.array([0,1,0]), np.array([0.5,0.3,0.7])]:
                H = h_vec[0]*sigma[1] + h_vec[1]*sigma[2] + h_vec[2]*sigma[3]
                E_0 = np.real(np.trace(rho_E0 @ H))
                t_half = np.pi/(2*eta_M)
                U_t = expm(-I*t_half*K(rho_M))
                rho_E_t = U_t @ rho_E0 @ U_t.conj().T
                E_t = np.real(np.trace(rho_E_t @ H))
                W = E_0 - E_t
                W_pred = 2*r*sin_th*np.dot(h_vec, e_1)
                max_err = max(max_err, abs(W - W_pred))
results[10] = max_err < 1e-10
print(f"  Max error: {max_err:.2e} --> {'PASS' if results[10] else 'FAIL'}")

# CHECK 11: KMS condition with t+i convention
print("\n[11] KMS condition G^+(t) = G^-(t+i)")
max_err = 0
p = 0.6
rho = np.diag([p, 1-p])
E01 = np.array([[0., 1.], [0., 0.]])
E10 = np.array([[0., 0.], [1., 0.]])
for X, Y, name in [(sigma[1], sigma[1], "(sx,sx)"), (sigma[1], sigma[2], "(sx,sy)"), (E01, E10, "(E01,E10)")]:
    for t in [0.5, 1.0]:
        rho_it = matpow(rho, I*t)
        rho_minus_it = matpow(rho, -I*t)
        G_plus = np.trace(rho @ X @ rho_it @ Y @ rho_minus_it)
        s = t + 1j
        rho_is = matpow(rho, I*s)
        rho_minus_is = matpow(rho, -I*s)
        G_minus = np.trace(rho @ rho_is @ Y @ rho_minus_is @ X)
        max_err = max(max_err, abs(G_plus - G_minus))
results[11] = max_err < 1e-13
print(f"  Max error: {max_err:.2e} --> {'PASS' if results[11] else 'FAIL'}")

# CHECK 12: Maximum at eta*tanh(eta)=1
print("\n[12] Var(K) maximum at eta*tanh(eta) = 1")
def f(e): return e*np.tanh(e) - 1
es = brentq(f, 0.5, 5)
Vs = np.tanh(es)
vs = es**2*(1-Vs**2)
results[12] = abs(es-1.19968) < 1e-4 and abs(Vs-0.83356) < 1e-4 and abs(vs-0.43923) < 1e-4
print(f"  eta*={es:.6f}, V*={Vs:.6f}, Var*={vs:.6f} --> {'PASS' if results[12] else 'FAIL'}")

# CHECK 13: GNS spectrum
print("\n[13] GNS: spectrum of Delta = {1, 1, e^(2*eta), e^(-2*eta)}")
rho = np.diag([0.7, 0.3])
expected = sorted([1, 1, 0.7/0.3, 0.3/0.7])
E_vals = []
for i in range(2):
    for j in range(2):
        Eij = np.zeros((2,2), dtype=complex)
        Eij[i,j] = 1
        Delta_E = rho @ Eij @ np.linalg.inv(rho)
        if abs(Eij[i,j]) > 1e-10:
            E_vals.append(np.real(Delta_E[i,j]))
E_vals_sorted = sorted(E_vals)
match = all(abs(a - b) < 1e-10 for a, b in zip(E_vals_sorted, expected))
results[13] = match
print(f"  Eigenvalues: {[f'{v:.4f}' for v in E_vals_sorted]}, expected {[f'{v:.4f}' for v in expected]} --> {'PASS' if results[13] else 'FAIL'}")

# CHECK 14: Sign convention -- d sigma_t(O)/dt|_0 = -i [K, O]
print("\n[14] Sign convention: d/dt sigma_t(O)|_0 = -i[K_M, O]")
p = 0.7
rho = np.diag([p, 1-p])
K_M = -logm(rho)
log_rho = logm(rho)
eps = 1e-7
sig_p = expm(I*eps*log_rho) @ sigma[1] @ expm(-I*eps*log_rho)
sig_m = expm(-I*eps*log_rho) @ sigma[1] @ expm(I*eps*log_rho)
deriv = (sig_p - sig_m)/(2*eps)
formula_minus = -I*(K_M @ sigma[1] - sigma[1] @ K_M)
match = np.allclose(deriv, formula_minus, atol=1e-5)
results[14] = match
print(f"  ||d/dt - (-i[K,O])|| ≈ 0: {match} --> {'PASS' if match else 'FAIL'}")

# CHECK 15: Kadison-Schwarz inequality (underlies Theorem monot)
print("\n[15] Kadison-Schwarz: Phi*(A^2) >= Phi*(A)^2 for unital 2-positive Phi*")
from scipy.linalg import sqrtm
def random_cptp_dual(seed, n_kraus=4):
    np.random.seed(seed)
    K_list = []
    for _ in range(n_kraus):
        K_list.append(np.random.randn(2, 2) + 1j*np.random.randn(2, 2))
    M = sum(K.conj().T @ K for K in K_list)
    M_inv_half = np.linalg.inv(sqrtm(M))
    K_list = [K @ M_inv_half for K in K_list]
    return lambda A: sum(K.conj().T @ A @ K for K in K_list)

violations = 0
min_eig_overall = 0
for seed in range(200):
    phi_d = random_cptp_dual(seed)
    np.random.seed(seed + 10000)
    H = np.random.randn(2,2) + 1j*np.random.randn(2,2)
    A = (H + H.conj().T) / 2
    LHS = phi_d(A @ A)
    RHS = phi_d(A) @ phi_d(A)
    eigs = np.linalg.eigvalsh(LHS - RHS)
    if np.min(eigs) < -1e-10:
        violations += 1
    min_eig_overall = min(min_eig_overall, np.min(eigs))
results[15] = violations == 0
print(f"  200 random CPTP x Hermitian A: violations = {violations}, min eig diff = {min_eig_overall:.2e}")
print(f"  --> {'PASS' if results[15] else 'FAIL'}")

# CHECK 16: Schrödinger-picture rate d<O>_E/dt = +i Tr(rho_E [K_M, O]) at t=0
print("\n[16] Schrödinger picture: d/dt Tr(rho_E(t) O)|_0 = +i Tr(rho_E [K_M, O])")
V_M = 0.5
rho_M = state([0., 0., V_M])
K_M_op = K(rho_M)
theta = np.pi/3
rho_E_16 = state([0.7*np.sin(theta), 0., 0.7*np.cos(theta)])
eps = 1e-7
max_err_16 = 0
for O_test in [sigma[1], sigma[2], sigma[3]]:
    U_p = expm(-I*eps*K_M_op)
    U_m = expm(I*eps*K_M_op)
    rho_E_p = U_p @ rho_E_16 @ U_p.conj().T
    rho_E_m = U_m @ rho_E_16 @ U_m.conj().T
    deriv_num = (np.real(np.trace(rho_E_p @ O_test)) - np.real(np.trace(rho_E_m @ O_test))) / (2*eps)
    formula = np.real(I * np.trace(rho_E_16 @ (K_M_op @ O_test - O_test @ K_M_op)))
    err = abs(deriv_num - formula)
    max_err_16 = max(max_err_16, err)
results[16] = max_err_16 < 1e-5
print(f"  Max error over {{sigma_x, sigma_y, sigma_z}}: {max_err_16:.2e}")
print(f"  --> {'PASS' if results[16] else 'FAIL'}")

print("\n" + "="*72)
print("SUMMARY")
print("="*72)
n_pass = sum(results.values())
n_total = len(results)
print(f"  {n_pass}/{n_total} checks passed")
print(f"  STATUS: {'ALL PASS' if n_pass == n_total else 'INVESTIGATE FAILURES'}")
