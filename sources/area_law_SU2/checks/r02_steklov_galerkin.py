#!/usr/bin/env python3
"""Referee item 6. Independent of the note's Jacobi matrices: direct Rayleigh-Ritz for the WEIGHTED Steklov problem on the unit ball of R^4,
    int_B w grad(phi).grad(zeta) dx = sigma int_{S^3} w phi zeta dS,  w=exp(rho x_1),
with polynomial trial functions phi = h_j(x_perp) * x_1^a * s^b, s=|x_perp|^2, in the sector j (h_j harmonic of degree j in 3 variables,
we use h_0=1, h_1=x_2, h_2=x_2^2-x_3^2). Ritz values are upper bounds on eigenvalues, so they test the claim from above;
the note's T^(j) truncations give the same values if and only if Step 2 is right.
All integrals by tensor Gauss rules in (r,theta) reduced coordinates, computed in exact-by-quadrature numpy."""
import numpy as np, scipy.linalg as sl, scipy.special as sp, sys
from numpy.polynomial.legendre import leggauss

def ritz(rho,j,deg=14,nr=90,nt=120):
    # coordinates: x_1=r cos t, x_perp = r sin t * omega, omega in S^2.
    # For sector j only the integral of h_j(omega)^2 on S^2 enters; take norm factor out, it cancels between K and M.
    gr,wr=leggauss(nr); r=(gr+1)/2; wr=wr/2
    gt,wt=leggauss(nt); t=(gt+1)*np.pi/2; wt=wt*np.pi/2
    # radial function of (x1,s): phi = (r sin t)^j Y_j(omega) x1^a s^b => write P(x1,y) = y^j x1^a y^(2b), y=|x_perp|
    basis=[(a,b) for a in range(deg+1) for b in range(deg+1) if a+2*b<=deg]
    n=len(basis)
    R,T=np.meshgrid(r,t,indexing='ij'); WR,WT=np.meshgrid(wr,wt,indexing='ij')
    x1=R*np.cos(T); y=R*np.sin(T)
    w=np.exp(rho*x1)
    # volume element in R^4 for functions P(x1,y)Y_j(omega): dx = dx1 y^2 dy domega = r^3 sin^2 t dr dt domega
    dV=R**3*np.sin(T)**2*WR*WT
    # gradient squared of F=P(x1,y)Y_j(omega) with Y_j on S^2, integrated over omega:
    #  |grad F|^2 = (P_x1^2+P_y^2) Y^2 + P^2 |grad_omega Y|^2 / y^2;  int |grad_omega Y|^2 = j(j+1) int Y^2.
    P=[];Px=[];Py=[]
    for (a,b) in basis:
        P.append(x1**a*y**(j+2*b))
        Px.append((a*x1**(a-1) if a>0 else 0*x1)*y**(j+2*b))
        Py.append(x1**a*((j+2*b)*y**(j+2*b-1) if (j+2*b)>0 else 0*y))
    P=np.array(P);Px=np.array(Px);Py=np.array(Py)
    K=np.zeros((n,n))
    W=(w*dV).ravel()
    PP=P.reshape(n,-1);PX=Px.reshape(n,-1);PY=Py.reshape(n,-1)
    K=(PX*W)@PX.T+(PY*W)@PY.T
    if j>0:
        safe=np.where(y.ravel()>1e-12,y.ravel(),1e-12)
        Q=PP/safe
        K+=j*(j+1)*(Q*W)@Q.T
    # boundary: r=1
    x1b=np.cos(t); yb=np.sin(t); wb=np.exp(rho*x1b)
    Pb=np.array([x1b**a*yb**(j+2*b) for (a,b) in basis])
    Wb=wb*yb**2*wt
    M=(Pb*Wb)@Pb.T
    # M is singular (polynomials vanishing on the sphere have infinite Steklov eigenvalue). Solve M v = mu (K+M) v with mu = 1/(sigma+1).
    Ks=K+M; Ks=(Ks+Ks.T)/2; M=(M+M.T)/2
    e,V=np.linalg.eigh(Ks); keep=e>e.max()*1e-14
    S=V[:,keep]/np.sqrt(e[keep])
    mu=np.linalg.eigvalsh(S.T@M@S)
    mu=np.sort(mu)[::-1]
    mu=mu[mu>1e-10]
    return 1/mu-1

def jacobi(rho,j,n=80):
    k=rho/2
    # continued fraction r_nu = 1/(2(nu+1)/k + r_{nu+1}), started far out
    N=n+j+60; rr=np.zeros(N+2); rr[N+1]=k/(2*(N+2))
    for nu in range(N,0,-1): rr[nu]=1/(2*(nu+1)/k+rr[nu+1])
    d=np.array([(m+j)+k*rr[m+j+1] for m in range(n)])
    lam=j+1
    # J^(j) off-diagonals for normalised Gegenbauer C^(lam)_n: a_n = 0.5*sqrt((n+1)(n+2lam)/((n+lam)(n+lam+1)))
    off=np.array([0.5*np.sqrt((m+1)*(m+2*lam)/((m+lam)*(m+lam+1))) for m in range(n-1)])
    T=np.diag(d)-k*(np.diag(off,1)+np.diag(off,-1))
    return np.sort(np.linalg.eigvalsh(T))

print("rho   sector   Ritz lowest three (deg 14)                 Jacobi lowest three             max|diff| over first 3")
allok=True; minj0=[]
for rho in (0.5,1.0,2.0,3.0,4.0,5.0,6.0,6.22,8.0,10.0,14.0):
    for j in (0,1,2):
        R=ritz(rho,j)[:3]; Jm=jacobi(rho,j)[:3]; diff=np.abs(R-Jm).max()
        print(f"{rho:5.2f}  j={j}   {R[0]:.8f} {R[1]:.8f} {R[2]:.8f}   {Jm[0]:.8f} {Jm[1]:.8f} {Jm[2]:.8f}   {diff:.2e}")
        allok&=(diff<1e-3)
        if j==0: minj0.append((rho,Jm[1]))
print("VERDICT Ritz (independent) agrees with Jacobi T^(j), j=0,1,2, to 1e-3 on the grid:", "PASS" if allok else "FAIL")
ok=all(v>=1-1e-9 for r,v in minj0 if r<=4)
print("VERDICT sigma_2 of sector j=0 >= 1 for rho<=4:", "PASS" if ok else "FAIL", [(r,round(v,5)) for r,v in minj0])
# does the j=0 second eigenvalue ever cross 1 from below at larger rho?
print("large rho scan of sector j=0 second eigenvalue (Jacobi n=400):")
for rho in (4,8,12,16,20,30,50,100,200):
    print(f"  rho={rho}: sigma_2^(0)={jacobi(float(rho),0,n=400)[1]:.6f}  sigma_1^(1)={jacobi(float(rho),1,n=400)[0]:.6f}")
