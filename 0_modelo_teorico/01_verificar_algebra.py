"""Verificação simbólica das Proposições 1-3 da Seção 2 (modelo de dois períodos).
x = sigma_g^2 (risco fiscal), c = sigma_u^2 (volatilidade da taxa real)."""
import sympy as sp
f,D,a,psi,mu,x,c,r,k=sp.symbols('f D a psi mu x c r k',positive=True)
L=D*(1+r)+a*mu**2*x*f**2+psi/2*((1-mu*f)**2*x+(D-f)**2*c)          # Lema 2, eq. (5)
fs=sp.solve(sp.diff(L,f),f)[0]; M=(2*a+psi)*mu**2*x+psi*c
chk=lambda nome,expr,alvo: print(f'{nome:45s}', 'OK' if sp.simplify(expr-alvo)==0 else 'FALHOU')
chk('Segunda derivada (convexidade)',sp.diff(L,f,2),2*a*mu**2*x+psi*(mu**2*x+c))
chk('f* (eq. 7)',fs,psi*(mu*x+c*D)/M)
chk('D - f* (limiar D*)',D-fs,mu*x*((2*a+psi)*mu*D-psi)/M)
s=1-fs/D
chk('s* (eq. 7)',s,mu*x*((2*a+psi)*mu*D-psi)/(D*M))
chk('ds*/dD (Prop. 1c)',sp.diff(s,D),mu*psi*x/(D**2*M))
chk('df*/dx (Prop. 2b)',sp.diff(fs,x),-psi*c*mu*((2*a+psi)*mu*D-psi)/M**2)
tp=a*mu**2*x*fs
chk('dtp*/dx (Prop. 2a)',sp.diff(tp,x),a*mu**2*psi*((2*a+psi)*mu**3*x**2+2*psi*c*mu*x+psi*c**2*D)/M**2)
sx=sp.diff(s,x)
chk('d2s*/dx dD (Prop. 2e)',sp.diff(sx,D),c*mu*psi**2/(D**2*M**2))
chk('ds*/dx = 0 em D = D* (Prop. 2e)',sx.subs(D,psi/((2*a+psi)*mu)),0)
chk('ds*/dmu (Prop. 2d)',sp.diff(s,mu),psi*x*(c*(2*(2*a+psi)*mu*D-psi)+(2*a+psi)*mu**2*x)/(D*M**2))
chk('df*/da (Prop. 3b)',sp.diff(fs,a),-2*mu**2*psi*x*(mu*x+c*D)/M**2)
chk('df*/dc (Prop. 3b)',sp.diff(fs,c),mu*psi*x*((2*a+psi)*mu*D-psi)/M**2)
chk('dtp*/da (Prop. 3b)',sp.diff(tp,a),mu**2*x*psi**2*(mu*x+c*D)*(mu**2*x+c)/M**2)
sk=s.subs({a:k*a,c:k*c})
chk('ds*/dk em k=1 (Prop. 3c)',sp.diff(sk,k).subs(k,1),mu*psi*x*(2*a*mu**2*x-psi*c*(mu*D-1))/(D*M**2))
print('Limite de s* quando D -> oo:',sp.simplify(sp.limit(s,D,sp.oo)))
