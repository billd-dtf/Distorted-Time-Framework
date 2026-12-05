"""Plot the a0 bend (DTF, g_dtf) against the raw no-a0 curve (g = g_bar) and their delta."""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
c=2.99792458e8; Mpc=3.0856775815e22
a0=c*(67.4e3/Mpc)/(2*np.pi)
g_dtf=lambda gb,a0: np.sqrt((gb**2+gb*np.sqrt(gb**2+4*a0**2))/2)
gb=np.logspace(-13,-7,600); gd=g_dtf(gb,a0)
fig,(ax,bx,cx)=plt.subplots(3,1,figsize=(8,11),sharex=True,gridspec_kw={"height_ratios":[3,1.4,1.4]})
ax.loglog(gb,gb,"--",c="gray",label=r"raw, no $a_0$: $g=g_{bar}$")
ax.loglog(gb,gd,c="C3",lw=2,label=r"DTF $a_0$ bend")
ax.fill_between(gb,gb,gd,color="C3",alpha=.15,label="delta")
ax.axvline(a0,c="k",ls=":",lw=1); ax.text(a0*1.1,gb[0]*30,r"$a_0=cH_0/2\pi$",rotation=90,va="bottom")
ax.set_ylabel(r"$g$ (m/s$^2$)"); ax.legend(); ax.grid(alpha=.3,which="both")
ax.set_title(f"a0 bend vs raw curve   (a0 = {a0:.3e} m/s$^2$)")
bx.semilogx(gb,gd-gb,c="C3"); bx.set_ylabel(r"$\Delta g=g_{DTF}-g_{bar}$ (m/s$^2$)"); bx.grid(alpha=.3)
cx.semilogx(gb,np.log10(gd/gb),c="C0"); cx.set_ylabel("delta (dex)"); cx.set_xlabel(r"$g_{bar}$ (m/s$^2$)"); cx.grid(alpha=.3)
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"DTF_a0_bend.png")
fig.tight_layout(); fig.savefig(out,dpi=150); print(out)
i=np.argmax(gd-gb); print("max abs delta at g_bar=%.2e: %.2e"%(gb[i],(gd-gb)[i]))
