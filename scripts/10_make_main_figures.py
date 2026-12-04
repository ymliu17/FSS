"""OPTION B propagation: regenerate Figure 2, Figure S2, and Tables S5A/S5B with the
equal-weight FSS as the marker of record (locked formula + locked univariable logistic link)."""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss
import statsmodels.api as sm
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id as norm
from facial_signature import plotting as _figstyle
from facial_signature.paths import legacy
D2 = legacy("D2_early_session")
E1 = legacy("E1_external_psopt")
FIG = ROOT / "analysis_outputs/figures"; SUP = ROOT / "analysis_outputs/supplement"; AOUT = ROOT / "analysis_outputs"
FIG.mkdir(parents=True, exist_ok=True); SUP.mkdir(parents=True, exist_ok=True)
BR, PS, GRAY, INK = "#007C92", "#009B76", "#bdbdbd", "#333333"
F, D = tc.PRIMARY_TOP3, tc.PRIMARY_DIRECTIONS
SEED = 42
b = tc.load_breathe(); p = tc.load_psopt()
filt = tc.qc_filter(tc.common_candidates(b, p))
d = b.dropna(subset=F + ["ef_change", "ef_responder"]).reset_index(drop=True)
te = p.dropna(subset=F + ["ef_change", "ef_responder"]).reset_index(drop=True)
yb = d["ef_responder"].astype(int).to_numpy(); yt = te["ef_responder"].astype(int).to_numpy()
ycb = pd.to_numeric(d["ef_change"], errors="coerce").to_numpy()
yct = pd.to_numeric(te["ef_change"], errors="coerce").to_numpy()
n = len(d)
def style(ax):
    ax.spines[["top","right"]].set_visible(False); ax.grid(True,color="#e8e8e8",lw=0.7,zorder=0); ax.set_axisbelow(True)
def letter(ax,s,dx=-0.16):
    ax.text(dx,1.06,s,transform=ax.transAxes,fontsize=21,fontweight="bold",va="bottom",ha="left")
def ptxt(pv): return "p < 0.001" if pv<0.001 else f"p = {pv:.3f}"
def pair_title(fig_,axl,axr,text,color,pad=0.015):
    p1,p2=axl.get_position(),axr.get_position()
    fig_.text((p1.x0+p2.x1)/2,max(p1.y1,p2.y1)+pad,text,ha="center",va="bottom",
              color=color,fontweight="bold",fontsize=15)

# ---- FSS scores ----
Xb = d[F].apply(pd.to_numeric,errors="coerce"); Xb = Xb.fillna(Xb.median())
mu_b, sd_b = Xb.mean(), Xb.std().replace(0,1)
fss_fix = tc.facial_signature_score(d, feats=F, mu=mu_b, sd=sd_b, directions=D).to_numpy()
Xp = te[F].apply(pd.to_numeric,errors="coerce"); Xp = Xp.fillna(Xp.median())
mu_p, sd_p = Xp.mean(), Xp.std().replace(0,1)
fss_froz = tc.facial_signature_score(te, feats=F, mu=mu_b, sd=sd_b, directions=D).to_numpy()
fss_reca = tc.facial_signature_score(te, feats=F, mu=mu_p, sd=sd_p, directions=D).to_numpy()
link = sm.Logit(yb, sm.add_constant(fss_fix)).fit(disp=0)
# nested FSS (vectorised reselection)
X = d[filt].apply(pd.to_numeric,errors="coerce").to_numpy(float)
au = np.array([tc.feature_au(f) for f in filt])
def select_on(mask, ych):
    Xs=X[mask]; ys=ych[mask]; dfree=mask.sum()-2
    Rs=np.apply_along_axis(stats.rankdata,0,Xs); Rsc=Rs-Rs.mean(0); Rsn=np.sqrt((Rsc**2).sum(0))
    ry=stats.rankdata(ys); ryc=ry-ry.mean(); ryn=np.sqrt((ryc**2).sum())
    sr=(Rsc.T@ryc)/(Rsn*ryn)
    with np.errstate(divide="ignore",invalid="ignore"): ts=sr*np.sqrt(dfree/(1-sr**2))
    sp=2*stats.t.sf(np.abs(ts),dfree); idx=np.where((sp<0.05)&np.isfinite(sr))[0]
    if len(idx)==0: return [],[]
    order=idx[np.argsort(-np.abs(sr[idx]))]
    rr=[(i,au[i],np.sign(sr[i]),abs(tc.biweight_midcorr(pd.Series(Xs[:,i]),pd.Series(ys)))) for i in order]
    bd=pd.DataFrame(rr,columns=["i","au","sign","abs_b"])
    best=bd.sort_values("abs_b",ascending=False).drop_duplicates("au").reset_index(drop=True)
    rk=best.sort_values("abs_b",ascending=False).reset_index(drop=True); top=rk.head(3).copy()
    if top["sign"].nunique()<2:
        miss=rk[rk["sign"]==-top["sign"].iloc[0]]
        if len(miss): top=pd.concat([top.iloc[:-1],miss.head(1)])
    return top["i"].astype(int).tolist(), top["sign"].tolist()
fss_nest=np.full(n,np.nan)
for i in range(n):
    tr=np.ones(n,bool); tr[i]=False
    cols,signs=select_on(tr,ycb)
    if not cols: continue
    Xt=X[tr][:,cols]; mu=Xt.mean(0); sd=Xt.std(0); sd[sd==0]=1
    fss_nest[i]=float(np.mean(np.array(signs)*((X[i,cols]-mu)/sd)))
okn=~np.isnan(fss_nest)
def bootci(yv,sc,nb=2000,seed=SEED):
    rng=np.random.default_rng(seed); o=[]
    for _ in range(nb):
        i=rng.integers(0,len(yv),len(yv))
        if len(np.unique(yv[i]))>1: o.append(roc_auc_score(yv[i],sc[i]))
    return float(np.percentile(o,2.5)),float(np.percentile(o,97.5))
def calib(yv,pr):
    e=1e-6; pr=np.clip(pr,e,1-e); lg=np.log(pr/(1-pr))
    m=sm.Logit(yv,sm.add_constant(lg)).fit(disp=0)
    return float(m.params[1]),float(m.params[0]),float(brier_score_loss(yv,pr))

# ---- interval series (recompute; FSS) ----
bw=tc._prep_breathe_windows(); pw=tc._prep_psopt_windows()
lb=b.copy(); lb["subject_id"]=norm(lb["subject_id"].astype(str))
B_A,B_L,B_H,B_R,B_P=[],[],[],[],[]
for frac in (0.25,0.50,1.0):
    s=D2.sig_from(D2.cut(bw,"pct",frac)); s["subject_id"]=norm(s["subject_id"].astype(str))
    dd=s[["subject_id"]+F].merge(lb[["subject_id","ef_responder","ef_change"]],on="subject_id",
        how="inner").dropna(subset=F+["ef_responder","ef_change"]).reset_index(drop=True)
    Xi=dd[F].apply(pd.to_numeric,errors="coerce"); Xi=Xi.fillna(Xi.median())
    f_=tc.facial_signature_score(dd,feats=F,mu=Xi.mean(),sd=Xi.std().replace(0,1),directions=D).to_numpy()
    yv=dd["ef_responder"].astype(int).to_numpy(); a_=roc_auc_score(yv,f_); lo,hi=bootci(yv,f_)
    r_,pr_=stats.spearmanr(f_,pd.to_numeric(dd["ef_change"],errors="coerce"))
    B_A.append(a_); B_L.append(lo); B_H.append(hi); B_R.append(r_); B_P.append(pr_)
P_A,P_L,P_H,P_R,P_P=[],[],[],[],[]
for frac in (0.25,0.50):
    ps_=E1.merge_psopt(E1.sig_from(E1.cut(pw,"pct",frac))).dropna(subset=F+["ef_responder","ef_change"]).reset_index(drop=True)
    Xi=ps_[F].apply(pd.to_numeric,errors="coerce"); Xi=Xi.fillna(Xi.median())
    f_=tc.facial_signature_score(ps_,feats=F,mu=Xi.mean(),sd=Xi.std().replace(0,1),directions=D).to_numpy()
    yv=ps_["ef_responder"].astype(int).to_numpy(); a_=roc_auc_score(yv,f_); lo,hi=bootci(yv,f_)
    r_,pr_=stats.spearmanr(f_,pd.to_numeric(ps_["ef_change"],errors="coerce"))
    P_A.append(a_); P_L.append(lo); P_H.append(hi); P_R.append(r_); P_P.append(pr_)
a_rc=roc_auc_score(yt,fss_reca); lo_rc,hi_rc=bootci(yt,fss_reca); r_rc,p_rc=stats.spearmanr(fss_reca,yct)
P_A.append(a_rc); P_L.append(lo_rc); P_H.append(hi_rc); P_R.append(r_rc); P_P.append(p_rc)
xx=np.arange(3); labs=["First\n25%","First\n50%","Full\ncourse"]

# ================= FIGURE 2 =================
def draw_roc(ax):
    for y_,sc,c,ls,lab in [(yb[okn],fss_nest[okn],BR,"-","BREATHE nested LOSO"),
                           (yb,fss_fix,BR,"--","BREATHE fixed-signature"),
                           (yt,fss_froz,PS,"-","PSOPT frozen"),
                           (yt,fss_reca,PS,"--","PSOPT recalibrated")]:
        a=roc_auc_score(y_,sc); fpr,tpr,_=roc_curve(y_,sc)
        ax.plot(fpr,tpr,color=c,ls=ls,lw=2.6,zorder=3,label=f"{lab} ({a:.2f})")
    ax.plot([0,1],[0,1],color=GRAY,lw=1.2,zorder=1)
    ax.set_xlim(-.02,1.02); ax.set_ylim(-.02,1.02); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right",fontsize=11,frameon=False,handlelength=1.8); style(ax); ax.grid(False)
def scatter(ax,fss,yc,color,title,clip=None):
    r,pv=stats.spearmanr(fss,yc); nn=len(fss)
    ax.scatter(fss,yc,s=34,color=color,alpha=.75,edgecolor="white",lw=.5,zorder=3)
    b1,b0=np.polyfit(fss,yc,1); xs=np.linspace(fss.min(),fss.max(),100); yh=b0+b1*xs
    res=yc-(b0+b1*fss); s2=res@res/(nn-2); sxx=np.sum((fss-fss.mean())**2)
    se=np.sqrt(s2*(1/nn+(xs-fss.mean())**2/sxx)); tv=stats.t.ppf(.975,nn-2)
    ax.fill_between(xs,yh-tv*se,yh+tv*se,color=color,alpha=.15,zorder=1)
    ax.plot(xs,yh,color=color,lw=2,zorder=2); ax.axhline(0,color=GRAY,lw=.9,zorder=1)
    if clip: ax.set_ylim(*clip)
    ax.text(.05,.96,f"ρ = {r:.2f}\n{ptxt(pv)}",transform=ax.transAxes,va="top",fontsize=13)
    ax.set_xlabel("FSS (z)"); ax.set_ylabel("EF change")
    ax.set_title(title,color=color,fontweight="bold",fontsize=15); style(ax)
def draw_auc(ax,color,A,L,H,mk):
    ax.axhline(.5,color=GRAY,lw=1,ls=":",zorder=1)
    ax.errorbar(xx,A,yerr=[np.array(A)-L,np.array(H)-np.array(A)],fmt="-"+mk,color=color,lw=2.4,ms=9,capsize=5,zorder=3)
    for xi,v in zip(xx,A): ax.annotate(f"{v:.2f}",(xi,v),textcoords="offset points",xytext=(9,5),fontsize=11,color=color)
    ax.set_ylabel("AUROC"); ax.set_ylim(.45,1.0); ax.set_xlim(-.4,2.4)
    ax.set_xticks(xx); ax.set_xticklabels(labs); style(ax)
def draw_rho(ax,color,R,PP,mk):
    ax.axhline(0,color=GRAY,lw=1,zorder=1); ax.plot(xx,R,"-"+mk,color=color,lw=2.4,ms=9,zorder=3)
    for xi,v,pv in zip(xx,R,PP): ax.annotate(f"ρ = {v:.2f}\n{ptxt(pv)}",(xi,v),textcoords="offset points",xytext=(0,11),ha="center",fontsize=10.5,color=color)
    ax.set_ylabel("Spearman ρ with EF change"); ax.set_ylim(-.05,.66); ax.set_xlim(-.4,2.4)
    ax.set_xticks(xx); ax.set_xticklabels(labs); style(ax)
fig=plt.figure(figsize=(20,13)); outer=gridspec.GridSpec(2,3,figure=fig,hspace=.30,wspace=.45)
axB=fig.add_subplot(outer[0,0]); draw_roc(axB); letter(axB,"B",dx=-.22)
gsC=outer[0,1:3].subgridspec(1,2,wspace=.42)
axCb,axCp=fig.add_subplot(gsC[0]),fig.add_subplot(gsC[1])
scatter(axCb,fss_fix,ycb,BR,"BREATHE (internal)",clip=(-2.0,2.3)); scatter(axCp,fss_reca,yct,PS,"PSOPT (external)")
letter(axCb,"C",dx=-.20)
r1=outer[1,:].subgridspec(1,4,wspace=.55)
axDa,axDr=fig.add_subplot(r1[0]),fig.add_subplot(r1[1])
axEa,axEr=fig.add_subplot(r1[2]),fig.add_subplot(r1[3])
draw_auc(axDa,BR,B_A,B_L,B_H,"o"); draw_rho(axDr,BR,B_R,B_P,"o")
draw_auc(axEa,PS,P_A,P_L,P_H,"s"); draw_rho(axEr,PS,P_R,P_P,"s")
letter(axDa,"D",dx=-.34); letter(axEa,"E",dx=-.34)
pair_title(fig,axDa,axDr,"BREATHE — interval analysis (internal)",BR)
pair_title(fig,axEa,axEr,"PSOPT — interval analysis (recalibrated)",PS)
fig.savefig(FIG/"figure2_new.png",dpi=300,bbox_inches="tight"); fig.savefig(FIG/"figure2_new.pdf",bbox_inches="tight"); plt.close(fig)
for nm,fn in [("roc",None)]: pass
f=plt.figure(figsize=(7.2,7)); draw_roc(f.add_subplot(111))
f.savefig(FIG/"fig_roc.png",dpi=300,bbox_inches="tight"); f.savefig(FIG/"fig_roc.pdf",bbox_inches="tight"); plt.close(f)
f=plt.figure(figsize=(13,6)); g=f.add_gridspec(1,2,wspace=.28)
scatter(f.add_subplot(g[0]),fss_fix,ycb,BR,"BREATHE (internal)",clip=(-2.0,2.3)); scatter(f.add_subplot(g[1]),fss_reca,yct,PS,"PSOPT (external)")
f.savefig(FIG/"fig_fss_scatter.png",dpi=300,bbox_inches="tight"); f.savefig(FIG/"fig_fss_scatter.pdf",bbox_inches="tight"); plt.close(f)
f=plt.figure(figsize=(21,5.4)); g=f.add_gridspec(1,4,wspace=.5)
a0,a1_,a2,a3=(f.add_subplot(g[i]) for i in range(4))
draw_auc(a0,BR,B_A,B_L,B_H,"o"); draw_rho(a1_,BR,B_R,B_P,"o")
draw_auc(a2,PS,P_A,P_L,P_H,"s"); draw_rho(a3,PS,P_R,P_P,"s")
pair_title(f,a0,a1_,"BREATHE — interval analysis (internal)",BR); pair_title(f,a2,a3,"PSOPT — interval analysis (recalibrated)",PS)
f.savefig(FIG/"fig_interval.png",dpi=300,bbox_inches="tight"); f.savefig(FIG/"fig_interval.pdf",bbox_inches="tight"); plt.close(f)

# ================= FIGURE S2 =================
perm=pd.read_csv(AOUT/"permutation/fss_permutation.csv").set_index("test")
ni=pd.read_csv(AOUT/"permutation/fss_null_internal.csv")["perm_auroc"].to_numpy()
ne=pd.read_csv(AOUT/"permutation/fss_null_external.csv")["perm_auroc"].to_numpy()
fig,axes=plt.subplots(2,2,figsize=(14,11))
for ax,null,key,col,ttl in [(axes[0,0],ni,"internal_full_pipeline_FSS",BR,"BREATHE: full-pipeline permutation"),
                            (axes[0,1],ne,"external_frozen_FSS",PS,"PSOPT: conditional permutation (frozen FSS)")]:
    obs=perm.loc[key,"observed"]; pv=perm.loc[key,"p"]
    cts,_,_=ax.hist(null,bins=30,color="#d7d7d7",edgecolor="white",lw=.4,zorder=2)
    ax.hist(null[null>=obs],bins=30,range=(null.min(),null.max()),color=col,alpha=.55,edgecolor="white",lw=.4,zorder=3)
    ym=cts.max(); ax.plot([obs,obs],[0,ym*1.02],color="k",lw=2.2,zorder=4); ax.set_ylim(0,ym*1.42)
    ax.set_xlabel("Permuted AUROC"); ax.set_ylabel("Count"); ax.set_title(ttl,color=col,fontweight="bold",fontsize=14)
    ax.legend(handles=[Line2D([0],[0],color="k",lw=2.2,label=f"Observed AUROC = {obs:.2f}"),
        Patch(facecolor=col,alpha=.55,edgecolor="white",label=f"Permuted ≥ observed (p = {pv:.3f})"),
        Line2D([0],[0],color="none",label=f"Null mean = {perm.loc[key,'null_mean']:.2f}, {int(perm.loc[key,'n_perm'])} permutations")],
        loc="upper left",fontsize=10.5,frameon=False,handlelength=1.6); style(ax)
for ax,(nm,sc) in zip([axes[1,0],axes[1,1]],[("Frozen standardisation",fss_froz),("Site recalibration",fss_reca)]):
    pr=link.predict(sm.add_constant(sc)); sl,ic,br=calib(yt,pr)
    q=pd.qcut(pr,4,labels=False,duplicates="drop")
    xm=[pr[q==i].mean() for i in sorted(set(q))]; ym=[yt[q==i].mean() for i in sorted(set(q))]
    ax.plot([0,1],[0,1],color=GRAY,lw=1.3,ls="--",zorder=1); ax.plot(xm,ym,"-o",color=PS,lw=2.4,ms=11,zorder=3)
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed responder fraction")
    ax.set_title(f"PSOPT calibration: {nm}",color=PS,fontweight="bold",fontsize=14)
    ax.text(.04,.96,f"slope = {sl:.2f}\nintercept = {ic:.2f}\nBrier = {br:.3f}",transform=ax.transAxes,va="top",fontsize=12); style(ax)
for ax,L in zip(axes.ravel(),"ABCD"): ax.text(-.15,1.06,L,transform=ax.transAxes,fontsize=21,fontweight="bold")
fig.tight_layout(); fig.savefig(FIG/"figureS2.png",dpi=300,bbox_inches="tight"); fig.savefig(FIG/"figureS2.pdf",bbox_inches="tight"); plt.close(fig)

# ================= TABLES S5A / S5B =================
S5A=[{"item":"Marker of record","value":"Equal-weight Facial Signature Score (FSS); no fitted feature weights"},
 {"item":"FSS formula","value":"FSS = [-z(training_sd_early_late_change_AU10_mean) - z(training_sd_session_sd_AU17_mean) + z(training_median_session_median_AU05_mean)] / 3"},
 {"item":"Probability link (locked, development-fitted)","value":f"logit(p) = {link.params[0]:+.4f} {link.params[1]:+.4f} x FSS"},
 {"item":"Discrimination","value":"AUROC of the FSS; the link is monotone so AUROC is identical on the probability scale"},
 {"item":"Standardisation","value":"z-scoring of each feature; parameters estimated on development data only (frozen) or re-estimated from the external predictor distribution alone (recalibration sensitivity analysis)"},
 {"item":"Nominal operating threshold","value":"0.50 (predicted probability)"},
 {"item":"Secondary continuous model","value":"Ridge regression (alpha = 1.0) on z-scored EF change, retained as a secondary predictive analysis"}]
for f_,m_,s_ in zip(F,mu_b.values,sd_b.values):
    S5A.append({"item":f"Development scaling (mean, SD): {f_}","value":f"{m_:.4f}, {s_:.4f}"})
pd.DataFrame(S5A).to_csv(SUP/"TableS5A_model_specification.csv",index=False)
rB=[]
a_n=roc_auc_score(yb[okn],fss_nest[okn]); l_n,h_n=bootci(yb[okn],fss_nest[okn]); r_n,pn=stats.spearmanr(fss_nest[okn],ycb[okn])
rB.append(dict(cohort_analysis="BREATHE nested LOSO (FSS)",n=int(okn.sum()),
    model_status="features, direction alignment and scaling re-derived within each fold",
    auroc=round(a_n,3),ci95=f"{l_n:.2f}-{h_n:.2f}",spearman_rho=round(r_n,3),spearman_p=f"{pn:.3g}",
    brier="",calib_slope="",calib_intercept=""))
a_f=roc_auc_score(yb,fss_fix); l_f,h_f=bootci(yb,fss_fix); r_f,pf=stats.spearmanr(fss_fix,ycb)
sl,ic,br=calib(yb,link.predict(sm.add_constant(fss_fix)))
rB.append(dict(cohort_analysis="BREATHE fixed-signature (FSS)",n=len(yb),
    model_status="features fixed on the full development cohort; development scaling",
    auroc=round(a_f,3),ci95=f"{l_f:.2f}-{h_f:.2f}",spearman_rho=round(r_f,3),spearman_p=f"{pf:.3g}",
    brier=round(br,3),calib_slope="1.00 (by construction)",calib_intercept="0.00 (by construction)"))
for nm,sc,stat in [("PSOPT frozen (FSS)",fss_froz,"locked FSS formula + locked link; frozen standardisation"),
                   ("PSOPT recalibrated (FSS)",fss_reca,"locked FSS formula + locked link; standardisation re-estimated (outcome-independent)")]:
    a_=roc_auc_score(yt,sc); l_,h_=bootci(yt,sc); r_,pr_=stats.spearmanr(sc,yct)
    sl,ic,br=calib(yt,link.predict(sm.add_constant(sc)))
    rB.append(dict(cohort_analysis=nm,n=len(yt),model_status=stat,auroc=round(a_,3),ci95=f"{l_:.2f}-{h_:.2f}",
        spearman_rho=round(r_,3),spearman_p=f"{pr_:.3f}",brier=round(br,3),calib_slope=round(sl,2),calib_intercept=round(ic,2)))
pd.DataFrame(rB).to_csv(SUP/"TableS5B_primary_validation.csv",index=False)
S5C=[]
for nm,A,L,H,R,PP,ss in [("BREATHE",B_A,B_L,B_H,B_R,B_P,["first 25%","first 50%","full course"]),
                          ("PSOPT",P_A,P_L,P_H,P_R,P_P,["first 25%","first 50%","full course"])]:
    for i,iv in enumerate(ss):
        S5C.append(dict(cohort=nm,interval=iv,
            pipeline="features rebuilt from window-level data (interval analysis)",
            scaling=("internal (development)" if nm=="BREATHE" else "outcome-independent recalibration"),
            auroc=round(A[i],3),ci95=f"{L[i]:.2f}-{H[i]:.2f}",
            spearman_rho=round(R[i],3),p=("<0.001" if PP[i]<0.001 else f"{PP[i]:.3f}")))
pd.DataFrame(S5C).to_csv(SUP/"TableS5C_early_course.csv",index=False)
print("Updated: figure2_new, fig_roc, fig_fss_scatter, fig_interval, figureS2, TableS5A/S5B/S5C")
print(f"LINK: logit(p) = {link.params[0]:+.4f} {link.params[1]:+.4f} * FSS")
