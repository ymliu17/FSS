"""Supplementary Tables S2, S6, S7A + Supplementary Figures S1-S3 (AU05 primary)."""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss
from facial_signature import core as tc
from facial_signature import plotting as _figstyle
OUT = ROOT / "analysis_outputs/supplement"; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "analysis_outputs/figures"; AOUT = ROOT / "analysis_outputs"
FIG.mkdir(parents=True, exist_ok=True)
F, D = tc.PRIMARY_TOP3, tc.PRIMARY_DIRECTIONS
BR, PS, GRAY, INK = "#007C92", "#009B76", "#bdbdbd", "#333333"
b = tc.load_breathe(); p = tc.load_psopt()

# ---------------- Table S2: participant flow / analysis-specific N ----------------
S2 = [
 ("BREATHE","Source records","-",123,20,103,"No usable session video","facial signature"),
 ("BREATHE","Outcome linkage","-",103,13,90,"No linked pre/post EF assessment","EF pre/post"),
 ("BREATHE","EF change computable","-",90,2,88,"Responder label present but EF change not computable","ef_change"),
 ("BREATHE","Primary nested LOSO model","full course",88,1,87,"Incomplete AU10 feature","3 features + ef_change/responder"),
 ("BREATHE","Fixed-signature LOSO","full course",88,1,87,"Incomplete AU10 feature","3 features + ef_responder"),
 ("BREATHE","FSS-EF association","full course",88,1,87,"Incomplete AU10 feature","3 features + ef_change"),
 ("BREATHE","Behavioral incremental model (primary analysis)","full course",87,4,83,"Missing fatigue/accuracy/IIV-RT","3 features + ef_change + fatigue,accuracy,IIV-RT"),
 ("BREATHE","Behavioral incremental model (interval reconstruction)","full course",88,4,84,"Missing fatigue/accuracy/IIV-RT","as above (interval-rebuilt)"),
 ("BREATHE","Behavioral incremental model","first 50%",82,4,78,"Missing behavioral covariates or non-computable interval features","as above (interval-rebuilt)"),
 ("BREATHE","Behavioral incremental model","first 25%",71,3,68,"Missing behavioral covariates or non-computable interval features","as above (interval-rebuilt)"),
 ("BREATHE","Baseline-characteristics model","full course",87,2,85,"Missing age/sex/education/ADSCT","3 features + ef_change + age,sex,education,ADSCT"),
 ("BREATHE","Baseline-characteristics model","first 50%",82,1,81,"Missing covariates or non-computable interval features","as above (interval-rebuilt)"),
 ("BREATHE","Baseline-characteristics model","first 25%",71,1,70,"Missing covariates or non-computable interval features","as above (interval-rebuilt)"),
 ("BREATHE","Baseline-EF sensitivity model","full course",87,2,85,"Missing covariates or baseline EF","baseline covariates + ef_pre"),
 ("BREATHE","Interval signature analysis","first 25%",88,17,71,"Interval features not computable (too few sessions/windows)","3 interval-rebuilt features + EF"),
 ("BREATHE","Interval signature analysis","first 50%",88,6,82,"Interval features not computable","3 interval-rebuilt features + EF"),
 ("BREATHE","Interval signature analysis","full course",88,0,88,"-","3 interval-rebuilt features + EF"),
 ("BREATHE","Leave-one-task-out","full course",88,0,88,"-","task-restricted rebuilt features + EF"),
 ("BREATHE","Single-task only: MOT","full course",88,0,88,"-","task-restricted rebuilt features + EF"),
 ("BREATHE","Single-task only: RSVP","full course",88,0,88,"-","task-restricted rebuilt features + EF"),
 ("BREATHE","Single-task only: Search","full course",88,1,87,"Features not computable from this task alone","task-restricted rebuilt features + EF"),
 ("BREATHE","Single-task only: Sweeps","full course",88,9,79,"Features not computable from this task alone","task-restricted rebuilt features + EF"),
 ("BREATHE","Single-task only: UFOV","full course",88,14,74,"Features not computable from this task alone","task-restricted rebuilt features + EF"),
 ("BREATHE","Arm model, all participants","full course",87,0,87,"-","ef_pre, ef_post, FSS, randomisation"),
 ("BREATHE","Arm model, MCI only","full course",87,28,59,"Cognitively unimpaired participants excluded","as above, MCI subset"),
 ("BREATHE","CCT+RFB cognitive-status model","full course",51,0,51,"-","as above, arm 1 only (28 CU, 23 MCI)"),
 ("PSOPT","Source records","-",54,10,44,"No session video available","facial signature"),
 ("PSOPT","Usable recording + EF change","-",44,4,40,"Recording quality criteria unmet or missing post EF","usable_strict + ef_change"),
 ("PSOPT","Frozen external validation","full course",40,1,39,"Incomplete AU10/AU17 feature","3 features + ef_responder/ef_change"),
 ("PSOPT","Recalibrated external validation","full course",40,1,39,"Incomplete AU10/AU17 feature","3 features + ef_responder/ef_change"),
 ("PSOPT","Interval validation","first 25%",40,1,39,"Incomplete features","3 interval-rebuilt features + EF"),
 ("PSOPT","Interval validation","first 50%",40,1,39,"Incomplete features","3 interval-rebuilt features + EF"),
 ("PSOPT","Adjusted incremental model","full course",39,4,35,"Missing age/sex/education/baseline EF (education coded unknown for 1)","3 features + ef_change + age,sex,education,ef_pre"),
 ("PSOPT","Arm model","full course",39,0,39,"-","ef_pre, ef_post, FSS, randomisation group (20 vs 19)")]
pd.DataFrame(S2, columns=["cohort","analysis","interval_or_subgroup","initial_eligible_N","excluded_N","final_N",
                          "exclusion_reason","required_variables"]).to_csv(OUT/"TableS2_participant_flow.csv", index=False)

# ---------------- Table S6: incremental value ----------------
# (A) primary analysis, full course: in-sample dR2 (stage 07, d1c_two_base) + fully nested
#     cross-validated dR2 and dAUROC (stage 07, d1c_nested_incremental) + fixed-signature dAUROC;
# (B) interval reconstruction, fixed signature (stage 07, d1c_early_incremental);
# (C) PSOPT, locked FSS (stage 07b).
def _ci(a, lo, hi, d=2):
    return "" if pd.isna(a) else f"{a:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"
def _pf(p):
    if pd.isna(p): return ""
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0") if p < .01 else f"{p:.2f}".lstrip("0")
S6_NAMES = ["Behavioral (fatigue change, accuracy, IIV-RT)", "Baseline (age, sex, education, ADSCT)", "Baseline + baseline EF"]
two = pd.read_csv(AOUT/"D1c_incremental_two_base/d1c_two_base.csv")
nest = pd.read_csv(AOUT/"D1c_incremental_two_base/d1c_nested_incremental.csv")
e = pd.read_csv(AOUT/"D1c_incremental_two_base/d1c_early_incremental.csv")
rows = []
for i_, nm in enumerate(S6_NAMES):
    p_, a_ = two.iloc[i_], nest.iloc[i_]
    assert int(p_["n"]) == int(a_["n"]), "stage-07 outputs disagree on the analysis sample"
    rows.append({"Section": "A. BREATHE, full course, primary analysis", "Base model": nm, "N": int(p_["n"]),
                 "In-sample ΔR² (partial-F P)": f"{p_['incr_R2']:.3f} ({_pf(p_['partial_F_p'])})",
                 "Cross-validated ΔR², nested (95% CI)": _ci(a_["dR2cv_nested"], a_["dR2cv_nested_lo"], a_["dR2cv_nested_hi"], 3),
                 "Base AUROC": f"{p_['base_auroc']:.2f}",
                 "ΔAUROC, fixed signature (95% CI)": _ci(p_["dAUROC"], p_["dAUROC_lo"], p_["dAUROC_hi"]),
                 "ΔAUROC, fully nested (95% CI)": _ci(a_["dAUROC_nested"], a_["dAUROC_nested_lo"], a_["dAUROC_nested_hi"])})
INT = {"pct25%": "first 25%", "pct50%": "first 50%", "full": "full course"}
for _, r in e.iterrows():
    k = 0 if r["base_model"].startswith("session") else 2 if "baseline EF" in r["base_model"] else 1
    rows.append({"Section": "B. BREATHE, interval reconstruction (fixed signature)",
                 "Base model": f"{S6_NAMES[k]} — {INT.get(r['window'], r['window'])}", "N": int(r["n"]),
                 "In-sample ΔR² (partial-F P)": f"{r['incr_R2']:.3f} ({_pf(r['partial_F_p'])})",
                 "Cross-validated ΔR², nested (95% CI)": "", "Base AUROC": f"{r['base_auroc']:.2f}",
                 "ΔAUROC, fixed signature (95% CI)": _ci(r["dAUROC"], r["dAUROC_lo"], r["dAUROC_hi"]),
                 "ΔAUROC, fully nested (95% CI)": ""})
e4 = pd.read_csv(AOUT/"E4_external_incremental/e4_incremental_models.csv").set_index("model")
n_e4 = int(pd.read_csv(AOUT/"E4_external_incremental/e4_partial_correlation.csv").query("model == 'partial'")["n"].iloc[0])
rows.append({"Section": "C. PSOPT, locked FSS (external)", "Base model": "Age, sex, education, baseline EF", "N": n_e4,
             "In-sample ΔR² (partial-F P)": f"{e4.loc['delta','R2']:.3f} ({_pf(e4.loc['partialF_p','R2'])})",
             "Cross-validated ΔR², nested (95% CI)": "", "Base AUROC": f"{e4.loc['M0 covariates','nested_auroc']:.2f}",
             "ΔAUROC, fixed signature (95% CI)": f"{e4.loc['delta','nested_auroc']:.2f} (CI not estimated)",
             "ΔAUROC, fully nested (95% CI)": "not applicable (signature locked)"})
pd.DataFrame(rows).to_csv(OUT/"TableS6_incremental_value.csv", index=False)

# ---------------- Table S7A: task robustness ----------------
t1=pd.read_csv(AOUT/"D1_main_prediction/d1_task_loso_auroc.csv")
lt=pd.read_csv(AOUT/"D2_early_session/d2_task_leaveoneout_auroc.csv")
d2=pd.read_csv(AOUT/"D2_early_session/d2_loso_by_window.csv").set_index("window")
rows=[]
for _,r in t1.iterrows():
    c=r["condition"]
    kind=("Complete task set" if c=="FULL" else "Single task only" if c.startswith("only=") else "Leave-one-task-out")
    task=("all tasks" if c=="FULL" else c.split("=")[1])
    rows.append({"analysis_type":kind,"task_included_or_excluded":("all included" if c=="FULL" else
      f"only {task}" if c.startswith("only=") else f"excluding {task}"),"interval":"full course","n":int(r["n"]),
      "auroc":round(r["loso_auroc"],3),"auroc_ci95":"[not stored in source output]",
      "continuous_association_spearman":round(r["reg_r"],3),"p":("<0.001" if r["reg_p"]<0.001 else f"{r['reg_p']:.3f}")})
for w in ["pct25%","pct50%","full"]:
    rows.append({"analysis_type":"Complete task set","task_included_or_excluded":"all included","interval":INT[w],
      "n":int(d2.loc[w,"n"]),"auroc":round(d2.loc[w,"loso_auroc"],3),"auroc_ci95":"[not stored in source output]",
      "continuous_association_spearman":round(d2.loc[w,"fss_spearman_r"],3),
      "p":("<0.001" if d2.loc[w,"fss_spearman_p"]<0.001 else f"{d2.loc[w,'fss_spearman_p']:.3f}")})
    for _,r in lt[lt["window"]==w].iterrows():
        rows.append({"analysis_type":"Leave-one-task-out","task_included_or_excluded":f"excluding {r['exclude_task']}",
          "interval":INT[w],"n":int(r["n"]),"auroc":round(r["loto_auroc"],3),"auroc_ci95":"[not stored in source output]",
          "continuous_association_spearman":"[not stored]","p":"[not stored]"})
# Table S7A is generated by make_task_ci_fss.py (FSS-based, bootstrap CIs) - do NOT overwrite here.
pd.DataFrame(rows).to_csv(OUT/"_legacy_TableS7A_LRbased.csv", index=False)
print("[S2/S6/S7A] written")

# ================= Figure S1: flow + recording quality =================
q=pd.read_csv(AOUT/"V3_sample_flow_quality/v3_data_quality.csv")
fig=plt.figure(figsize=(16,6.5)); gs=gridspec.GridSpec(1,3,figure=fig,width_ratios=[1.15,1,1],wspace=0.35)
axA=fig.add_subplot(gs[0]); axA.axis("off")
flow=[("BREATHE trial data file","123"),("Usable session video","103  (-20)"),("Linked pre/post EF","90  (-13)"),
      ("EF change computable","88  (-2)"),("PRIMARY: complete signature","87  (-1)")]
flow2=[("PSOPT outcome file","54"),("Processed facial recordings","44  (-10)"),("Usable recording + EF change","40  (-4)"),
       ("PRIMARY: complete signature","39  (-1)")]
yy=0.97
for lab,n in flow:
    axA.text(0.02,yy,f"{lab}",fontsize=11.5,va="top",color=BR,fontweight="bold" if "PRIMARY" in lab else "normal")
    axA.text(0.62,yy,n,fontsize=11.5,va="top",color=INK); yy-=0.085
yy-=0.06
for lab,n in flow2:
    axA.text(0.02,yy,f"{lab}",fontsize=11.5,va="top",color=PS,fontweight="bold" if "PRIMARY" in lab else "normal")
    axA.text(0.62,yy,n,fontsize=11.5,va="top",color=INK); yy-=0.085
axA.set_title("Participant flow",loc="left",fontweight="bold",fontsize=14)
axA.text(-0.06,1.06,"A",transform=axA.transAxes,fontsize=21,fontweight="bold")
# quality: sessions per subject and valid windows per subject
bw=tc._prep_breathe_windows(); pw=tc._prep_psopt_windows()
bs=bw.groupby("subject_id")["session_number"].nunique(); ps_=pw.groupby("subject_id")["session_number"].nunique()
axB=fig.add_subplot(gs[1])
axB.hist(bs,bins=range(1,int(bs.max())+2),color=BR,alpha=0.75,label=f"BREATHE (median {bs.median():.0f})")
axB.hist(ps_,bins=range(1,int(ps_.max())+2),color=PS,alpha=0.65,label=f"PSOPT (median {ps_.median():.0f})")
axB.set_xlabel("Sessions with valid facial data"); axB.set_ylabel("Participants")
axB.legend(fontsize=10.5,frameon=False); axB.spines[["top","right"]].set_visible(False)
axB.text(-0.18,1.06,"B",transform=axB.transAxes,fontsize=21,fontweight="bold")
axC=fig.add_subplot(gs[2])
bwin=bw[bw["has_face"].fillna(False)].groupby("subject_id").size(); pwin=pw.groupby("subject_id").size()
axC.hist(bwin,bins=20,color=BR,alpha=0.75,label=f"BREATHE (median {bwin.median():.0f})")
axC.hist(pwin,bins=20,color=PS,alpha=0.65,label=f"PSOPT (median {pwin.median():.0f})")
axC.set_xlabel("Valid 120-s windows per participant"); axC.set_ylabel("Participants")
axC.legend(fontsize=10.5,frameon=False); axC.spines[["top","right"]].set_visible(False)
axC.text(-0.18,1.06,"C",transform=axC.transAxes,fontsize=21,fontweight="bold")
fig.savefig(FIG/"figureS1.png",dpi=300,bbox_inches="tight"); fig.savefig(FIG/"figureS1.pdf",bbox_inches="tight"); plt.close(fig)

# Figure S2 is drawn ONLY by 10_make_main_figures.py (FSS permutation nulls and calibration).
# The superseded fitted-logistic-regression version that used to be drawn here overwrote it
# whenever this script ran after stage 10, and has been removed.

# ================= Figure S3: exploratory robustness =================
fig,axes=plt.subplots(1,2,figsize=(15,6))
_t7=pd.read_csv(OUT/"TableS7A_task_robustness.csv")
_f=_t7[_t7.interval=="full course"]
only=_f[_f.analysis_type=="Single task only"].copy()
only["task"]=only["task_included_or_excluded"].str.replace("only ","",regex=False)
only=only.rename(columns={"auroc":"loso_auroc"}).sort_values("loso_auroc"); yv=np.arange(len(only))
full_auc=_f[_f.analysis_type=="Complete task set"]["auroc"].iloc[0]
axes[0].axvline(full_auc,color=BR,lw=1.8,ls="--",label=f"Complete task set ({full_auc:.2f})")
axes[0].scatter(only["loso_auroc"],yv,s=110,color=BR,zorder=3,edgecolor="white",lw=0.6)
for yi,v,nn in zip(yv,only["loso_auroc"],only["n"]):
    axes[0].annotate(f"{v:.2f}  (n={nn})",(v,yi),textcoords="offset points",xytext=(11,0),va="center",fontsize=11.5)
axes[0].set_yticks(yv); axes[0].set_yticklabels(only["task"]); axes[0].set_xlim(0.45,0.88)
axes[0].set_xlabel("AUROC (single task only)"); axes[0].legend(loc="lower right",fontsize=11.5,frameon=False)
axes[0].spines[["top","right"]].set_visible(False); axes[0].grid(True,color="#e8e8e8",lw=0.7); axes[0].set_axisbelow(True)
axes[0].text(-0.14,1.06,"A",transform=axes[0].transAxes,fontsize=21,fontweight="bold")
# B: arm / status stratified FSS-EF association (exploratory)
c1=pd.read_csv(AOUT/"C_batch3/c1_arm_interaction.csv")
import ast
slopes=ast.literal_eval(c1.loc[0,"arm_specific_FSS_slopes"])
ARM_NAME={1:"CCT+RFB",2:"CCT+IR",3:"IR"}
labs=[f"{ARM_NAME.get(int(k), k)}\n(n={v[3]})" for k,v in slopes.items()]; est=[v[0] for v in slopes.values()]
lo=[v[1] for v in slopes.values()]; hi=[v[2] for v in slopes.values()]
yv=np.arange(len(labs))[::-1]
axes[1].errorbar(est,yv,xerr=[np.array(est)-lo,np.array(hi)-np.array(est)],fmt="o",color=BR,ms=11,capsize=5,lw=2.2)
c1s=pd.read_csv(AOUT/"C_batch3/c1_status_interaction.csv")
axes[1].axvline(0,color=GRAY,lw=1.4,ls="--")
axes[1].set_yticks(yv); axes[1].set_yticklabels(labs,fontsize=12)
axes[1].set_xlabel("Arm-specific FSS association with\nbaseline-adjusted EF change (standardised β, 95% CI)")
axes[1].set_ylim(-0.7,len(labs)-0.3)
axes[1].text(0.98,0.04,f"FSS x arm interaction p = {c1.loc[0,'FSSxarm_omnibus_p']:.3f}\n"
    f"FSS x cognitive status (CCT+RFB) p = {c1s.loc[0,'FSSxstatus_omnibus_p']:.3f}\nExploratory; underpowered for interaction",
    transform=axes[1].transAxes,ha="right",va="bottom",fontsize=11,style="italic")
axes[1].spines[["top","right"]].set_visible(False); axes[1].grid(True,color="#e8e8e8",lw=0.7); axes[1].set_axisbelow(True)
axes[1].text(-0.14,1.06,"B",transform=axes[1].transAxes,fontsize=21,fontweight="bold")
fig.tight_layout(); fig.savefig(FIG/"figureS3.png",dpi=300,bbox_inches="tight"); fig.savefig(FIG/"figureS3.pdf",bbox_inches="tight"); plt.close(fig)
print("DONE: S1-S3 figures + S2/S6/S7A tables")
