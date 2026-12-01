"""Follow-up checks on the real-brain transfer (step 3).

1. A stricter null: 5,000 readouts trained on shuffled brain responses.
2. Domain check: how well a classifier separates Snapchat openings from BOLD Moments clips.
3. What content drives the predicted reward response on Snapchat videos (CLIP scene
   labels), and which actions drove the real reward response in the scanner.
4. Does the predicted response add anything beyond the scene labels themselves?

    python analysis/bold_moments/04_null_domain_content.py <bmd_clip_embeddings.npz> <run4_features.zip>
"""
import io, sys, zipfile, numpy as np, pandas as pd, importlib.util
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
spec = importlib.util.spec_from_file_location("s3", "analysis/bold_moments/03_image_readout_to_snapugc.py"); s3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s3)
bmd_path, feat_path = sys.argv[1], sys.argv[2]
ann = s3.load_annotations(); by_mit = {}  # stimulus files are named by BMD key (0001.mp4 ...)
e = np.load(bmd_path)
emb = {s3.bmd_key(str(st), by_mit): v for p, st, v in zip(e["paths"], e["ids"], e["hook"]) if "/stimuli/" in str(p) and "/localizer/" not in str(p)}
data = np.load("analysis/bold_moments/data/bmd_roi_responses.npz")
vtr = [v[3:] for v in data["train__videos"]]; Xtr = np.stack([emb[v] for v in vtr])
z = lambda a: (a - a.mean()) / a.std()
ys = {r: s3.group_mean(data, "train", r) for r in ("nacc", "ains")}
ys["salience"] = z(ys["nacc"]) + z(ys["ains"])
manifest, E, dur = s3.read_features(__import__("pathlib").Path(feat_path))
v = manifest.merge(dur.reset_index().rename(columns={"index": "video_id"}), on="video_id")
v = v[v.ecr.notna() & v.video_id.isin(E.index)].reset_index(drop=True)
X = E.loc[v.video_id].to_numpy(); ecr = v.ecr.to_numpy()
rng = np.random.default_rng(1)
print("Null with 5000 shuffles:")
for r, y in ys.items():
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xtr, y)
    obs = spearmanr(m.predict(X), ecr).statistic
    null = np.array([spearmanr(Ridge(alpha=m.alpha_).fit(Xtr, rng.permutation(y)).predict(X), ecr).statistic for _ in range(5000)])
    print(f"  {r:9s} rho={obs:+.3f}  p={(1 + np.sum(np.abs(null) >= abs(obs))) / 5001:.4f}  (null |rho| 95th pct {np.percentile(np.abs(null), 95):.3f}, 99th {np.percentile(np.abs(null), 99):.3f})")
    v[f"pred_{r}"] = m.predict(X)
# domain: can a classifier tell Snapchat openings from scanner clips?
Xb = np.vstack([Xtr, X]); lab = np.r_[np.zeros(len(Xtr)), np.ones(len(X))]
prob = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), Xb, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
print(f"\nDomain: classifier tells Snapchat openings from BOLD Moments clips with AUC {roc_auc_score(lab, prob):.3f}")
# what content drives predicted NAcc on Snapchat videos: CLIP scene labels
z_ = zipfile.ZipFile(feat_path); labs = {}
for n in z_.namelist():
    if n.startswith("recognition/") and n.endswith(".npz"):
        with np.load(io.BytesIO(z_.read(n))) as d:
            labs[n.split("/")[1][:-4]] = {k[5:]: float(d[k]) for k in d.files if k.startswith("lab__") and k.endswith("_hook")}
L = pd.DataFrame.from_dict(labs, orient="index").loc[v.video_id]
rows = [(c, spearmanr(L[c], v.pred_nacc).statistic, spearmanr(L[c], ecr).statistic) for c in L.columns]
t = pd.DataFrame(rows, columns=["scene_label (opening)", "rho_with_predicted_NAcc", "rho_with_ECR"]).sort_values("rho_with_predicted_NAcc")
print("\nScene content vs predicted NAcc and vs ECR (1340 Snapchat videos):"); print(t.round(2).to_string(index=False))
# BMD side: which annotated clips have highest real NAcc? (train set group mean, top/bottom actions)
acts = pd.Series({k: pd.Series(a["actions"]).mode()[0] for k, a in ann.items()})
df = pd.DataFrame({"nacc": ys["nacc"], "action": acts.loc[vtr].to_numpy()})
g = df.groupby("action")["nacc"].agg(["mean", "count"]); g = g[g["count"] >= 8].sort_values("mean")
print("\nBOLD Moments actions with lowest / highest real NAcc (>=8 clips):"); print(g.head(6).round(3).to_string()); print(g.tail(6).round(3).to_string())
v[["video_id", "ecr", "pred_nacc", "pred_ains", "pred_salience"]].to_csv("analysis/bold_moments/results/snapugc_predicted_responses.csv", index=False)

# 4. beyond the scene labels
from neuroengage.modeling import evaluate_video_model, pooled_metrics
allL = {}
for n in z_.namelist():
    if n.startswith("recognition/") and n.endswith(".npz"):
        with np.load(io.BytesIO(z_.read(n))) as d:
            allL[n.split("/")[1][:-4]] = {k[5:]: float(d[k]) for k in d.files if k.startswith("lab__")}
LL = pd.DataFrame.from_dict(allL, orient="index").loc[v.video_id].reset_index(drop=True)
w = pd.concat([v.reset_index(drop=True), LL], axis=1)
lab_cols = list(LL.columns)
res = evaluate_video_model(w, "ecr", {"baseline": lab_cols, "scene_labels+pred_nacc": lab_cols + ["pred_nacc"],
                                      "scene_labels+pred_salience": lab_cols + ["pred_salience"]}, group_col=None, seed=0)
pm = pooled_metrics(res.oof_predictions, n_boot=2000)
pm["feature_set"] = pm["feature_set"].replace({"baseline": "scene_labels (33)"})
print("\nBeyond the 33 scene labels:"); print(pm[["feature_set", "spearman", "gain_vs_baseline", "gain_lo", "gain_hi"]].round(3).to_string(index=False))
pm.to_csv("analysis/bold_moments/results/snapugc_beyond_scene_labels.csv", index=False)
