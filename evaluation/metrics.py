from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix

EXTS={".png",".jpg",".jpeg",".tif",".tiff",".bmp"}
def list_images(folder):
    p=Path(folder)
    if not p.is_dir(): raise NotADirectoryError(p)
    return {x.stem:x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXTS}
def read_gray(path): return np.asarray(Image.open(path).convert("L"),dtype=np.float32)
def resize(a,shape,is_mask):
    if a.shape[:2]==shape:return a
    im=Image.fromarray(a.astype(np.uint8))
    im=im.resize((shape[1],shape[0]),Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR)
    return np.asarray(im,dtype=np.float32)
def norm_heatmap(h):
    h=np.asarray(h,dtype=np.float32)
    finite=np.isfinite(h)
    if not finite.any():return np.zeros_like(h)
    lo,hi=np.percentile(h[finite],[1,99])
    if hi-lo<=1e-12:return np.zeros_like(h)
    out=np.clip((h-lo)/(hi-lo),0,1);out[~finite]=0
    return out
def dice(e,r):
    d=e.sum()+r.sum()
    return float(2*np.logical_and(e,r).sum()/d) if d else 1.0
def iou(e,r):
    u=np.logical_or(e,r).sum()
    return float(np.logical_and(e,r).sum()/u) if u else 1.0
def rrc(e,r):
    area=r.sum()
    return float(np.logical_and(e,r).sum()/area) if area else (1.0 if not e.any() else 0.0)
def ssim_agreement(h,r):
    if h.shape!=r.shape or h.size<9:raise ValueError("SSIM requires matching arrays at least 3x3.")
    return float(np.clip(structural_similarity(h.astype(np.float32),r.astype(np.float32),
        data_range=1.,gaussian_weights=True,use_sample_covariance=False),-1,1))
def hit_rate(e,r,connectivity=8):
    structure=np.ones((3,3),dtype=np.uint8) if connectivity==8 else np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=np.uint8)
    labels,n=ndimage.label(r,structure=structure)
    if n==0:return (1.0 if not e.any() else 0.0),0,0
    touched=np.unique(labels[e&r]); touched=touched[touched>0]
    return float(len(touched)/n),int(len(touched)),int(n)
def evaluate_one(pred_path,ref_path,heat_path,threshold=0):
    pred=read_gray(pred_path);ref=read_gray(ref_path);heat=read_gray(heat_path)
    pred=resize(pred,ref.shape,True);heat=resize(heat,ref.shape,False)
    e=pred>threshold;r=ref>threshold;h=norm_heatmap(heat)
    d,i,rc=dice(e,r),iou(e,r),rrc(e,r);s=ssim_agreement(h,r.astype(np.float32));hr,det,total=hit_rate(e,r)
    return {"Dice":d,"IoU":i,"RRC":rc,"SSIM":s,"HR":hr,
            "PS":(rc+s+hr+i)/4,"WO_fitness_J":(d+i+rc+s+hr)/5,
            "detected_reference_regions":det,"total_reference_regions":total,
            "explanation_area_pixels":int(e.sum()),"reference_area_pixels":int(r.sum())}
def evaluate_classification(csv_path):
    df=pd.read_csv(csv_path);required={"image_id","y_true","y_pred"}
    if required-set(df):raise ValueError(f"Classification CSV missing {sorted(required-set(df))}")
    y=df.y_true.astype(int).to_numpy();p=df.y_pred.astype(int).to_numpy()
    if not set(np.unique(y)).issubset({0,1}) or not set(np.unique(p)).issubset({0,1}):
        raise ValueError("Classification labels and predictions must be binary 0/1.")
    cm=confusion_matrix(y,p,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return {"sample_count":len(df),"Accuracy":float(accuracy_score(y,p)),
        "Precision":float(precision_score(y,p,zero_division=0)),
        "Sensitivity_Recall":float(recall_score(y,p,zero_division=0)),
        "Specificity":float(tn/(tn+fp)) if tn+fp else 0.0,
        "F1_score":float(f1_score(y,p,zero_division=0)),
        "AUC":float(roc_auc_score(y,df.y_score.astype(float))) if "y_score" in df and len(np.unique(y))==2 else None,
        "Confusion_matrix_labels_0_1":cm.tolist()}
def evaluate_folders(pred_dir,ref_dir,heat_dir,output_dir,classification_csv=None,threshold=0):
    pred,ref,heat=map(list_images,(pred_dir,ref_dir,heat_dir))
    common=sorted(set(pred)&set(ref)&set(heat))
    if not common:raise RuntimeError("No matching image filename stems in all three folders.")
    rows=[];errors=[]
    for name in common:
        try:rows.append({"image_id":name,**evaluate_one(pred[name],ref[name],heat[name],threshold)})
        except Exception as exc:errors.append({"image_id":name,"error":str(exc)})
    if not rows:raise RuntimeError("No images could be evaluated.")
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(out/"explanation_metrics_per_image.csv",index=False)
    cols=["Dice","IoU","RRC","SSIM","HR","PS","WO_fitness_J"]
    summary={f"{c}_{stat}":float(df[c].mean() if stat=="mean" else df[c].std(ddof=1) if len(df)>1 else 0)
             for c in cols for stat in ("mean","std")}
    report={"evaluation_type":"spatial agreement with supplied reference masks",
            "number_of_images_found_in_all_folders":len(common),
            "number_of_images_successfully_evaluated":len(rows),
            "number_of_failed_images":len(errors),"metric_summary":summary,
            "missing_predicted_masks":sorted(set(ref)-set(pred)),
            "missing_heatmaps":sorted(set(ref)-set(heat)),"failed_images":errors,
            "reference_mask_note":"CVAT reference annotations are not pathologist-validated ground truth unless independently validated.",
            "clinical_interpretation_note":"Spatial agreement does not establish diagnostic accuracy or clinical utility."}
    if classification_csv:report["classification_metrics"]=evaluate_classification(classification_csv)
    (out/"evaluation_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
