from pathlib import Path
import torch
from lexonet.config.settings import ModelConfig,TrainConfig
from lexonet.data.dataset import split_manifest,make_transforms,make_loader
from lexonet.training.engine import set_seed,train_model,test_model
from lexonet.explainability.gradcam import generate_gradcam
from lexonet.segmentation.heatmap_masks import process_heatmap
from lexonet.evaluation.metrics import evaluate_folders
from lexonet.optimization.walrus import WalrusOptimizer,load_evaluator,save_optimisation

def train_workflow(manifest,output,epochs=30,batch_size=16,lr=.001,seed=2026):
    cfg=TrainConfig(epochs=epochs,batch_size=batch_size,learning_rate=lr,seed=seed)
    set_seed(seed);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    fit,val,test=split_manifest(manifest,out,seed,cfg.validation_fraction)
    train_tf,eval_tf=make_transforms(ModelConfig.image_size if hasattr(ModelConfig,"image_size") else 224)
    train_loader=make_loader(fit,train_tf,batch_size,True,cfg.num_workers)
    val_loader=make_loader(val,eval_tf,batch_size,False,cfg.num_workers)
    test_loader=make_loader(test,eval_tf,batch_size,False,cfg.num_workers)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=train_model(train_loader,val_loader,out,device,epochs,lr,model_kwargs={})
    metrics=test_model(model,test_loader,device,out)
    print("Test metrics:",metrics)
    return metrics

def gradcam_workflow(image,weights,output,target_class="predicted",alpha=.4):
    return generate_gradcam(image,weights,output,target_class,alpha)

def segment_workflow(heatmap,original,output):
    return process_heatmap(heatmap,original,output)

def evaluation_workflow(predicted,reference,heatmaps,output,classification_csv=None):
    return evaluate_folders(predicted,reference,heatmaps,output,classification_csv)

def optimisation_workflow(evaluator_spec,output,population=20,iterations=50,seed=2026,context=None):
    evaluator=load_evaluator(evaluator_spec)
    opt=WalrusOptimizer(evaluator,population,iterations,seed,context)
    best=opt.optimise();save_optimisation(opt,best,output)
    return {"best_parameters":best.position.tolist(),"best_J":best.j,"metrics":best.metrics}
