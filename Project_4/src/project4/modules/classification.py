"""Fixed logistic probes and explicit binary/multilabel metric populations."""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve, precision_recall_curve
from ..contracts import Metric
from ..io import artifact, file_hash, save_json


def metric_values(y, probabilities, names):
    metrics = []
    summary = {"auroc": [], "auprc": [], "f1": []}
    for i, name in enumerate(names):
        truth, score = y[:, i], probabilities[:, i]
        defined = len(np.unique(truth)) == 2
        values = {"auroc": float(roc_auc_score(truth, score)) if defined else None,
                  "auprc": float(average_precision_score(truth, score)) if defined else None,
                  "f1": float(f1_score(truth, score >= .5, zero_division=0))}
        for key, value in values.items():
            summary[key].append(value)
            metrics.append(Metric(name=f"{name}/{key}", value=value, split="validation", n=len(truth),
                definition={"auroc": "ROC area; undefined without both classes in validation",
                            "auprc": "Average precision (step-wise precision-recall area); undefined without both classes",
                            "f1": "Positive-class F1 at threshold 0.5; zero_division=0"}[key],
                undefined_reason="Validation population contains one class" if value is None else None))
    for key, values in summary.items():
        valid = [v for v in values if v is not None]
        metrics.append(Metric(name="macro_" + key, value=float(np.mean(valid)) if valid else None,
            split="validation", n=len(y), definition=f"Unweighted mean over {len(valid)}/{len(values)} defined label metrics",
            undefined_reason="No labels have a defined metric" if not valid else None))
    for i,name in enumerate(names):
        metrics.append(Metric(name=f'{name}/prevalence',value=float(np.mean(y[:,i])),split='validation',n=len(y),definition='Observed validation positive fraction; context for average precision, not test prevalence'))
    flattened=np.asarray(y).ravel();scores=np.asarray(probabilities).ravel();defined=len(np.unique(flattened))==2
    for key,value in {'auroc':float(roc_auc_score(flattened,scores)) if defined else None,
                      'auprc':float(average_precision_score(flattened,scores)) if defined else None,
                      'f1':float(f1_score(flattened,scores>=.5,zero_division=0))}.items():
        metrics.append(Metric(name='micro_'+key,value=value,split='validation',n=len(y),definition='Pooled recording-label decisions; fixed threshold 0.5 for F1',undefined_reason='Pooled outcomes contain one class' if value is None else None))
    return metrics


def performance_plot(truth,probabilities,names,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for i,name in enumerate(names):
        if len(np.unique(truth[:,i]))<2:continue
        fpr,tpr,_=roc_curve(truth[:,i],probabilities[:,i]);precision,recall,_=precision_recall_curve(truth[:,i],probabilities[:,i])
        axes[0].plot(fpr,tpr,label=name);axes[1].plot(recall,precision,label=name)
    axes[0].set(title='Validation ROC',xlabel='False positive rate',ylabel='True positive rate')
    axes[1].set(title='Validation precision–recall',xlabel='Recall',ylabel='Precision')
    for ax in axes:
        if ax.lines:ax.legend(fontsize='small')
    fig.tight_layout();fig.savefig(path);plt.close(fig)


def execute(task, data, directory, parents, seed):
    from .common import features
    train,valid=features(task,data,parents)
    x_train,x_valid=train.to_numpy(dtype=float),valid.to_numpy(dtype=float)
    train_ids,valid_ids=np.asarray(train.index,dtype=str),np.asarray(valid.index,dtype=str)
    if data.spec.target.kind=='multiclass':
        return execute_multiclass(task,data,directory,train,valid,seed)
    y_train = data.targets.loc[train_ids].to_numpy(dtype=int)
    y_valid = data.targets.loc[valid_ids].to_numpy(dtype=int)
    probabilities = []
    fitted = []; portable=[]
    notices = []
    for i, name in enumerate(data.targets.columns):
        unique = np.unique(y_train[:, i])
        if len(unique) == 1:
            probabilities.append(np.full(len(x_valid), float(unique[0])))
            fitted.append({"target": name, "constant_probability": float(unique[0])})
            portable.append(float(unique[0]))
            notices.append(f"{name}: training labels constant; used a recorded constant predictor.")
        else:
            model = (RandomForestClassifier(n_estimators=task.parameters.n_estimators,max_depth=8,n_jobs=task.resources.cpus,
                random_state=seed,class_weight=task.parameters.class_weight) if task.parameters.method=='random_forest' else
                LogisticRegression(C=1., solver="liblinear", max_iter=500, random_state=seed,class_weight=task.parameters.class_weight))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_train, y_train[:, i])
            notices.extend(f"{name}: {w.category.__name__}" for w in caught)
            probabilities.append(model.predict_proba(x_valid)[:, 1])
            portable.append(model)
            fitted.append({"target":name,"classes":model.classes_.tolist(),
                **({'feature_importances':model.feature_importances_.tolist()} if hasattr(model,'feature_importances_') else
                   {'coefficients':model.coef_.tolist(),'intercept':model.intercept_.tolist()})})
    probabilities = np.stack(probabilities, axis=1)
    metrics = metric_values(y_valid, probabilities, list(data.targets.columns))
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,multilabel_confusion_matrix
    predicted=(probabilities>=.5).astype(int)
    for i,name in enumerate(data.targets.columns):
        for key,value in {'accuracy':accuracy_score(y_valid[:,i],predicted[:,i]),
            'balanced_accuracy':balanced_accuracy_score(y_valid[:,i],predicted[:,i]) if len(np.unique(y_valid[:,i]))==2 else None,
            'precision':precision_score(y_valid[:,i],predicted[:,i],zero_division=0),
            'recall':recall_score(y_valid[:,i],predicted[:,i],zero_division=0)}.items():
            metrics.append(Metric(name=f'{name}/{key}',value=float(value) if value is not None else None,split='validation',n=len(y_valid),definition='Per-label binary metric at threshold 0.5; zero_division=0',undefined_reason='Validation population contains one class' if value is None else None))
    save_json(directory/'confusion_matrices.json',{'labels':list(data.targets.columns),'matrices':multilabel_confusion_matrix(y_valid,predicted).tolist(),
        'subset_accuracy':float(accuracy_score(y_valid,predicted))})
    predictions = directory / "validation_predictions.npz"
    np.savez_compressed(predictions, ids=valid_ids, targets=y_valid, probabilities=probabilities,
                        predictions=(probabilities >= .5).astype(int))
    model_path = directory / "models.json"
    save_json(model_path, {"method": task.parameters.method, "C": 1., "threshold": .5,
                           "fit_split": "train", "seed": seed, "models": fitted})
    import joblib
    portable_path=directory/'fitted_classifier.joblib';joblib.dump({'models':portable,'labels':list(data.targets.columns),'columns':list(train.columns)},portable_path)
    ids = directory / "sample_ids.json"
    save_json(ids, {"train": train_ids.tolist(), "validation": valid_ids.tolist()})
    save_json(directory / "metrics.json", [m.model_dump() for m in metrics])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, name in enumerate(data.targets.columns):
        if len(np.unique(y_valid[:, i])) == 2:
            fpr, tpr, _ = roc_curve(y_valid[:, i], probabilities[:, i])
            precision, recall, _ = precision_recall_curve(y_valid[:, i], probabilities[:, i])
            axes[0].plot(fpr, tpr, label=name)
            axes[1].plot(recall, precision, label=name)
    for ax, title, x, y in [(axes[0], "Validation ROC", "False positive rate", "True positive rate"),
                            (axes[1], "Validation precision-recall", "Recall", "Precision")]:
        ax.set(title=title, xlabel=x, ylabel=y, xlim=(0, 1), ylim=(0, 1.01))
        if ax.lines:
            ax.legend()
        else:
            ax.text(.1, .5, "Undefined: validation labels constant")
    fig.tight_layout()
    figure = directory / "validation_curves.png"
    fig.savefig(figure, dpi=120)
    plt.close(fig)
    return metrics, [artifact(predictions, "predictions", "validation", ids),
                     artifact(portable_path,'frozen_classifier','train',ids),
                     artifact(model_path, "model_parameters", "train", ids),
                     artifact(figure, "visualization", "validation", ids)], notices


def execute_multiclass(task,data,directory,train,valid,seed):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,confusion_matrix
    truth_train=data.targets.loc[train.index].iloc[:,0].astype(str).to_numpy()
    truth_valid=data.targets.loc[valid.index].iloc[:,0].astype(str).to_numpy()
    classes=sorted(set(truth_train)|set(truth_valid))
    if len(set(truth_train))==1:
        from sklearn.dummy import DummyClassifier
        model=DummyClassifier(strategy='most_frequent')
    elif task.parameters.method=='random_forest':
        model=RandomForestClassifier(n_estimators=task.parameters.n_estimators,max_depth=8,n_jobs=task.resources.cpus,random_state=seed,class_weight=task.parameters.class_weight)
    else:
        model=LogisticRegression(max_iter=500,random_state=seed,class_weight=task.parameters.class_weight)
    model.fit(train.to_numpy(dtype=float),truth_train)
    predicted=model.predict(valid.to_numpy(dtype=float));raw=model.predict_proba(valid.to_numpy(dtype=float))
    probabilities=np.zeros((len(valid),len(classes)))
    for i,c in enumerate(model.classes_): probabilities[:,classes.index(str(c))]=raw[:,i]
    binary=np.column_stack([truth_valid==c for c in classes]).astype(int)
    metrics=metric_values(binary,probabilities,classes)
    precision,recall,f1,support=precision_recall_fscore_support(truth_valid,predicted,labels=classes,zero_division=0)
    for item in metrics:
        if item.name.endswith('/f1'): item.value=float(f1[classes.index(item.name[:-3])]);item.definition='Per-class F1 from multiclass predicted label, not thresholded probabilities'
        if item.name=='macro_f1': item.value=float(f1.mean());item.definition='Unweighted multiclass F1 over the declared evaluation classes'
    for name,value in {'accuracy':accuracy_score(truth_valid,predicted),'balanced_accuracy':balanced_accuracy_score(truth_valid,predicted) if len(set(truth_valid))>1 else None}.items():
        metrics.append(Metric(name=name,value=float(value) if value is not None else None,split='validation',n=len(valid),definition='Multiclass metric using one predicted class per observation; balanced accuracy averages validation-present classes',undefined_reason='Validation population contains one class' if value is None else None))
    for i,c in enumerate(classes):
        for name,value in [('precision',precision[i]),('recall',recall[i])]:
            metrics.append(Metric(name=f'{c}/{name}',value=float(value),split='validation',n=len(valid),definition='Multiclass per-class metric; zero_division=0'))
    path=directory/'validation_predictions.npz'
    np.savez_compressed(path,ids=np.asarray(valid.index,dtype=str),targets=truth_valid,predictions=predicted.astype(str),probabilities=probabilities,classes=np.asarray(classes,dtype=str))
    model_path=directory/'models.json'
    save_json(model_path,{'method':task.parameters.method,'fit_split':'train','classes':list(map(str,model.classes_)),
        'coefficients':model.coef_.tolist() if hasattr(model,'coef_') else None,
        'intercept':model.intercept_.tolist() if hasattr(model,'intercept_') else None,
        'feature_importances':model.feature_importances_.tolist() if hasattr(model,'feature_importances_') else None})
    confusion=directory/'confusion_matrices.json'
    save_json(confusion,{'classes':classes,'matrix':confusion_matrix(truth_valid,predicted,labels=classes).tolist()})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,4));ax.imshow(confusion_matrix(truth_valid,predicted,labels=classes));ax.set(xlabel='Predicted class',ylabel='Observed class',title='Validation confusion matrix')
    figure=directory/'validation_curves.png';fig.tight_layout();fig.savefig(figure);plt.close(fig)
    return metrics,[artifact(path,'predictions','validation'),artifact(model_path,'model_parameters','train'),artifact(confusion,'confusion_matrix','validation'),artifact(figure,'visualization','validation')],['Unseen validation classes receive zero fitted probability; no test outcomes used.']
