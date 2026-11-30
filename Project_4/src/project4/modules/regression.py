"""Training-only classical regression and an identical-population mean baseline."""
import numpy as np
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from ..contracts import Metric
from ..io import artifact,save_json
from .common import features


def execute(task,data,directory,parents,seed):
    train,valid=features(task,data,parents)
    y=data.targets.loc[train.index].iloc[:,0].to_numpy(dtype=float)
    truth=data.targets.loc[valid.index].iloc[:,0].to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(truth).all(): raise ValueError('Finite continuous outcomes required')
    methods={'linear':lambda:LinearRegression(),'ridge':lambda:Ridge(alpha=task.parameters.alpha),
        'random_forest':lambda:RandomForestRegressor(n_estimators=task.parameters.n_estimators,max_depth=8,n_jobs=task.resources.cpus,random_state=seed),
        'mean_baseline':lambda:DummyRegressor(strategy='mean')}
    model=methods[task.parameters.method]().fit(train.to_numpy(dtype=float),y)
    prediction=model.predict(valid.to_numpy(dtype=float));baseline=np.full(len(valid),y.mean())
    metrics=[]
    for prefix,values in [('model',prediction),('mean_baseline',baseline)]:
        for name,value in {'rmse':float(np.sqrt(mean_squared_error(truth,values))),'mae':float(mean_absolute_error(truth,values)),
            'r_squared':float(r2_score(truth,values)) if len(truth)>1 and np.var(truth)>0 else None}.items():
            metrics.append(Metric(name=f'{prefix}/{name}',value=value,split='validation',n=len(valid),unit='target units' if name!='r_squared' else 'unitless',
                definition='Validation regression metric; baseline mean fitted on training only',undefined_reason='R-squared undefined for constant/singleton outcome' if value is None else None))
    path=directory/'validation_predictions.npz'
    np.savez_compressed(path,ids=np.asarray(valid.index,dtype=str),targets=truth,predictions=prediction,baseline_predictions=baseline)
    state=directory/'model_parameters.json'
    save_json(state,{'method':task.parameters.method,'seed':seed,'fit_split':'train','training_mean':float(y.mean()),
        'coefficients':np.asarray(model.coef_).tolist() if hasattr(model,'coef_') else None,'intercept':float(model.intercept_) if hasattr(model,'intercept_') else None})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4));axes[0].scatter(truth,prediction);axes[0].set(xlabel='Observed',ylabel='Predicted',title='Validation predictions')
    axes[1].scatter(prediction,truth-prediction);axes[1].axhline(0,color='gray');axes[1].set(xlabel='Predicted',ylabel='Residual',title='Validation residuals')
    fig.tight_layout();plot=directory/'regression.png';fig.savefig(plot);plt.close(fig)
    return metrics,[artifact(path,'predictions','validation'),artifact(state,'model_parameters','train'),artifact(plot,'visualization','validation')],['Residual plots are diagnostic; no causal or clinical validity established.']
