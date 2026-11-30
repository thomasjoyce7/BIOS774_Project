"""Loss curves derived from hash-verified native history, never refitted values."""
import json
from pathlib import Path
from .io import artifact,file_hash


def loss_figures(artifacts,directory,prefix=''):
    output=[]
    for item in artifacts:
        if Path(item.path).name!='history.json' or not Path(item.path).is_file() or file_hash(item.path)!=item.sha256:continue
        rows=json.loads(Path(item.path).read_text())
        if not isinstance(rows,list) or not rows or any(not all(k in r for k in ('epoch','train_loss','validation_loss')) for r in rows):continue
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,3.3));epochs=[r['epoch'] for r in rows]
        ax.plot(epochs,[r['train_loss'] for r in rows],label='Training');ax.plot(epochs,[r['validation_loss'] for r in rows],label='Development validation')
        partial=[r for r in rows if not r.get('epoch_complete',True)]
        if partial:ax.scatter([r['epoch'] for r in partial],[r['train_loss'] for r in partial],marker='x',color='red',label='Partial training epoch')
        ax.set(xlabel='Evaluated epoch',ylabel='Recorded objective loss',title='Training and development-validation loss');ax.legend();fig.tight_layout()
        path=Path(directory)/(prefix+'loss_curves.png');fig.savefig(path,dpi=150);plt.close(fig)
        output.append(artifact(path,'visualization','train_validation'))
    return output
