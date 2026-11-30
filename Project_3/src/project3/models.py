"""Standardized modality encoders, explicit backbone tuning, and multimodal objectives."""
import torch
from torch import nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self,spec,hidden,dim,prep,allow_downloads=False):
        super().__init__()
        self.modality=spec.modality; self.architecture=spec.architecture
        self.tuning=spec.tuning; self.initialization=spec.initialization
        if spec.architecture=='cnn1d':
            self.backbone=nn.Sequential(nn.Conv1d(12,hidden,7,padding=3),nn.GELU(),
                nn.Conv1d(hidden,hidden,5,stride=2,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
            width=hidden
        elif spec.architecture=='mlp':
            input_width=prep.state.get('modality_dims',{}).get(spec.modality,prep.state.get('tabular_dim'))
            if not input_width: raise ValueError('Missing numerical modality width')
            self.backbone=nn.Sequential(nn.Linear(input_width,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
            width=hidden
        elif spec.architecture=='cnn2d':
            self.backbone=nn.Sequential(nn.Conv2d(3,hidden,5,stride=2,padding=2),nn.GELU(),
                nn.Conv2d(hidden,hidden,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            width=hidden
        elif spec.architecture=='text_mean':
            self.backbone=nn.Embedding(prep.state['vocabulary_size'],hidden,padding_idx=0)
            width=hidden
        elif spec.architecture=='resnet18':
            from torchvision.models import resnet18,ResNet18_Weights
            if spec.initialization=='pretrained' and not allow_downloads:
                from pathlib import Path
                from urllib.parse import urlparse
                checkpoint=Path(torch.hub.get_dir())/'checkpoints'/Path(urlparse(ResNet18_Weights.IMAGENET1K_V1.url).path).name
                if not checkpoint.is_file():
                    raise FileNotFoundError('Pretrained ResNet weights are not cached; prefetch or explicitly enable downloads. No silent fallback.')
            self.backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if spec.initialization=='pretrained' else None)
            width=self.backbone.fc.in_features
            self.backbone.fc=nn.Identity()
        elif spec.architecture=='distilbert':
            from transformers import AutoModel
            self.backbone=AutoModel.from_pretrained('distilbert/distilbert-base-uncased',
                revision='12040accade4e8a0f71eabdb258fecc2e7e948be',local_files_only=not allow_downloads,trust_remote_code=False)
            width=self.backbone.config.hidden_size
        else: raise ValueError('Unsupported encoder')
        if spec.tuning!='full':
            for parameter in self.backbone.parameters(): parameter.requires_grad=False
            if spec.tuning=='partial':
                block=self.backbone.layer4 if spec.architecture=='resnet18' else self.backbone.transformer.layer[-1]
                for parameter in block.parameters(): parameter.requires_grad=True
        self.projection=nn.Sequential(nn.Linear(width,dim),nn.LayerNorm(dim))

    def train(self,mode=True):
        super().train(mode)
        # Frozen BatchNorm/dropout states must not drift with later splits.
        if self.tuning in ('frozen','partial'):
            self.backbone.eval()
            if self.tuning=="partial" and mode:
                block=self.backbone.layer4 if self.architecture=="resnet18" else self.backbone.transformer.layer[-1]
                block.train(True)
        return self

    def backbone_features(self,batch):
        x=batch[self.modality]
        if self.architecture=='text_mean':
            mask=batch['attention_mask'].unsqueeze(-1)
            h=(self.backbone(x)*mask).sum(1)/mask.sum(1).clamp_min(1)
        elif self.architecture=='distilbert':
            hidden=self.backbone(input_ids=x,attention_mask=batch['attention_mask']).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1)
            h=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        else: h=self.backbone(x)
        return h

    def forward(self,batch):
        key=self.modality+"_features"
        h=batch[key] if key in batch else self.backbone_features(batch)
        return self.projection(h)


def symmetric_infonce(first,second,temperature,groups=None):
    first=F.normalize(first,dim=1); second=F.normalize(second,dim=1)
    logits=first@second.T/temperature
    if groups is None:
        positive=torch.eye(len(first),dtype=torch.bool,device=first.device)
    else:
        positive=torch.tensor([[a==b for b in groups] for a in groups],device=first.device)
    def direction(scores,mask):
        return (torch.logsumexp(scores,dim=1)-torch.logsumexp(scores.masked_fill(~mask,-torch.inf),dim=1)).mean()
    return (direction(logits,positive)+direction(logits.T,positive.T))/2


def descriptor(batch,modality,vocabulary_size):
    if modality=='ecg': return F.adaptive_avg_pool1d(batch['ecg'],32).flatten(1)
    if modality=='image': return F.adaptive_avg_pool2d(batch['image'],(8,8)).flatten(1)
    if modality=='tabular': return batch['tabular']
    values=torch.zeros(len(batch['text']),vocabulary_size,device=batch['text'].device)
    values.scatter_add_(1,batch['text'],batch['attention_mask'].float())
    values[:,0]=0
    return F.normalize(values,dim=1)

class MultimodalModel(nn.Module):
    def __init__(self,plan,prep,n_labels=0,allow_downloads=False):
        super().__init__()
        self.plan=plan; self.modalities=[e.modality for e in plan.encoders]
        self.encoders=nn.ModuleDict({e.modality:Encoder(e,plan.hidden_dim,plan.embedding_dim,prep,allow_downloads) for e in plan.encoders})
        self.fusion=nn.Sequential(nn.Linear(2*plan.embedding_dim,plan.embedding_dim),nn.GELU())
        self.classifier=nn.Linear(plan.embedding_dim,n_labels) if n_labels else None
        self.vocabulary_size=prep.state.get('vocabulary_size',0)
        widths={'ecg':384,'tabular':prep.state.get('tabular_dim',0),'image':192,'text':self.vocabulary_size}
        self.predictors=nn.ModuleDict()
        if plan.strategy=='cross_prediction':
            for source,target in [self.modalities,self.modalities[::-1]]:
                self.predictors[source]=nn.Linear(plan.embedding_dim,widths[target])

    def forward(self,batch):
        embeddings={m:self.encoders[m](batch) for m in self.modalities}
        if self.plan.strategy=='supervised_fusion':
            joint=self.fusion(torch.cat([embeddings[m] for m in self.modalities],dim=1))
        else:
            joint=torch.cat([F.normalize(embeddings[m],dim=1) for m in self.modalities],dim=1)
        result={'modalities':embeddings,'joint':joint}
        if self.classifier is not None and self.plan.strategy=='supervised_fusion': result['logits']=self.classifier(joint)
        return result

    def loss_components(self,batch,output):
        if self.plan.strategy=='supervised_fusion':
            return {'total':F.binary_cross_entropy_with_logits(output['logits'],batch['target'])}
        a,b=[output['modalities'][m] for m in self.modalities]
        contrast=symmetric_infonce(a,b,self.plan.training.temperature,batch['group'])
        if self.plan.strategy=='contrastive': return {'total':contrast,'contrastive':contrast}
        directions={}
        for source,target in [self.modalities,self.modalities[::-1]]:
            truth=descriptor(batch,target,self.vocabulary_size).detach()
            directions[f'predict_{source}_to_{target}']=F.mse_loss(self.predictors[source](output['modalities'][source]),truth)
        return {'total':sum(directions.values())/2+self.plan.training.alignment_weight*contrast,
                'contrastive':contrast,**directions}

    def loss(self,batch,output):
        return self.loss_components(batch,output)['total']

class ECGOnlyModel(nn.Module):
    """Independent supervised baseline initialized from the same untrained ECG encoder."""
    def __init__(self, encoder, dimension, n_labels):
        super().__init__()
        self.encoder=encoder; self.modalities=['ecg']
        self.head=nn.Sequential(nn.Linear(dimension,dimension),nn.GELU())
        self.classifier=nn.Linear(dimension,n_labels)
    def forward(self,batch):
        encoded=self.encoder(batch); joint=self.head(encoded)
        return {'modalities':{'ecg':encoded},'joint':joint,'logits':self.classifier(joint)}
    def loss_components(self,batch,output):
        return {'total':F.binary_cross_entropy_with_logits(output['logits'],batch['target'])}
    def loss(self,batch,output): return self.loss_components(batch,output)['total']
