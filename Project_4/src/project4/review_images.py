"""Small, hashed plot attachments for the existing Responses API interface."""
import base64,io
from pathlib import Path
from PIL import Image
from .io import file_hash


def prepare_images(candidates,directory,limit=3,exclude_hashes=None):
    directory=Path(directory)/'review_images';directory.mkdir(exist_ok=True)
    # Prefer diagnostic/comparison figures over redundant embedding projections.
    preferred=sorted(candidates,key=lambda x:(0 if any(k in Path(x[1].path).name for k in ['qualitative_retrieval','scientific_distributions','imputation_summary','population_allocations','retrieval_comparisons','semantic_annotations','association_heatmap','performance','bootstrap']) else 1,x[0]))
    result=[];seen=set(exclude_hashes or [])
    for ref,item in preferred:
        if len(result)>=limit:break
        if item.sha256 in seen or item.kind!='visualization':continue
        if file_hash(item.path)!=item.sha256:continue
        with Image.open(item.path) as original:
            if original.width*original.height>20000000:continue
            picture=original.convert('RGB');picture.thumbnail((1400,1000));buffer=io.BytesIO();picture.save(buffer,format='PNG')
            if buffer.tell()>1024**2:
                picture.thumbnail((700,500));buffer=io.BytesIO();picture.save(buffer,format='PNG')
            if buffer.tell()>1024**2:continue
        path=directory/(item.sha256[:20]+'.png');path.write_bytes(buffer.getvalue());seen.add(item.sha256)
        result.append({'evidence_ref':ref,'source_sha256':item.sha256,'supplied_sha256':file_hash(path),'supplied_path':str(path),
            'width':picture.width,'height':picture.height,'bytes':buffer.tell(),'detail':'high',
            'data_url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()})
    return result
