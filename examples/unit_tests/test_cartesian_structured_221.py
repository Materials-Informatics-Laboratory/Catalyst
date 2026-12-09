import torch
import pytest
from types import SimpleNamespace
from catalyst.ml.gnn.modules.processors.equivariant_processor import EquivariantProcessor
from catalyst.ml.gnn import GNN, StructuredNodeTask, build_model

@pytest.mark.parametrize('backend,update',[('egnn',False),('egnn',True),('cartesian_scalar',False),('scalar_vector',False),('scalar_vector_tensor',False),('many_body',False)])
def test_geometry_and_gradient(backend,update):
    torch.manual_seed(4); torch.set_num_threads(1)
    n=15; pos=torch.rand(n,3,dtype=torch.float64)*4; cell=torch.eye(3,dtype=pos.dtype)*4
    i,j=torch.where(~torch.eye(n,dtype=torch.bool)); edges=torch.stack([i,j]); shifts=-torch.round((pos[j]-pos[i])/4).long(); h=torch.randn(n,16,dtype=pos.dtype)
    r,_=torch.linalg.qr(torch.randn(3,3,dtype=pos.dtype)); r[:,0]*=-1 if torch.linalg.det(r)>0 else 1
    net=EquivariantProcessor(dim=16,num_layers=2,cutoff=3,rbf_dim=8,equivariant_type=backend,vector_channels=4,tensor_channels=3,edge_chunk_size=24,update_pos=update,coord_update_scale=.02).double()
    def data(p=pos,c=cell,sh=shifts,e=edges,hh=h): return SimpleNamespace(pos=p.clone(),cell=c,edge_index=e,shifts=sh,h_scalar=hh.clone(),pbc=torch.ones(3,dtype=torch.bool))
    net.eval(); a=net(data()); b=net(data(pos@r+3,cell@r)); torch.testing.assert_close(a.h_scalar,b.h_scalar,rtol=1e-8,atol=1e-8)
    if getattr(a,'h_vector',None) is not None: torch.testing.assert_close(a.h_vector@r,b.h_vector,rtol=1e-8,atol=1e-8)
    if getattr(a,'h_tensor',None) is not None:
        torch.testing.assert_close(r.T@a.h_tensor@r,b.h_tensor,rtol=1e-8,atol=1e-8)
        torch.testing.assert_close(a.h_tensor.diagonal(dim1=-2,dim2=-1).sum(-1),torch.zeros_like(a.h_tensor[...,0,0]),atol=1e-9,rtol=0)
    if update: torch.testing.assert_close(a.pos_updated@r+3,b.pos_updated,rtol=1e-8,atol=1e-8)
    perm=torch.randperm(n); inv=torch.argsort(perm); c=net(data(pos[perm],cell,shifts,inv[edges],h[perm])); torch.testing.assert_close(a.h_scalar,c.h_scalar[inv],rtol=1e-8,atol=1e-8)
    im=torch.randint(-2,3,(n,3)); d=net(data(pos+im.double()@cell,cell,shifts+im[i]-im[j])); torch.testing.assert_close(a.h_scalar,d.h_scalar,rtol=1e-8,atol=1e-8)
    net.train(); x=pos.clone().requires_grad_(True); net(data(x)).h_scalar.square().mean().backward(); assert torch.isfinite(x.grad).all(); assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)

@pytest.mark.parametrize('backend',['cartesian_scalar','scalar_vector','scalar_vector_tensor','many_body'])
def test_public_builder(backend):
    from torch_geometric.data import Data
    model=build_model(model_type='equivariant',dim=16,num_convs=2,cutoff=4.,equivariant_type=backend,output_type='scalar',output_level='node',encoder_kwargs={'use_atom_features':False},processor_kwargs={'vector_channels':4,'tensor_channels':3})
    x=Data(pos=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),z=torch.tensor([13,13,13]),edge_index=torch.tensor([[0,0,1,1,2,2],[1,2,0,2,0,1]]),pbc=torch.tensor([False]*3))
    f=model.forward_features(x); assert f.h_scalar.shape==(3,16)
    if backend!='cartesian_scalar': assert f.h_vector.shape==(3,4,3)
    if backend in ('scalar_vector_tensor','many_body'): assert f.h_tensor.shape==(3,3,3,3)
    out=model.decode_features(f); assert torch.isfinite(out if torch.is_tensor(out) else out['scalar']).all()


def test_structured_train_validate_predict():
    class Model(torch.nn.Module):
        def __init__(self): super().__init__(); self.lin=torch.nn.Linear(3,2)
        def forward(self,d): return {'a':self.lin(d.pos)[None].expand(5,-1,-1)}
    n=8; model=Model(); engine=GNN(model,'cpu'); engine.optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    batch=SimpleNamespace(pos=torch.rand(n,3),targets={'b':torch.ones(5,n,2)})
    task=StructuredNodeTask({'a':1},{'b':1}); calls=[]
    def objective(p,y,v,d,lp): calls.append(model.training); return (p['a']-y['b']).square().mean()
    config={'model_dict':{'loss_params':{},'structured_task':task,'loss_fn':objective,'gradient_clip_norm':1.,'check_finite_loss':True},'device_dict':{'run_ddp':False},'io_dict':{}}
    engine.training_loader=[batch]; engine.validation_loader=[batch]; assert engine.train({'params':config})>=0; assert engine.validate(config)>=0; assert calls==[True,False]
    engine.validation_loader=[SimpleNamespace(pos=batch.pos)]; assert len(engine.predict(config)['pred'])==1
    with pytest.raises(ValueError): task.validate({'a':torch.ones(5,n+1,2)},batch)
