"""O(3)-equivariant scalar/vector/STF rank-2 message passing.
Cartesian realization of l=0, 1, 2 (even-parity rank 2). Not a reproduction
of PaiNN, NequIP or MACE. Only invariant scalars pass through nonlinear MLPs;
directional features transform by R or R Q R^T. Receiver-first edge convention
matches Catalyst EGNN. Fixed input geometry and image shifts are preserved.
"""
from __future__ import annotations
import torch
from torch import nn
from .egnn import get_edge_geometry, GaussianRadialBasis, CosineCutoff


def stf(a):
    a = (a + a.transpose(-1, -2)) * .5
    return a - a.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3, device=a.device, dtype=a.dtype) / 3


def invariant_features(h, v=None, q=None):
    """Rotation/reflection-invariant readout, including channel norms."""
    items = [h]
    if v is not None: items.append((v.square().sum(-1)+1e-10).sqrt())
    if q is not None: items.append((q.square().sum((-1,-2))+1e-10).sqrt())
    return torch.cat(items, -1)


class CartesianLayer(nn.Module):
    def __init__(self, dim, radial_dim, vectors=0, tensors=0, many_body=False, hidden_dim=None, edge_attr_dim=0, norm=True, residual=True, dropout=0., act=None, edge_chunk_size=16384):
        super().__init__()
        self.vc, self.qc, self.many_body = vectors, tensors, many_body
        self.dim, self.chunk = dim, int(edge_chunk_size)
        self.edge_attr_dim = edge_attr_dim
        self.residual = residual
        if self.chunk < 1: raise ValueError('edge_chunk_size must be positive')
        width = hidden_dim or dim
        def mlp(a,b):
            import copy
            return nn.Sequential(nn.Linear(a,width),copy.deepcopy(act) if act is not None else nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,b))
        # scalar message gates, including directional projections of sender features.
        self.edge = mlp(2*dim+radial_dim+vectors+tensors+edge_attr_dim, dim+2*vectors+2*tensors)
        self.update = mlp(2*dim+vectors+tensors+(2 if many_body else 0), dim+vectors+tensors)
        self.norm = nn.LayerNorm(dim) if norm else nn.Identity()
        if vectors: self.vmix = nn.Linear(vectors,vectors,bias=False)
        if tensors: self.qmix = nn.Linear(tensors,tensors,bias=False)
        if many_body:
            if not vectors or not tensors: raise ValueError('many_body requires vectors and tensors')
            self.v_to_q = nn.Linear(vectors,tensors,bias=False)
            self.q_to_v = nn.Linear(tensors,vectors,bias=False)
            self.v_gate = nn.Linear(dim,vectors)
            self.q_gate = nn.Linear(dim,tensors)

    def edge_messages(self,h,v,q,src,dst,u,rbf,env,attr):
        xs=[h[src],h[dst],rbf]
        if self.vc: xs.append((v[dst]*u[:,None,:]).sum(-1))
        if self.qc: xs.append(torch.einsum('eijk,ej,ek->ei',q[dst],u,u))
        if self.edge_attr_dim: xs.append(attr)
        m=self.edge(torch.cat(xs,-1))*env
        ms=m[:,:self.dim]; g=m[:,self.dim:]; k=0
        if self.vc:
            a,b=g[:,k:k+self.vc],g[:,k+self.vc:k+2*self.vc]; k+=2*self.vc
            mv=a[...,None]*u[:,None,:]+b[...,None]*v[dst]
        else: mv=h.new_zeros((len(src),0,3))
        if self.qc:
            a,b=g[:,k:k+self.qc],g[:,k+self.qc:k+2*self.qc]
            qq=stf(u[:,:,None]*u[:,None,:])
            mq=a[...,None,None]*qq[:,None]+b[...,None,None]*q[dst]
        else: mq=h.new_zeros((len(src),0,3,3))
        return ms,mv,mq

    def forward(self,h,v,q,edge_index,u,radial,env,edge_attr):
        src,dst=edge_index; n=len(h)
        sh=h.new_zeros((n,self.dim)); sv=h.new_zeros((n,self.vc,3)); sq=h.new_zeros((n,self.qc,3,3))
        den=h.new_zeros((n,1)); den.index_add_(0,src,env.to(h.dtype)); den=den.clamp_min(1.)
        # Per-chunk recomputation keeps edge activations out of the saved backward graph.
        for i in range(0,len(src),self.chunk):
            sl=slice(i,i+self.chunk); args=(h,v,q,src[sl],dst[sl],u[sl],radial[sl],env[sl],edge_attr[sl])
            def reduced(h,v,q,s,d,u,r,e,a):
                ms,mv,mq=self.edge_messages(h,v,q,s,d,u,r,e,a)
                return (h.new_zeros((n,self.dim)).index_add(0,s,ms.to(h.dtype)),h.new_zeros((n,self.vc,3)).index_add(0,s,mv.to(h.dtype)),h.new_zeros((n,self.qc,3,3)).index_add(0,s,mq.to(h.dtype)))
            if self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                a,b,c=checkpoint(reduced,*args,use_reentrant=False)
            else: a,b,c=reduced(*args)
            sh=sh+a; sv=sv+b; sq=sq+c
        sh=sh/den; sv=sv/den[...,None]; sq=sq/den[...,None,None]
        vv=self.vmix(v.transpose(1,2)).transpose(1,2)+sv if self.vc else v
        qq=self.qmix(q.permute(0,2,3,1)).permute(0,3,1,2)+sq if self.qc else q
        extra=[]
        if self.many_body:
            # Products of aggregated neighbor moments couple independent bonds.
            # STF(v⊗v) and Qv are equivariant; their contractions are invariant.
            w=self.v_to_q(vv.transpose(1,2)).transpose(1,2)
            qq=qq+torch.sigmoid(self.q_gate(h))[...,None,None]*stf(w[...,None]*w[...,None,:])
            qv=self.q_to_v(qq.permute(0,2,3,1)).permute(0,3,1,2)
            vv=vv+torch.sigmoid(self.v_gate(h))[...,None]*torch.einsum('ncij,ncj->nci',qv,vv)
            extra=[torch.einsum('ncij,nci,ncj->nc',qv,vv,vv).mean(-1,keepdim=True),torch.einsum('ncij,ncjk,ncki->nc',qq,qq,qq).mean(-1,keepdim=True)]
        z=self.update(torch.cat([invariant_features(h,vv if self.vc else None,qq if self.qc else None),sh,*extra],-1)); dh=z[:,:self.dim]
        if self.vc: vv=vv*torch.sigmoid(z[:,self.dim:self.dim+self.vc])[...,None]
        if self.qc: qq=stf(qq*torch.sigmoid(z[:,self.dim+self.vc:])[...,None,None])
        return self.norm(h+dh if self.residual else dh),vv,qq


class CartesianEquivariantStack(nn.Module):
    """Generic normalized message passing. h_vector [N,C,3], h_tensor [N,C,3,3].
    Optional initial vector/tensor features must already transform correctly.
    h_scalar contains the invariant output for existing scalar decoders.
    """
    def __init__(self, dim, num_layers=2, rbf_dim=16, cutoff=None, vector_channels=16, tensor_channels=8, lmax=2, many_body=False, hidden_dim=None, edge_attr_dim=0, edge_attr_key=None, norm=True, residual=True, dropout=0., act=None, trainable_rbf=False, edge_chunk_size=16384):
        super().__init__()
        if lmax not in (0,1,2) or num_layers<1: raise ValueError('lmax must be 0, 1 or 2 and num_layers positive')
        self.vc=vector_channels if lmax>=1 else 0; self.qc=tensor_channels if lmax>=2 else 0
        if (lmax>=1 and self.vc<1) or (lmax>=2 and self.qc<1): raise ValueError('Active directional channels must be positive')
        self.edge_attr_dim=edge_attr_dim; self.edge_attr_key=edge_attr_key or 'edge_attr'
        self.rbf=GaussianRadialBasis(rbf_dim,cutoff,trainable=trainable_rbf); self.envelope=CosineCutoff(cutoff)
        self.layers=nn.ModuleList([CartesianLayer(dim,rbf_dim,self.vc,self.qc,many_body,hidden_dim,edge_attr_dim,norm,residual,dropout,act,edge_chunk_size) for _ in range(num_layers)])
        self.readout=nn.Linear(dim+self.vc+self.qc,dim) if self.vc or self.qc else nn.Identity()
        self.capture_layers=False

    def forward(self,data):
        h=data.h_scalar; n=len(h); _,dist,u=get_edge_geometry(data)
        radial=self.rbf(dist); env=self.envelope(dist)
        attr=getattr(data,self.edge_attr_key,None) if self.edge_attr_dim else None
        if attr is None:
            if self.edge_attr_dim: raise ValueError('Required scalar edge attributes missing')
            attr=h.new_zeros((len(dist),0))
        if attr.shape!=(len(dist),self.edge_attr_dim): raise ValueError('Wrong scalar edge attribute shape')
        v=getattr(data,'h_vector',None) if self.vc else None; q=getattr(data,'h_tensor',None) if self.qc else None
        if v is None: v=h.new_zeros((n,self.vc,3))
        if q is None: q=h.new_zeros((n,self.qc,3,3))
        if v.shape!=(n,self.vc,3) or q.shape!=(n,self.qc,3,3): raise ValueError('Invalid vector/tensor channels')
        q=stf(q)
        traces=[]
        for layer in self.layers:
            h,v,q=layer(h,v,q,data.edge_index,u,radial,env,attr)
            if self.capture_layers: traces.append(invariant_features(h,v if self.vc else None,q if self.qc else None))
        data.h_scalar=self.readout(invariant_features(h,v if self.vc else None,q if self.qc else None)); data.h_1=data.h_scalar
        data.h_vector=v if self.vc else None; data.h_tensor=q if self.qc else None
        if self.capture_layers: data.layer_invariants=traces
        return data
