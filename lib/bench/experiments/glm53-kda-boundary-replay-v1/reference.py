"""Exact reviewed safe-gate-v4 recurrence reference bodies; no native imports."""
import math


def fp64_delta_step(state,q,k,v,raw_a,raw_beta,alog,bias):
    """Small independent list reference: state[V,K], not kernel index arithmetic."""
    q=[float(x) for x in q];k=[float(x) for x in k];v=[float(x) for x in v]
    qn=math.sqrt(math.fsum(x*x for x in q)+1e-6);kn=math.sqrt(math.fsum(x*x for x in k)+1e-6)
    q=[x/qn for x in q];k=[x/kn for x in k]
    decay=[math.exp(-5/(1+math.exp(-math.exp(alog)*(a+d)))) for a,d in zip(raw_a,bias,strict=True)]
    beta=1/(1+math.exp(-raw_beta))
    decayed=[[x*d for x,d in zip(row,decay,strict=True)] for row in state]
    correction=[beta*(target-math.fsum(x*y for x,y in zip(row,k,strict=True))) for row,target in zip(decayed,v,strict=True)]
    result=[[x+c*y for x,y in zip(row,k,strict=True)] for row,c in zip(decayed,correction,strict=True)]
    output=[math.fsum(x*y for x,y in zip(row,q,strict=True))*len(k)**-.5 for row in result]
    return result,output


def reference_step(torch,state,q,k,v,a,b,alog,bias):
    """CPU FP64 direct delta recurrence; no chunk solve, gate cumsum, Triton, or snapshots."""
    q=q.double();k=k.double();v=v.double()
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()
    k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
    decay=(-5*torch.sigmoid(alog.double().reshape(16,1).exp()*(a.double()+bias.double().reshape(16,128)))).exp()
    state=state*decay.unsqueeze(-2)
    correction=torch.sigmoid(b.double()).unsqueeze(-1)*(v-torch.matmul(state,k.unsqueeze(-1)).squeeze(-1))
    state=state+correction.unsqueeze(-1)*k.unsqueeze(-2)
    output=torch.matmul(state,q.unsqueeze(-1)).squeeze(-1)*128**-.5
    return state,output
