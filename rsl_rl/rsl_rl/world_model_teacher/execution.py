# Modifications Copyright (c) 2026 OPPO.
# Copyright (c) 2026 ETH Zurich, Chong Zhang
# SPDX-License-Identifier: MIT
"""MLP-only AMP and pure tensor kernels, following SuperMimic train.py.

Compile callables instead of replacing Modules: parameters, optimizer identity
and checkpoint state_dict keys remain unchanged. Physics/FK/reward math and FSQ
receive float32 outputs, even when MLP matmuls use bf16.
"""
# MLP autocast pattern adapted from supermimic_vibed networks.py a1508d4;
# see SUPERMIMIC_LICENSE. Pure kernel boundaries follow its train.py.
import torch

AMP_DTYPE=None


def configure_execution(amp='none',tf32=False):
    global AMP_DTYPE
    if amp not in ('none','bf16'):raise ValueError('AMP must be none or bf16')
    AMP_DTYPE=torch.bfloat16 if amp=='bf16' else None
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=tf32


def run_mlp(net,x):
    if AMP_DTYPE is None or x.device.type!='cuda':return net(x)
    with torch.autocast('cuda',dtype=AMP_DTYPE):return net(x).float()


def imagined_step(model,policy,provider,state,z,memory,history,context,normalized,foot_history=None):
    reference=provider.motion_reference(state,context)
    if foot_history is not None:
        return policy(history, reference, z, foot_history=foot_history)
    return policy(history, reference, z, actor_proprio=provider.actor_proprio(state,memory))


class CompactKernels:
    """Compile model, policy and critic separately from task geometry and rewards.

    Fullgraph rejects unexpected graph breaks in each compiled boundary. The
    arena raster is constructed once before training and is read by eager task queries.
    """
    def __init__(self,model,task,*,enabled=False,backend='inductor'):
        from .compact_loss import compact_loss_tensor
        compile_fn=lambda fn:torch.compile(fn,backend=backend,fullgraph=True,dynamic=False) if enabled else fn
        self.imagined_step=compile_fn(imagined_step)
        self.dynamics=compile_fn(model.forward)
        self.critic_features=compile_fn(task.critic_features)
        if getattr(task, "grounded_terrain", None) is not None:
            self.loss=lambda batch,mask:compact_loss_tensor(model,task,batch,mask,self.dynamics)
            self.reward=task.step
        else:
            self.loss=compile_fn(lambda batch,mask:compact_loss_tensor(model,task,batch,mask))
            self.reward=compile_fn(task.step)
