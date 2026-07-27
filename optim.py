import torch

from utils import INFO_LOG


def _task_gate_index(name):
    for marker in (
        'task_gate_bias.',
        'task_gate_scale.',
        'task_gate_delta_diag.',
        'task_gate_delta_left.',
        'task_gate_delta_right.',
        'task_gate_delta_full.',
    ):
        if marker in name:
            tail = name.split(marker, 1)[1]
            token = tail.split('.', 1)[0]
            return int(token) if token.isdigit() else None
    return None


def route_lower_named_parameters(model, insert_before_block=None):
    if not hasattr(model, 'embedding') or not hasattr(model, 'residual_blocks'):
        return []
    if insert_before_block is None:
        gate_indices = list(getattr(model, 'gated_block_indices', []))
        split_idx = min(gate_indices) if gate_indices else len(model.residual_blocks)
    else:
        split_idx = max(0, min(int(insert_before_block), len(model.residual_blocks)))
    named = [('embedding.' + name, param) for name, param in model.embedding.named_parameters()]
    for block_idx, block in enumerate(model.residual_blocks):
        if block_idx >= split_idx:
            continue
        for name, param in block.named_parameters():
            named.append(('residual_blocks.{}.{}'.format(block_idx, name), param))
    return named


def route_top_named_parameters(model, insert_before_block=None):
    if not hasattr(model, 'residual_blocks'):
        return []
    if insert_before_block is None:
        gate_indices = list(getattr(model, 'gated_block_indices', []))
        split_idx = min(gate_indices) if gate_indices else len(model.residual_blocks)
    else:
        split_idx = max(0, min(int(insert_before_block), len(model.residual_blocks)))
    named = []
    for block_idx, block in enumerate(model.residual_blocks):
        if block_idx < split_idx:
            continue
        for name, param in block.named_parameters():
            named.append(('residual_blocks.{}.{}'.format(block_idx, name), param))
    return named


def _trainable_unique(params):
    out = []
    seen = set()
    for param in params:
        if param is None or not param.requires_grad or id(param) in seen:
            continue
        out.append(param)
        seen.add(id(param))
    return out


def build_optimizer(args, model):
    gate_params = list(model.base_gate_parameters())
    condition_params = list(model.gate_condition_parameters())
    ibc_params = list(model.ibc_parameters()) if hasattr(model, 'ibc_parameters') else []
    split_idx = min(getattr(model, 'gated_block_indices', []) or [len(model.residual_blocks)])
    lower_params = [p for _, p in route_lower_named_parameters(model, split_idx)]
    top_params = [p for _, p in route_top_named_parameters(model, split_idx)]

    gate_ids = {id(p) for p in gate_params}
    condition_ids = {id(p) for p in condition_params}
    ibc_ids = {id(p) for p in ibc_params}
    lower_params = [p for p in lower_params if id(p) not in gate_ids and id(p) not in condition_ids and id(p) not in ibc_ids]
    lower_ids = {id(p) for p in lower_params}
    top_params = [
        p for p in top_params
        if id(p) not in gate_ids and id(p) not in condition_ids and id(p) not in ibc_ids and id(p) not in lower_ids
    ]
    top_ids = {id(p) for p in top_params}
    main_params = [
        p for p in model.parameters()
        if p.requires_grad
        and id(p) not in gate_ids
        and id(p) not in condition_ids
        and id(p) not in ibc_ids
        and id(p) not in lower_ids
        and id(p) not in top_ids
    ]

    condition_lr_mult = float(args.gate_condition_lr_mult)
    old_condition_lr_mult = condition_lr_mult if args.gate_old_condition_lr_mult is None else float(args.gate_old_condition_lr_mult)
    old_condition_params = []
    if old_condition_lr_mult != condition_lr_mult and condition_params:
        kept_condition_params = []
        condition_param_ids = {id(p) for p in condition_params}
        current_task = int(args.n_tasks) - 1
        for name, param in model.named_parameters():
            if id(param) not in condition_param_ids or not param.requires_grad:
                continue
            task_idx = _task_gate_index(name)
            if task_idx is not None and task_idx < current_task:
                old_condition_params.append(param)
            else:
                kept_condition_params.append(param)
        condition_params = kept_condition_params

    groups = []

    def add(params, lr):
        params = _trainable_unique(params)
        if params:
            groups.append({'params': params, 'lr': lr})
        return params

    main_params = add(main_params, args.lr)
    lower_params = add(lower_params, args.lr * float(args.shared_lower_lr_scale))
    top_params = add(top_params, args.lr * float(args.shared_top_lr_scale))
    gate_params = add(gate_params, args.lr * float(args.gate_lr_mult) * float(args.shared_top_lr_scale))
    condition_params = add(condition_params, args.lr * condition_lr_mult)
    old_condition_params = add(old_condition_params, args.lr * old_condition_lr_mult)
    ibc_params = add(ibc_params, args.lr)

    return torch.optim.Adam(groups, lr=args.lr, weight_decay=0)


def apply_initial_epoch_policy(args, model, epoch):
    if int(args.gate_freeze_epochs) <= 0:
        return
    freeze_gate = epoch < int(args.gate_freeze_epochs)
    for param in model.gate_parameters():
        param.requires_grad = not freeze_gate
    INFO_LOG('[GATE-FREEZE epoch {}] freeze_gate={}'.format(epoch, freeze_gate))


def apply_continual_policies(args, model):
    current_task = int(args.n_tasks) - 1
    if int(args.freeze_lower_after_initial) == 1 and current_task > 0:
        lower_named = route_lower_named_parameters(model)
        for _, param in lower_named:
            param.requires_grad = False
        INFO_LOG('[LOWER-FREEZE] froze embedding and lower residual blocks ({} scalars)'.format(
            sum(param.numel() for _, param in lower_named)
        ))
    if int(args.freeze_old_heads) == 1 and current_task > 0:
        frozen = 0
        for task_id in range(min(current_task, len(model.task_classifier))):
            for param in model.task_classifier[task_id].parameters():
                param.requires_grad = False
                frozen += param.numel()
        INFO_LOG('[HEAD-FREEZE] froze previous task heads ({} scalars)'.format(frozen))
    if int(args.freeze_old_gate_conditions) == 1 and current_task > 0:
        frozen = model.freeze_old_task_gate_conditions(current_task)
        INFO_LOG('[ROUTE-FREEZE] froze previous task route parameters ({} scalars)'.format(frozen))
    elif current_task > 0:
        INFO_LOG('[ROUTE] previous task route parameters remain trainable for FR-guided reallocation')
    if current_task > 0 and hasattr(model, 'ibc_parameters') and len(model.ibc_parameters()) > 0:
        frozen = model.freeze_ibc_modules()
        INFO_LOG('[IBC] fixed initial-boundary head during continual training ({} scalars)'.format(frozen))
