from copy import deepcopy

from model import LoR


def _as_state_dict(payload):
    if isinstance(payload, dict) and 'net' in payload and isinstance(payload['net'], dict):
        return payload['net']
    return payload


def load_state_dict_compatible(model, payload, strict=False, logger=None):
    state_dict = dict(_as_state_dict(payload))
    return model.load_state_dict(state_dict, strict=strict)


def get_model(args):
    return LoR(args)


def get_past_model(args, task_dict):
    args_past = deepcopy(args)
    args_past.n_tasks -= 1
    if hasattr(args_past, 'target_sizes'):
        args_past.target_sizes = list(args_past.target_sizes)[:args_past.n_tasks]
    past_model = get_model(args_past)
    load_state_dict_compatible(past_model, task_dict, strict=False)
    for _, param in past_model.named_parameters():
        param.requires_grad = False
    past_model.eval()
    return past_model


def forward_logits(args, model, inputs, task_num, onecall, batch_idx=None, batch_num=None):
    return model(inputs, task_num=task_num, onecall=onecall), []

