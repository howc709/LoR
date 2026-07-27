import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data_loader as data_loader
from engine import forward_logits, get_model, load_state_dict_compatible
from train_initial import add_args
from utils import INFO_LOG, accuracy_test, build_checkpoint_state, getBatch, model_test, timer


@torch.no_grad()
def teacher_topk_targets(teacher_args, teacher, inputs, task_num, topk, temperature):
    teacher_logits, _ = forward_logits(teacher_args, teacher, inputs, task_num=task_num, onecall=False)
    k = min(int(topk), int(teacher_logits.shape[-1]))
    temp = float(temperature)
    teacher_top, teacher_top_idx = torch.topk(teacher_logits, k=k, dim=-1, sorted=True)
    teacher_prob = F.softmax(teacher_top / temp, dim=-1)
    del teacher_logits
    return teacher_top_idx, teacher_prob


def topk_kl_loss_from_teacher_topk(student_logits, teacher_top_idx, teacher_prob, temperature):
    temp = float(temperature)
    student_top = student_logits.gather(1, teacher_top_idx)
    student_logprob = F.log_softmax(student_top / temp, dim=-1)
    return F.kl_div(student_logprob, teacher_prob, reduction='batchmean') * (temp * temp)


def main():
    parser = argparse.ArgumentParser()
    add_args(parser)
    parser.add_argument('--paths', type=str, required=True, help='Initial-task checkpoint.')
    args = parser.parse_args()

    if int(getattr(args, 'ibc_enable', 0)) != 1:
        raise ValueError('train_ibc.py requires --ibc_enable 1')
    loss_mode = str(getattr(args, 'ibc_loss', 'ce_topk')).lower()
    if loss_mode not in ('ce', 'topk_kl', 'ce_topk'):
        raise ValueError('unknown ibc_loss: {}'.format(loss_mode))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    dl = data_loader.Data_Loader({
        'model_type': 'generator',
        'dir_name': args.datapath,
        'dir_name_index': args.datapath_index,
    })
    all_samples = dl.item
    items = dl.item_dict
    print('len(source)', len(items))

    shuffle_indices = np.random.permutation(np.arange(len(all_samples)))
    all_samples = all_samples[shuffle_indices]
    dev_sample_index = -1 * int(args.split_percentage * float(len(all_samples)))
    dev_sample_index_valid = int(dev_sample_index * 0.75)
    train_set = all_samples[:dev_sample_index]
    valid_set = all_samples[dev_sample_index:dev_sample_index_valid]
    test_set = all_samples[dev_sample_index_valid:]

    args.epochs = int(args.ibc_epochs)
    args.lr = float(args.ibc_lr)
    args.n_tasks = 1
    args.item_size = len(items)
    args.target_sizes = [len(items)]
    args.device = 'cpu' if args.gpu_num == 'cpu' else torch.device(
        'cuda:' + str(args.gpu_num) if torch.cuda.is_available() else 'cpu'
    )

    payload = torch.load(args.paths, map_location=args.device)
    model = get_model(args).to(args.device)
    load_state_dict_compatible(model, payload, strict=False, logger=INFO_LOG)
    frozen, trainable = model.freeze_non_ibc_for_calibration()
    INFO_LOG('[IBC] frozen_base={} trainable_ibc={}'.format(frozen, trainable))

    teacher_args = argparse.Namespace(**vars(args))
    teacher_args.ibc_enable = 0
    teacher = get_model(teacher_args).to(args.device)
    load_state_dict_compatible(teacher, payload, strict=False, logger=INFO_LOG)
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()

    optimizer = torch.optim.Adam([p for p in model.ibc_parameters() if p.requires_grad], lr=args.lr, weight_decay=0)
    criterion = nn.CrossEntropyLoss()
    best_perform_eval = 0.0
    best_perform_test = 0.0
    count = 0
    lambda_topk = float(args.ibc_lambda_topk)
    topk = int(args.ibc_topk)
    temperature = float(args.ibc_temperature)
    ibc_update_steps = 2

    INFO_LOG('[IBC] teacher full logits are reduced to topK targets before student forward')
    final_epoch = -1
    for epoch in range(args.epochs):
        final_epoch = epoch
        model.train()
        train_loss = 0.0
        ce_total = 0.0
        topk_total = 0.0
        batch_count = 0
        correct = 0
        total = 0
        max_train_batches = int(args.max_train_batches)
        full_micro_batches = int(len(train_set) // args.train_batch_size)
        usable_micro_batches = (full_micro_batches // ibc_update_steps) * ibc_update_steps
        if max_train_batches > 0:
            usable_micro_batches = min(usable_micro_batches, max_train_batches)
        if usable_micro_batches <= 0:
            raise ValueError('IBC has no complete training batches')
        batch_num = usable_micro_batches
        train_start = timer()
        INFO_LOG('-------------------------------------------------------ibc_train')
        optimizer.zero_grad()
        for batch_idx, batch_sam in enumerate(getBatch(train_set, args.train_batch_size)):
            if batch_idx >= usable_micro_batches:
                break
            inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
            targets = torch.LongTensor(batch_sam[:, 1:]).reshape(-1).to(args.device)

            teacher_top_idx = None
            teacher_prob = None
            if loss_mode in ('topk_kl', 'ce_topk'):
                teacher_top_idx, teacher_prob = teacher_topk_targets(
                    teacher_args, teacher, inputs, task_num=0, topk=topk, temperature=temperature
                )

            outputs, _ = forward_logits(args, model, inputs, task_num=0, onecall=False)
            ce_loss = criterion(outputs, targets)
            if loss_mode == 'ce':
                tk_loss = outputs.new_tensor(0.0)
                loss = ce_loss
            elif loss_mode == 'topk_kl':
                tk_loss = topk_kl_loss_from_teacher_topk(outputs, teacher_top_idx, teacher_prob, temperature)
                loss = lambda_topk * tk_loss
            else:
                tk_loss = topk_kl_loss_from_teacher_topk(outputs, teacher_top_idx, teacher_prob, temperature)
                loss = ce_loss + lambda_topk * tk_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('IBC loss is not finite at epoch {} batch {}'.format(epoch, batch_idx))
            (loss / float(ibc_update_steps)).backward()
            stop_now = batch_idx + 1 >= usable_micro_batches
            should_step = ((batch_idx + 1) % ibc_update_steps == 0) or stop_now
            if should_step:
                if args.clipgrad is not None:
                    torch.nn.utils.clip_grad_norm_(model.ibc_parameters(), args.clipgrad)
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item()
            ce_total += ce_loss.detach().item()
            topk_total += tk_loss.detach().item()
            batch_count += 1
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if batch_idx % max(10, int(batch_num // 100)) == 0:
                INFO_LOG('epoch: {}\t {}/{}'.format(epoch, batch_idx, batch_num))
                print('Loss: %.4f | CE: %.4f | topK: %.4f | Acc(hit@1): %.4f%% (%d/%d)' % (
                    train_loss / (batch_idx + 1),
                    ce_total / (batch_idx + 1),
                    topk_total / (batch_idx + 1),
                    100.0 * correct / max(1, total),
                    correct,
                    total,
                ))
            if stop_now:
                if max_train_batches > 0:
                    INFO_LOG('[LIMIT] max_train_batches reached: {}'.format(max_train_batches))
                break
        INFO_LOG('[IBC-LOSS epoch {}] ce: {:.6e} | topk: {:.6e}'.format(
            epoch,
            ce_total / max(1, batch_count),
            topk_total / max(1, batch_count),
        ))
        INFO_LOG('TIME FOR EPOCH During IBC (min): {:.6f}'.format((timer() - train_start) / 60.0))

        model.eval()
        list_ = [[] for _ in range(6)]
        INFO_LOG('-------------------------------------------------------ibc_valid')
        max_eval_batches = int(args.max_eval_batches)
        with torch.no_grad():
            for eval_batch_idx, batch_sam in enumerate(getBatch(valid_set, args.val_batch_size)):
                inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
                targets = torch.LongTensor(batch_sam[:, -1]).reshape(-1).to(args.device)
                outputs, _ = forward_logits(args, model, inputs, task_num=0, onecall=True)
                _, sort_idx_20 = torch.topk(outputs, k=args.top_k + 15, sorted=True)
                _, sort_idx_5 = torch.topk(outputs, k=args.top_k, sorted=True)
                result_ = accuracy_test(
                    sort_idx_5.data.cpu().numpy(),
                    sort_idx_20.data.cpu().numpy(),
                    targets.data.cpu().numpy(),
                    list_,
                )
                if max_eval_batches > 0 and eval_batch_idx + 1 >= max_eval_batches:
                    INFO_LOG('[LIMIT] max_eval_batches reached: {}'.format(max_eval_batches))
                    break
        mrr_5 = sum(result_[0]) / float(len(result_[0]))
        print('epoch:%d\t mrr@5:%.4f' % (epoch, mrr_5))
        INFO_LOG('Accuracy mrr_5: {}'.format(mrr_5))
        if epoch == 0 or best_perform_eval < mrr_5:
            best_perform_eval = mrr_5
            count = 0
            best_perform_test = model_test(args, test_set, model, epoch, [[] for _ in range(6)], best_perform_test)
        else:
            count += 1
        print('count', count)
        if count == 5:
            break

    if final_epoch >= 0:
        torch.save(build_checkpoint_state(model, {
            'final_epoch': final_epoch,
            'best_eval_mrr5': best_perform_eval,
            'best_test_mrr5': best_perform_test,
        }), args.savepath + '.t7')


if __name__ == '__main__':
    main()
