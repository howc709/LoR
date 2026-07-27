import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data_loader as data_loader
from engine import forward_logits, get_model, get_past_model, load_state_dict_compatible
from lor_args import add_lor_args
from optim import apply_continual_policies, apply_initial_epoch_policy, build_optimizer
from utils import INFO_LOG, accuracy_test, getBatch, model_test, model_test_acc, task_model, timer


def _checkpoint_sizes_to_args(sizes):
    return [int(size) - 1 for size in sizes]


def add_args(parser):
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--gpu_num', type=str, default='0')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--train_batch_size', type=int, default=1024)
    parser.add_argument('--val_batch_size', type=int, default=1024)
    parser.add_argument('--test_batch_size', type=int, default=1024)
    parser.add_argument('--datapath', type=str, default='./ColdRec/original_desen_finetune_click_nouserID.csv')
    parser.add_argument('--datapath_index', type=str, default='./Data/Session/index.csv')
    parser.add_argument('--savepath', type=str, default='./saved_models/task2')
    parser.add_argument('--paths', type=str, default='./saved_models/task1_ibc.t7')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split_percentage', type=float, default=0.2)
    parser.add_argument('--max_train_batches', type=int, default=0)
    parser.add_argument('--max_eval_batches', type=int, default=0)
    parser.add_argument('--clipgrad', type=float, default=None)
    parser.add_argument('--n_tasks', type=int, default=2)
    parser.add_argument('--item_size', type=int, default=1)
    parser.add_argument('--target_sizes', type=int, nargs='+', default=[1])
    parser.add_argument('--embedding_size', type=int, default=256)
    parser.add_argument('--block_num', type=int, default=4)
    parser.add_argument('--dilations', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--kernel_size', type=int, default=3)
    parser.add_argument('--pad_token', type=int, default=0)

    parser.add_argument('--use_fr', type=int, default=1)
    parser.add_argument('--fr_ratio', type=float, default=0.5)
    parser.add_argument('--fr_alpha', type=float, default=1.6)
    parser.add_argument('--fr_min_samples', type=int, default=1)
    parser.add_argument('--fr_soft_targets', type=int, default=1)
    parser.add_argument('--fr_temperature', type=float, default=2.0)
    parser.add_argument('--streaming_fr', type=int, default=1)
    add_lor_args(parser)


def functional_regularization_loss(args, model, inputs, criterion, ctx):
    if int(args.use_fr) != 1 or ctx.get('past_model') is None or args.n_tasks <= 1:
        return None, 0.0
    start = timer()
    n_fr = max(int(args.fr_min_samples), int(len(inputs) * float(args.fr_ratio)))
    n_fr = min(n_fr, len(inputs))
    fr_perm = torch.randperm(len(inputs), device=args.device)[:n_fr]
    losses = []
    for task_id in range(args.n_tasks - 1):
        fr_inputs = inputs[fr_perm, :-1] if task_id == 0 else inputs[fr_perm]
        with torch.no_grad():
            teacher_logits, _ = forward_logits(args, ctx['past_model'], fr_inputs, task_num=task_id, onecall=True)
        student_logits, _ = forward_logits(args, model, fr_inputs, task_num=task_id, onecall=True)
        if int(args.fr_soft_targets) == 1:
            temp = float(args.fr_temperature)
            teacher_prob = torch.softmax(teacher_logits / temp, dim=1)
            student_logprob = torch.log_softmax(student_logits / temp, dim=1)
            task_loss = F.kl_div(student_logprob, teacher_prob, reduction='batchmean') * (temp * temp)
        else:
            task_loss = criterion(student_logits, teacher_logits.argmax(dim=1))
        losses.append(task_loss)
    if not losses:
        return None, timer() - start
    return sum(losses) / len(losses), timer() - start


def functional_regularization_backward(args, model, inputs, criterion, ctx):
    if int(args.use_fr) != 1 or ctx.get('past_model') is None or args.n_tasks <= 1:
        return 0.0, 0.0
    start = timer()
    n_fr = max(int(args.fr_min_samples), int(len(inputs) * float(args.fr_ratio)))
    n_fr = min(n_fr, len(inputs))
    fr_perm = torch.randperm(len(inputs), device=args.device)[:n_fr]
    n_past = max(1, int(args.n_tasks) - 1)
    total_fr = 0.0
    for task_id in range(n_past):
        fr_inputs = inputs[fr_perm, :-1] if task_id == 0 else inputs[fr_perm]
        with torch.no_grad():
            teacher_logits, _ = forward_logits(args, ctx['past_model'], fr_inputs, task_num=task_id, onecall=True)
        student_logits, _ = forward_logits(args, model, fr_inputs, task_num=task_id, onecall=True)
        if int(args.fr_soft_targets) == 1:
            temp = float(args.fr_temperature)
            teacher_prob = torch.softmax(teacher_logits / temp, dim=1)
            student_logprob = torch.log_softmax(student_logits / temp, dim=1)
            task_loss = F.kl_div(student_logprob, teacher_prob, reduction='batchmean') * (temp * temp)
        else:
            task_loss = criterion(student_logits, teacher_logits.argmax(dim=1))
        total_fr += float(task_loss.detach().item())
        (float(args.fr_alpha) * task_loss / float(n_past)).backward()
    return total_fr / float(n_past), timer() - start


def train_one_batch(args, model, batch_sam, optimizer, criterion, ctx, batch_idx):
    inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
    targets = torch.LongTensor(batch_sam[:, -1]).to(args.device)
    model.train()
    optimizer.zero_grad()

    outputs, _ = forward_logits(args, model, inputs, task_num=args.n_tasks - 1, onecall=True)
    ce_loss = criterion(outputs, targets)
    loss = ce_loss
    fr_loss_value = 0.0
    fr_time = 0.0
    if int(args.streaming_fr) == 1 and int(args.use_fr) == 1:
        loss.backward()
        fr_unscaled, fr_time = functional_regularization_backward(args, model, inputs, criterion, ctx)
        fr_loss_value = float(args.fr_alpha) * fr_unscaled
        total_loss_value = loss.item() + fr_loss_value
    else:
        fr_loss, fr_time = functional_regularization_loss(args, model, inputs, criterion, ctx)
        if fr_loss is not None:
            loss = loss + float(args.fr_alpha) * fr_loss
            fr_loss_value = float(args.fr_alpha) * fr_loss.detach().item()
        loss.backward()
        total_loss_value = loss.item()

    if args.clipgrad is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clipgrad)
    optimizer.step()

    _, predicted = outputs.max(1)
    correct = predicted.eq(targets).sum().item()
    return total_loss_value, correct, targets.size(0), {
        'ce_loss': ce_loss.item(),
        'fr_loss': fr_loss_value,
        'fr_time_sec': fr_time,
    }


def main():
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    dl = data_loader.Data_Loader_Sup({
        'model_type': 'generator',
        'dir_name': args.datapath,
        'dir_name_index': args.datapath_index,
    })
    items = dl.item_dict
    targets_ = dl.target_dict
    all_samples = dl.example
    print('len(source)', len(items))
    print('len(target)', len(targets_))
    print('len(all_samples)', len(all_samples))

    shuffle_indices = np.random.permutation(np.arange(len(all_samples)))
    all_samples = all_samples[shuffle_indices]
    dev_sample_index = -1 * int(args.split_percentage * float(len(all_samples)))
    dev_sample_index_valid = int(dev_sample_index * 0.75)
    train_set = all_samples[:dev_sample_index]
    valid_set = all_samples[dev_sample_index:dev_sample_index_valid]
    test_set = all_samples[dev_sample_index_valid:]

    args.device = 'cpu' if args.gpu_num == 'cpu' else torch.device(
        'cuda:' + str(args.gpu_num) if torch.cuda.is_available() else 'cpu'
    )
    args.item_size = len(items)
    previous_sizes, task_dict, current_task_dict = task_model(args)
    args.target_sizes = _checkpoint_sizes_to_args(previous_sizes)
    args.target_sizes.append(len(targets_))

    model = get_model(args).to(args.device)
    load_state_dict_compatible(model, current_task_dict, strict=False, logger=INFO_LOG)
    apply_continual_policies(args, model)

    ctx = {'past_model': None}
    if int(args.use_fr) == 1:
        ctx['past_model'] = get_past_model(args, task_dict).to(args.device)
        INFO_LOG('[FR] frozen previous model loaded')

    optimizer = build_optimizer(args, model)
    criterion = nn.CrossEntropyLoss()
    best_perform_eval = 0.0
    best_perform_test = 0.0
    count = 0

    for epoch in range(args.epochs):
        model.train()
        apply_initial_epoch_policy(args, model, epoch)
        train_loss = 0.0
        correct = 0
        total = 0
        ce_total = 0.0
        fr_total = 0.0
        batch_num = train_set.shape[0] / args.train_batch_size
        max_train_batches = int(args.max_train_batches)
        train_start = timer()
        INFO_LOG('-------------------------------------------------------train')
        for batch_idx, batch_sam in enumerate(getBatch(train_set, args.train_batch_size)):
            loss, corr, tot, aux = train_one_batch(args, model, batch_sam, optimizer, criterion, ctx, batch_idx)
            train_loss += loss
            correct += corr
            total += tot
            ce_total += aux.get('ce_loss', 0.0)
            fr_total += aux.get('fr_loss', 0.0)
            if batch_idx % max(10, int(batch_num // 100)) == 0:
                INFO_LOG('epoch: {}\t {}/{}'.format(epoch, batch_idx, batch_num))
                print('FR | ce: %.6f | fr: %.6f' % (ce_total / (batch_idx + 1), fr_total / (batch_idx + 1)))
                print('Loss: %.4f | Acc(hit@1): %.4f%% (%d/%d)' % (
                    train_loss / (batch_idx + 1),
                    100.0 * correct / max(1, total),
                    correct,
                    total,
                ))
            if max_train_batches > 0 and batch_idx + 1 >= max_train_batches:
                INFO_LOG('[LIMIT] max_train_batches reached: {}'.format(max_train_batches))
                break

        INFO_LOG('TIME FOR EPOCH During Training (min): {:.6f}'.format((timer() - train_start) / 60.0))

        model.eval()
        list_ = [[] for _ in range(6)]
        correct = 0
        total = 0
        INFO_LOG('-------------------------------------------------------valid')
        max_eval_batches = int(args.max_eval_batches)
        with torch.no_grad():
            for eval_batch_idx, batch_sam in enumerate(getBatch(valid_set, args.val_batch_size)):
                inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
                targets = torch.LongTensor(batch_sam[:, -1]).to(args.device)
                outputs, _ = forward_logits(args, model, inputs, task_num=args.n_tasks - 1, onecall=True)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                if len(targets_) > (args.top_k + 15):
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

        if len(targets_) > (args.top_k + 15):
            val_score = sum(result_[0]) / float(len(result_[0]))
            print('epoch:%d\t mrr@5:%.4f' % (epoch, val_score))
        else:
            val_score = 100.0 * correct / max(1, total)
            print('epoch:%d\t Acc(hit@1):%.4f%% (%d/%d)' % (epoch, val_score, correct, total))

        if epoch == 0 or best_perform_eval < val_score:
            best_perform_eval = val_score
            count = 0
            if len(targets_) > (args.top_k + 15):
                best_perform_test = model_test(args, test_set, model, epoch, [[] for _ in range(6)], best_perform_test)
            else:
                best_perform_test = model_test_acc(args, test_set, model, epoch, best_perform_test)
        else:
            count += 1
        print('count', count)
        if count == 5:
            break


if __name__ == '__main__':
    main()
