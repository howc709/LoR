import argparse
import random

import numpy as np
import torch
import torch.nn as nn

import data_loader as data_loader
from engine import forward_logits, get_model
from lor_args import add_lor_args
from optim import apply_initial_epoch_policy, build_optimizer
from utils import INFO_LOG, accuracy_test, getBatch, model_test, timer


def add_args(parser):
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--gpu_num', type=str, default='0')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--val_batch_size', type=int, default=512)
    parser.add_argument('--test_batch_size', type=int, default=512)
    parser.add_argument('--datapath', type=str, default='./ColdRec/original_desen_pretrain.csv')
    parser.add_argument('--datapath_index', type=str, default='./Data/Session/index.csv')
    parser.add_argument('--savepath', type=str, default='./saved_models/task1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split_percentage', type=float, default=0.2)
    parser.add_argument('--max_train_batches', type=int, default=0)
    parser.add_argument('--max_eval_batches', type=int, default=0)
    parser.add_argument('--clipgrad', type=float, default=None)
    parser.add_argument('--n_tasks', type=int, default=1)
    parser.add_argument('--item_size', type=int, default=1)
    parser.add_argument('--target_sizes', type=int, nargs='+', default=[1])
    parser.add_argument('--embedding_size', type=int, default=256)
    parser.add_argument('--block_num', type=int, default=4)
    parser.add_argument('--dilations', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--kernel_size', type=int, default=3)
    parser.add_argument('--pad_token', type=int, default=0)
    add_lor_args(parser)


def main():
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()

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

    args.device = 'cpu' if args.gpu_num == 'cpu' else torch.device(
        'cuda:' + str(args.gpu_num) if torch.cuda.is_available() else 'cpu'
    )
    args.item_size = len(items)
    args.target_sizes = [len(items)]
    args.n_tasks = 1
    args.ibc_enable = 0

    model = get_model(args).to(args.device)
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
        batch_num = train_set.shape[0] / args.train_batch_size
        max_train_batches = int(args.max_train_batches)
        train_start = timer()
        INFO_LOG('-------------------------------------------------------train')
        for batch_idx, batch_sam in enumerate(getBatch(train_set, args.train_batch_size)):
            inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
            targets = torch.LongTensor(batch_sam[:, 1:]).reshape(-1).to(args.device)

            optimizer.zero_grad()
            outputs, _ = forward_logits(args, model, inputs, task_num=0, onecall=False)
            loss = criterion(outputs, targets)
            loss.backward()
            if args.clipgrad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clipgrad)
            optimizer.step()

            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            train_loss += loss.item()
            if batch_idx % max(10, int(batch_num // 100)) == 0:
                INFO_LOG('epoch: {}\t {}/{}'.format(epoch, batch_idx, batch_num))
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
        INFO_LOG('-------------------------------------------------------valid')
        max_eval_batches = int(args.max_eval_batches)
        with torch.no_grad():
            for eval_batch_idx, batch_sam in enumerate(getBatch(valid_set, args.val_batch_size)):
                inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
                targets = torch.LongTensor(batch_sam[:, -1]).to(args.device)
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
        val_score = sum(result_[0]) / float(len(result_[0]))
        print('epoch:%d\t mrr@5:%.4f' % (epoch, val_score))
        if epoch == 0 or best_perform_eval < val_score:
            best_perform_eval = val_score
            count = 0
            best_perform_test = model_test(args, test_set, model, epoch, [[] for _ in range(6)], best_perform_test)
        else:
            count += 1
        print('count', count)
        if count == 5:
            break


if __name__ == '__main__':
    main()
