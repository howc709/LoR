import argparse
import random

import numpy as np
import torch

import data_loader as data_loader
from engine import get_model, load_state_dict_compatible
from lor_args import add_lor_args
from utils import inference_model, model_test, model_test_acc


def _checkpoint_sizes_to_args(sizes):
    return [int(size) - 1 for size in sizes]


def add_args(parser):
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--gpu_num', type=str, default='0')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--test_batch_size', type=int, default=1024)
    parser.add_argument('--datapath', type=str, default='./ColdRec/original_desen_pretrain.csv')
    parser.add_argument('--datapath_index', type=str, default='./Data/Session/index.csv')
    parser.add_argument('--savepath', type=str, default='./saved_models/inference_task1')
    parser.add_argument('--paths', type=str, default='./saved_models/task6.t7')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split_percentage', type=float, default=0.2)
    parser.add_argument('--max_eval_batches', type=int, default=0)
    parser.add_argument('--inference_task', type=int, default=1)
    parser.add_argument('--save_inference_checkpoint', type=int, default=0)
    parser.add_argument('--n_tasks', type=int, default=6)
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

    if args.inference_task != 1:
        dl = data_loader.Data_Loader_Sup({
            'model_type': 'generator',
            'dir_name': args.datapath,
            'dir_name_index': args.datapath_index,
        })
        all_samples = dl.example
        items = dl.item_dict
        targets_len = len(dl.target_dict)
        print('len(source)', len(items))
        print('len(target)', targets_len)
        print('len(all_samples)', len(all_samples))
    else:
        dl = data_loader.Data_Loader({
            'model_type': 'generator',
            'dir_name': args.datapath,
            'dir_name_index': args.datapath_index,
        })
        all_samples = dl.item
        items = dl.item_dict
        targets_len = len(items)
        print('len(source)', len(items))

    shuffle_indices = np.random.permutation(np.arange(len(all_samples)))
    all_samples = all_samples[shuffle_indices]
    dev_sample_index = -1 * int(args.split_percentage * float(len(all_samples)))
    dev_sample_index_valid = int(dev_sample_index * 0.75)
    test_set = all_samples[dev_sample_index_valid:]

    args.device = 'cpu' if args.gpu_num == 'cpu' else torch.device(
        'cuda:' + str(args.gpu_num) if torch.cuda.is_available() else 'cpu'
    )
    args.item_size = len(items)
    target_sizes, task_dict = inference_model(args)
    args.target_sizes = _checkpoint_sizes_to_args(target_sizes)

    model = get_model(args).to(args.device)
    load_state_dict_compatible(model, task_dict, strict=False, logger=print)
    for _, param in model.named_parameters():
        param.requires_grad = False
    model.eval()

    args.n_tasks = args.inference_task
    best_seed = 0 if int(args.save_inference_checkpoint) == 1 else float('inf')
    if targets_len > (args.top_k + 15):
        model_test(args, test_set, model, 0, [[] for _ in range(6)], best_seed)
    else:
        model_test_acc(args, test_set, model, 0, best_seed)


if __name__ == '__main__':
    main()
