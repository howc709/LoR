import copy
import math
import time

import numpy as np
import torch

from engine import forward_logits


def timer():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _head_weight_key(model_dict, task_id):
    key = 'task_classifier.{}.weight'.format(task_id)
    return key if key in model_dict else None


def build_checkpoint_state(model, metrics):
    state = {'net': model.state_dict()}
    state.update(metrics)
    if hasattr(model, 'export_extra_state'):
        state.update(model.export_extra_state())
    return state


def task_model(args):
    payload = torch.load(args.paths, map_location=torch.device(args.device))
    model_dict = payload['net']
    current_model_dict = copy.deepcopy(model_dict)
    target_size = []
    for task_id in range(args.n_tasks - 1):
        key = _head_weight_key(model_dict, task_id)
        if key is None:
            raise KeyError('Cannot find head weight for task {} in checkpoint'.format(task_id))
        target_size.append(int(model_dict[key].shape[0]))
    return [target_size, model_dict, current_model_dict]


def inference_model(args):
    payload = torch.load(args.paths, map_location=torch.device(args.device))
    model_dict = payload['net']
    target_size = []
    for task_id in range(args.n_tasks):
        key = _head_weight_key(model_dict, task_id)
        if key is None:
            raise KeyError('Cannot find head weight for task {} in checkpoint'.format(task_id))
        target_size.append(int(model_dict[key].shape[0]))
    return [target_size, model_dict]


def getBatch(data, batch_size):
    shuffle_indices = np.random.permutation(np.arange(len(data)))
    data = data[shuffle_indices]
    start_idx = 0
    end_idx = batch_size
    while end_idx < len(data):
        batch = data[start_idx:end_idx]
        start_idx = end_idx
        end_idx += batch_size
        yield batch


def INFO_LOG(info):
    print("[%s]%s" % (time.strftime("%Y-%m-%d %X", time.localtime()), info))


def should_write_checkpoint(args, is_best):
    if int(getattr(args, 'save_inference_checkpoint', 1)) == 0:
        return False
    return bool(is_best)


def accuracy_test(pred_items_5, pred_items_20, target, list_):
    curr_preds_5, rec_preds_5, ndcg_preds_5, curr_preds_20, rec_preds_20, ndcg_preds_20 = list_
    for batch_idx in range(pred_items_5.shape[0]):
        true_item = target[batch_idx]
        predictmap_5 = {item: idx for idx, item in enumerate(pred_items_5[batch_idx])}
        predictmap_20 = {item: idx for idx, item in enumerate(pred_items_20[batch_idx])}

        rank_5 = predictmap_5.get(true_item)
        if rank_5 is None:
            curr_preds_5.append(0.0)
            rec_preds_5.append(0.0)
            ndcg_preds_5.append(0.0)
        else:
            curr_preds_5.append(1.0 / (rank_5 + 1))
            rec_preds_5.append(1.0)
            ndcg_preds_5.append(1.0 / math.log(rank_5 + 2, 2))

        rank_20 = predictmap_20.get(true_item)
        if rank_20 is None:
            curr_preds_20.append(0.0)
            rec_preds_20.append(0.0)
            ndcg_preds_20.append(0.0)
        else:
            curr_preds_20.append(1.0 / (rank_20 + 1))
            rec_preds_20.append(1.0)
            ndcg_preds_20.append(1.0 / math.log(rank_20 + 2, 2))
    return [curr_preds_5, rec_preds_5, ndcg_preds_5, curr_preds_20, rec_preds_20, ndcg_preds_20]


def model_test(args, test_set, model, epoch, list_, best_perform_test):
    model.eval()
    metrics_buffer = [[] for _ in range(6)]
    correct = 0
    total = 0
    test_batch_size = args.test_batch_size
    batch_num = test_set.shape[0] / test_batch_size
    INFO_LOG("-------------------------------------------------------test")
    with torch.no_grad():
        max_eval_batches = int(getattr(args, 'max_eval_batches', 0) or 0)
        for batch_idx, batch_sam in enumerate(getBatch(test_set, test_batch_size)):
            inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
            target = torch.LongTensor(batch_sam[:, -1]).to(args.device)

            outputs, _ = forward_logits(args, model, inputs, task_num=args.n_tasks - 1, onecall=True)
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            _, sort_idx_20 = torch.topk(outputs, k=args.top_k + 15, sorted=True)
            _, sort_idx_5 = torch.topk(outputs, k=args.top_k, sorted=True)
            list_ = accuracy_test(
                sort_idx_5.data.cpu().numpy(),
                sort_idx_20.data.cpu().numpy(),
                target.data.cpu().numpy(),
                metrics_buffer,
            )
            if max_eval_batches > 0 and batch_idx + 1 >= max_eval_batches:
                INFO_LOG('[LIMIT] max_eval_batches reached: {}'.format(max_eval_batches))
                break

    mrr_5 = sum(list_[0]) / float(len(list_[0]))
    acc = 100.0 * correct / total
    is_best = epoch == 0 or best_perform_test < mrr_5
    if is_best:
        best_perform_test = mrr_5
    if should_write_checkpoint(args, is_best):
        torch.save(build_checkpoint_state(model, {'mrr@5': mrr_5, 'acc(hit@1)': acc}), '%s.t7' % args.savepath)

    print('epoch:%d\t mrr@5:%.4f\t best:%.4f' % (epoch, mrr_5, best_perform_test))
    INFO_LOG("epoch: {}\t total_epoch:{}\t total_batches:{}".format(epoch, args.epochs, batch_num))
    INFO_LOG("Accuracy mrr_5: {}".format(sum(list_[0]) / float(len(list_[0]))))
    INFO_LOG("Accuracy mrr_20: {}".format(sum(list_[3]) / float(len(list_[3]))))
    INFO_LOG("Accuracy hit_5: {}".format(sum(list_[1]) / float(len(list_[1]))))
    INFO_LOG("Accuracy hit_20: {}".format(sum(list_[4]) / float(len(list_[4]))))
    INFO_LOG("Accuracy ndcg_5: {}".format(sum(list_[2]) / float(len(list_[2]))))
    INFO_LOG("Accuracy ndcg_20: {}".format(sum(list_[5]) / float(len(list_[5]))))

    with open('%s.txt' % args.savepath, 'a') as f:
        f.write("epoch: {}\t total_epoch:{}\t total_batches:{}\n".format(epoch, args.epochs, batch_num))
        f.write("Accuracy mrr_5: {}\n".format(sum(list_[0]) / float(len(list_[0]))))
        f.write("Accuracy mrr_20: {}\n".format(sum(list_[3]) / float(len(list_[3]))))
        f.write("Accuracy hit_5: {}\n".format(sum(list_[1]) / float(len(list_[1]))))
        f.write("Accuracy hit_20: {}\n".format(sum(list_[4]) / float(len(list_[4]))))
        f.write("Accuracy ndcg_5: {}\n".format(sum(list_[2]) / float(len(list_[2]))))
        f.write("Accuracy ndcg_20: {}\n".format(sum(list_[5]) / float(len(list_[5]))))
    return best_perform_test


def model_test_acc(args, test_set, model, epoch, best_perform_test):
    model.eval()
    correct = 0
    total = 0
    test_batch_size = args.test_batch_size
    batch_num = test_set.shape[0] / test_batch_size
    INFO_LOG("-------------------------------------------------------test")
    with torch.no_grad():
        max_eval_batches = int(getattr(args, 'max_eval_batches', 0) or 0)
        for batch_idx, batch_sam in enumerate(getBatch(test_set, test_batch_size)):
            inputs = torch.LongTensor(batch_sam[:, :-1]).to(args.device)
            target = torch.LongTensor(batch_sam[:, -1]).to(args.device)
            outputs, _ = forward_logits(args, model, inputs, task_num=args.n_tasks - 1, onecall=True)
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            if max_eval_batches > 0 and batch_idx + 1 >= max_eval_batches:
                INFO_LOG('[LIMIT] max_eval_batches reached: {}'.format(max_eval_batches))
                break

    acc = 100.0 * correct / total
    is_best = epoch == 0 or best_perform_test < acc
    if is_best:
        best_perform_test = acc
    if should_write_checkpoint(args, is_best):
        torch.save(build_checkpoint_state(model, {'acc(hit@1)': acc}), '%s.t7' % args.savepath)

    print('epoch:%d\t Acc(hit@1):%.4f%%\t best:%.4f' % (epoch, acc, best_perform_test))
    INFO_LOG("epoch: {}\t total_epoch:{}\t total_batches:{}".format(epoch, args.epochs, batch_num))
    with open('%s.txt' % args.savepath, 'a') as f:
        f.write("epoch: {}\t total_epoch:{}\t total_batches:{}\n".format(epoch, args.epochs, batch_num))
        f.write('Acc(hit@1):%.4f\t best:%.4f\n' % (acc, best_perform_test))
    return best_perform_test

