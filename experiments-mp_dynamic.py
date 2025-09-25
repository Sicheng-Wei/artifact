import numpy as np
import json
import torch
import torch.optim as optim
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.autograd import Variable
import torch.utils.data as data
import argparse
import logging
import os
import copy
from math import *
import random

import datetime
import tenMpCKKS as tenCKKS
# import tenCKKS
# from torch.utils.tensorboard import SummaryWriter

from model import *
from utils import *
from vggmodel import *
from resnetcifar import *
from models.resnet import resnet18
import gc
#
#
# def multi_byzantine_robust(distances, n, f, m, method):
#     distances[n - 1] = {}
#     for i in range(n - 1):
#         for j in range(i + 1, n):
#             distances[j][i] = distances[i][j]
#
#     scores = [0 for i in range(n)]
#     for i in range(n):
#         scores[i] = 0.
#         for j in range(n):
#             if i != j:
#                 scores[i] += distances[i][j]
#
#     scores = [(i, scores[i]) for i in range(n)]
#     sorted_scores = sorted(scores, key=lambda x: x[1])
#     if method == 'cosine':  # krum
#         return list(map(lambda x: x[0], sorted_scores))[f:]
#     if method == 'euclidean':
#         return list(map(lambda x: x[0], sorted_scores))[:m]
#
#
# def byzantine_protect(top_m_indices, key, d_list, method):
#     distances = {}
#     temp_test_all = []
#     temp_test_all2 = []
#
#     logger.info('======================================= INTO Byz Protect')
#     for i in range(len(selected)):
#         print(i)
#         temp_test_all.append(tenCKKS.ckks_tnsr_layer(d_list[i][key]))
#
#         ######################for cosine
#     if method == 'cosine':
#
#         ###calculate the ciphertext1^2   ciphertext2^2
#         for i in range(len(selected)):
#             temp_test = tenCKKS.ckks_elementwise_mult(temp_test_all[i][0],
#                                                       temp_test_all[i][0],
#                                                       temp_test_all[i][1][-1])
#
#             temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
#             temp_test = temp_test.reshape(-1)
#             temp_test = temp_test.norm()
#             print(temp_test)
#             temp_test_all2.append(temp_test)
#
#         ###calculate the ciphertext1*ciphertext2
#         for i in range(len(selected)):
#             distances[i] = {}
#             print("====" + str(i))
#             for j in range(i + 1, len(selected)):
#                 print("====" + str(j))
#                 distances[i][j] = -1.
#
#                 temp_test = tenCKKS.ckks_elementwise_mult(temp_test_all[i][0],
#                                                           temp_test_all[j][0],
#                                                           temp_test_all[i][1][-1])
#
#                 temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
#                 temp_test = temp_test.reshape(-1)
#                 temp_test = temp_test.norm() ** 2
#
#                 # temp_test=torch.sum(temp_test)####comments remove =0.99999
#
#                 print(temp_test)
#                 distance_temp = temp_test / (temp_test_all2[i] * temp_test_all2[j])
#                 if distance_temp > distances[i][j]:
#                     distances[i][j] = distance_temp
#                 if distance_temp >= 1.:  # cannot bigger than 1
#                     distances[i][j] = 0.9999
#         print(distances)
#         top_m_indices = multi_byzantine_robust(distances, len(selected), byznum, len(selected) - byznum, method)
#         print(top_m_indices)
#
#         #####################for cosine
#
#         ######################for distance
#
#     if method == 'euclidean':
#
#         for i in range(len(selected)):
#             distances[i] = {}
#             print("====" + str(i))
#             for j in range(i + 1, len(selected)):
#                 print("====" + str(j))
#                 distances[i][j] = 0.
#
#                 temp_test = tenCKKS.ckks_layer_sub(temp_test_all[i][0],
#                                                    temp_test_all[j][0],
#                                                    temp_test_all[i][1][-1])
#
#                 temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
#                 temp_test = temp_test.reshape(-1)
#                 temp_test = temp_test.norm() ** 2
#                 print(temp_test)
#                 if temp_test > distances[i][j]:
#                     distances[i][j] = temp_test
#
#         print(distances)
#
#         top_m_indices = multi_byzantine_robust(distances, len(selected), byznum, len(selected) - byznum, method)
#         print(top_m_indices)
#
#         ######################for distance
#     gc.collect()
#     return top_m_indices
#

def multi_byzantine_robust(distances, n, f, m, method):
    distances[n - 1] = {}
    for i in range(n - 1):
        for j in range(i + 1, n):
            distances[j][i] = distances[i][j]

    scores = [0 for i in range(n)]
    for i in range(n):
        scores[i] = 0.
        for j in range(n):
            if i != j:
                scores[i] += distances[i][j]

    scores = [(i, scores[i]) for i in range(n)]
    sorted_scores = sorted(scores, key=lambda x: x[1])
    if method == 'cosine':  # krum
        return list(map(lambda x: x[0], sorted_scores))[f:]
    if method == 'euclidean':
        return list(map(lambda x: x[0], sorted_scores))[:m]


def byzantine_protect(top_m_indices, key, d_list, method):
    distances = {}
    temp_test_all = []
    temp_test_all2 = []

    for i in range(len(selected)):
        print(i)
        print(d_list[i][key].shape)
        temp_test_all.append(tenCKKS.ckks_tnsr_layer(d_list[i][key]))

        ######################for cosine
    if method == 'cosine':

        ###calculate the ciphertext1^2   ciphertext2^2
        for i in range(len(selected)):
            print(i)
            temp_test = tenCKKS.ckks_elementwise_mult(temp_test_all[i][0],
                                                      temp_test_all[i][0],
                                                      temp_test_all[i][1][-1])

            temp_test = tenCKKS.ckks_layer_sum(temp_test, temp_test_all[i][1][-1])

            temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
            temp_test = temp_test.reshape(-1)
            temp_test = temp_test.sum() / temp_test.shape[0]
            # print(temp_test.shape)
            # temp_test = temp_test.norm()
            temp_test=torch.sqrt(temp_test)
            print(temp_test)
            temp_test_all2.append(temp_test)

        ###calculate the ciphertext1*ciphertext2
        for i in range(len(selected)):
            distances[i] = {}
            print("====" + str(i))
            for j in range(i + 1, len(selected)):
                print("====" + str(j))
                distances[i][j] = -1.

                temp_test = tenCKKS.ckks_elementwise_mult(temp_test_all[i][0],
                                                          temp_test_all[j][0],
                                                          temp_test_all[i][1][-1])

                # temp_test = tenCKKS.ckks_elementwise_mult(temp_test,
                #                                           temp_test,
                #                                           temp_test_all[i][1][-1])

                temp_test = tenCKKS.ckks_layer_sum(temp_test, temp_test_all[i][1][-1])

                temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
                temp_test = temp_test.reshape(-1)
                # print(temp_test)
                # print(temp_test.shape)
                # print(type(temp_test))
                # temp_test = temp_test.norm() ** 2
                temp_test = temp_test.sum()/temp_test.shape[0]
                # temp_test=torch.sum(temp_test)####comments remove =0.99999

                print(temp_test)
                # temp_test = temp_test * temp_test
                distance_temp = temp_test / (temp_test_all2[i] * temp_test_all2[j])
                if distance_temp > distances[i][j]:
                    distances[i][j] = distance_temp
                if distance_temp >= 1.:  # cannot bigger than 1
                    distances[i][j] = 0.9999
        print(distances)
        top_m_indices = multi_byzantine_robust(distances, len(selected), byznum, len(selected) - byznum, method)
        print(top_m_indices)

        #####################for cosine

        ######################for distance

    if method == 'euclidean':

        for i in range(len(selected)):
            distances[i] = {}
            print("====" + str(i))
            for j in range(i + 1, len(selected)):
                print("====" + str(j))
                distances[i][j] = 0.

                temp_test = tenCKKS.ckks_layer_sub(temp_test_all[i][0],
                                                   temp_test_all[j][0],
                                                   temp_test_all[i][1][-1])

                temp_test = tenCKKS.ckks_tndec_layer([temp_test, temp_test_all[i][1]])
                temp_test = temp_test.reshape(-1)
                temp_test = temp_test.norm() ** 2
                print(temp_test)
                if temp_test > distances[i][j]:
                    distances[i][j] = temp_test

        print(distances)

        top_m_indices = multi_byzantine_robust(distances, len(selected), byznum, len(selected) - byznum, method)
        print(top_m_indices)

        ######################for distance
    gc.collect()
    return top_m_indices
# def move_to_cpu(ordered_dict):
#     from collections import OrderedDict
#     cpu_dict = OrderedDict()
#     for k, v in ordered_dict.items():
#         if isinstance(v, torch.Tensor):
#             cpu_dict[k] = v.cpu()
#         else:
#             cpu_dict[k] = v  # 处理非Tensor对象
#     return cpu_dict

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='mlp', help='neural network used in training')
    parser.add_argument('--dataset', type=str, default='mnist', help='dataset used for training')
    parser.add_argument('--net_config', type=lambda x: list(map(int, x.split(', '))))
    parser.add_argument('--partition', type=str, default='homo', help='the data partitioning strategy')
    parser.add_argument('--batch-size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate (default: 0.01)')
    parser.add_argument('--epochs', type=int, default=5, help='number of local epochs')
    parser.add_argument('--n_parties', type=int, default=2, help='number of workers in a distributed cluster')
    parser.add_argument('--alg', type=str, default='fedavg',
                        help='fl algorithms: fedavg/fedprox/scaffold/fednova/moon')
    parser.add_argument('--use_projection_head', type=bool, default=False,
                        help='whether add an additional header to model or not (see MOON)')
    parser.add_argument('--out_dim', type=int, default=256, help='the output dimension for the projection layer')
    parser.add_argument('--loss', type=str, default='contrastive', help='for moon')
    parser.add_argument('--temperature', type=float, default=0.5, help='the temperature parameter for contrastive loss')
    parser.add_argument('--comm_round', type=int, default=50, help='number of maximum communication roun')
    parser.add_argument('--is_same_initial', type=int, default=1,
                        help='Whether initial all the models with the same parameters in fedavg')
    parser.add_argument('--init_seed', type=int, default=0, help="Random seed")
    parser.add_argument('--dropout_p', type=float, required=False, default=0.0, help="Dropout probability. Default=0.0")
    parser.add_argument('--datadir', type=str, required=False, default="./data/", help="Data directory")
    parser.add_argument('--reg', type=float, default=1e-5, help="L2 regularization strength")
    parser.add_argument('--logdir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--modeldir', type=str, required=False, default="./models/", help='Model directory path')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='The parameter for the dirichlet distribution for data partitioning')
    parser.add_argument('--device', type=str, default='cuda:0', help='The device to run the program')
    parser.add_argument('--log_file_name', type=str, default=None, help='The log file name')
    parser.add_argument('--optimizer', type=str, default='sgd', help='the optimizer')
    parser.add_argument('--mu', type=float, default=0.001, help='the mu parameter for fedprox')
    parser.add_argument('--noise', type=float, default=0, help='how much noise we add to some party')
    parser.add_argument('--noise_type', type=str, default='level',
                        help='Different level of noise or different space of noise')
    parser.add_argument('--rho', type=float, default=0, help='Parameter controlling the momentum SGD')
    parser.add_argument('--sample', type=float, default=1, help='Sample ratio for each communication round')
    parser.add_argument('--byznum', type=int, default=0, help='choose how many byz nodes the system have')
    parser.add_argument('--protectmethod', type=str, default='mean', help='choose which method to do the byz defend')
    parser.add_argument('--byzmethod', type=str, default='null', help='choose which method to do the byz attack')
    args = parser.parse_args()
    return args


def init_nets(net_configs, dropout_p, n_parties, args):
    nets = {net_i: None for net_i in range(n_parties)}

    if args.dataset in {'mnist', 'cifar10', 'svhn', 'fmnist'}:
        n_classes = 10
    elif args.dataset == 'celeba':
        n_classes = 2
    elif args.dataset == 'cifar100':
        n_classes = 100
    elif args.dataset == 'tinyimagenet':
        n_classes = 200
    elif args.dataset == 'femnist':
        n_classes = 62
    elif args.dataset == 'emnist':
        n_classes = 37  ##letters 47
    elif args.dataset in {'a9a', 'covtype', 'rcv1', 'SUSY'}:
        n_classes = 2
    if args.use_projection_head:
        add = ""
        if "mnist" in args.dataset and args.model == "simple-cnn":
            add = "-mnist"
        for net_i in range(n_parties):
            net = ModelFedCon(args.model + add, args.out_dim, n_classes, net_configs)
            nets[net_i] = net
    else:
        if args.alg == 'moon':
            add = ""
            if "mnist" in args.dataset and args.model == "simple-cnn":
                add = "-mnist"
            for net_i in range(n_parties):
                net = ModelFedCon_noheader(args.model + add, args.out_dim, n_classes, net_configs)
                nets[net_i] = net
        else:
            for net_i in range(n_parties):
                if args.dataset == "generated":
                    net = PerceptronModel()
                elif args.model == "mlp":
                    if args.dataset == 'covtype':
                        input_size = 54
                        output_size = 2
                        hidden_sizes = [32, 16, 8]
                    elif args.dataset == 'a9a':
                        input_size = 123
                        output_size = 2
                        hidden_sizes = [32, 16, 8]
                    elif args.dataset == 'rcv1':
                        input_size = 47236
                        output_size = 2
                        hidden_sizes = [32, 16, 8]
                    elif args.dataset == 'SUSY':
                        input_size = 18
                        output_size = 2
                        hidden_sizes = [16, 8]
                    net = FcNet(input_size, hidden_sizes, output_size, dropout_p)
                elif args.model == "vgg":
                    net = vgg11()
                elif args.model == "simple-cnn":
                    if args.dataset in ("cifar10", "cinic10", "svhn"):
                        net = SimpleCNN(input_dim=(16 * 5 * 5), hidden_dims=[120, 84], output_dim=10)
                    elif args.dataset in ("mnist", 'femnist', 'fmnist'):
                        net = SimpleCNNMNIST(input_dim=(16 * 4 * 4), hidden_dims=[120, 84], output_dim=10)
                    elif args.dataset in ('emnist'):
                        net = SimpleCNNMNIST(input_dim=(16 * 4 * 4), hidden_dims=[120, 84], output_dim=37)  ##letters 37
                    elif args.dataset == 'celeba':
                        net = SimpleCNN(input_dim=(16 * 5 * 5), hidden_dims=[120, 84], output_dim=2)
                elif args.model == "vgg-9":
                    if args.dataset in ("mnist", 'femnist', 'fmnist'):
                        net = ModerateCNNMNIST()
                    elif args.dataset in ("cifar10", "cinic10", "svhn"):
                        net = ModerateCNN()
                    elif args.dataset == 'celeba':
                        net = ModerateCNN(output_dim=2)
                elif args.model == "resnet":
                    net = ResNet50_cifar10()
                elif args.model == "vgg16":
                    net = vgg16()
                elif args.model == "resnet18":
                    net = resnet18(num_classes=n_classes)
                    # net = ResNet18_cifar10()
                else:
                    print("not supported yet")
                    exit(1)
                nets[net_i] = net

    model_meta_data = []
    layer_type = []
    for (k, v) in nets[0].state_dict().items():
        model_meta_data.append(v.shape)
        layer_type.append(k)
    return nets, model_meta_data, layer_type


def train_net(net_id, net, train_dataloader, test_dataloader, epochs, lr, args_optimizer, device="cpu",
              byzmethod='null', selected=10):
    logger.info('Training network %s' % str(net_id))

    # train_acc = compute_accuracy(net, train_dataloader, device=device)
    # test_acc, conf_matrix = compute_accuracy(net, test_dataloader, get_confusion_matrix=True, device=device)
    #
    # logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
    # logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

    if args_optimizer == 'adam':
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, weight_decay=args.reg)
    elif args_optimizer == 'amsgrad':
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, weight_decay=args.reg,
                               amsgrad=True)
    elif args_optimizer == 'sgd':
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, momentum=args.rho,
                              weight_decay=args.reg)
    criterion = nn.CrossEntropyLoss().to(device)

    cnt = 0
    if type(train_dataloader) == type([1]):
        pass
    else:
        train_dataloader = [train_dataloader]

    # writer = SummaryWriter()

    for epoch in range(epochs):
        epoch_loss_collector = []
        for tmp in train_dataloader:
            for batch_idx, (x, target) in enumerate(tmp):
                x, target = x.to(device), target.to(device)
                if byzmethod == 'LabelFlipping' and net_id >= selected - byznum:
                    if np.random.random()>=0.5:
                        target = n_classes - 1 - target  #####9 is the number of classes-1
                optimizer.zero_grad()
                x.requires_grad = True
                target.requires_grad = False
                target = target.long()

                out = net(x)
                loss = criterion(out, target)

                loss.backward()
                if byzmethod == 'SignFlipping' and net_id >= selected - byznum:
                    for param in net.parameters():
                        if param.grad is not None:
                            param.grad = -param.grad

                optimizer.step()

                cnt += 1
                epoch_loss_collector.append(loss.item())

        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        logger.info('Epoch: %d Loss: %f' % (epoch, epoch_loss))

    train_acc = compute_accuracy(net, train_dataloader, device=device)
    test_acc, conf_matrix = compute_accuracy(net, test_dataloader, get_confusion_matrix=True, device=device)

    logger.info('>> Training accuracy: %f' % train_acc)
    logger.info('>> Test accuracy: %f' % test_acc)

    net.to('cpu')
    logger.info(' ** Training complete **')
    return train_acc, test_acc


def train_net_fednova(net_id, net, global_model, train_dataloader, test_dataloader, epochs, lr, args_optimizer,
                      device="cpu", byzmethod='null', selected=10):
    logger.info('Training network %s' % str(net_id))

    # train_acc = compute_accuracy(net, train_dataloader, device=device)
    # test_acc, conf_matrix = compute_accuracy(net, test_dataloader, get_confusion_matrix=True, device=device)
    #
    # logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
    # logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

    optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, momentum=args.rho,
                          weight_decay=args.reg)
    criterion = nn.CrossEntropyLoss().to(device)

    if type(train_dataloader) == type([1]):
        pass
    else:
        train_dataloader = [train_dataloader]

    tau = 0

    for epoch in range(epochs):
        epoch_loss_collector = []
        for tmp in train_dataloader:
            for batch_idx, (x, target) in enumerate(tmp):
                x, target = x.to(device), target.to(device)
                if byzmethod == 'LabelFlipping' and net_id >= selected - byznum:
                    target = n_classes - 1 - target  #####9 is the number of classes-1
                optimizer.zero_grad()
                x.requires_grad = True
                target.requires_grad = False
                target = target.long()

                out = net(x)
                loss = criterion(out, target)

                loss.backward()
                if byzmethod == 'SignFlipping' and net_id >= selected - byznum:
                    for param in net.parameters():
                        if param.grad is not None:
                            param.grad = -param.grad
                optimizer.step()

                tau = tau + 1

                epoch_loss_collector.append(loss.item())

        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        logger.info('Epoch: %d Loss: %f' % (epoch, epoch_loss))

    global_model.to(device)
    a_i = (tau - args.rho * (1 - pow(args.rho, tau)) / (1 - args.rho)) / (1 - args.rho)
    global_model.to(device)
    global_model_para = global_model.state_dict()
    net_para = net.state_dict()
    norm_grad = copy.deepcopy(global_model.state_dict())
    for key in norm_grad:
        # norm_grad[key] = (global_model_para[key] - net_para[key]) / a_i
        norm_grad[key] = torch.true_divide(global_model_para[key] - net_para[key], a_i)
    train_acc = compute_accuracy(net, train_dataloader, device=device)
    test_acc, conf_matrix = compute_accuracy(net, test_dataloader, get_confusion_matrix=True, device=device)

    logger.info('>> Training accuracy: %f' % train_acc)
    logger.info('>> Test accuracy: %f' % test_acc)

    net.to('cpu')
    logger.info(' ** Training complete **')
    return train_acc, test_acc, a_i, norm_grad


def view_image(train_dataloader):
    for (x, target) in train_dataloader:
        np.save("img.npy", x)
        print(x.shape)
        exit(0)


def local_train_net(nets, selected, args, net_dataidx_map, test_dl=None, device="cpu"):
    avg_acc = 0.0

    for net_id, net in nets.items():
        if net_id not in selected:
            continue
        dataidxs = net_dataidx_map[net_id]

        logger.info("Training network %s. n_training: %d" % (str(net_id), len(dataidxs)))
        # move the model to cuda device:
        net.to(device)

        noise_level = args.noise
        if net_id == args.n_parties - 1:
            noise_level = 0

        if args.noise_type == 'space':
            train_dl_local, test_dl_local, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32,
                                                                 dataidxs, noise_level, net_id, args.n_parties - 1)
        else:
            noise_level = args.noise / (args.n_parties - 1) * net_id
            if args.byzmethod == 'Noise' and net_id < args.n_parties - byznum:
                noise_level = 0
            train_dl_local, test_dl_local, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32,
                                                                 dataidxs, noise_level)
        train_dl_global, test_dl_global, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32)
        n_epoch = args.epochs

        trainacc, testacc = train_net(net_id, net, train_dl_local, test_dl, n_epoch, args.lr, args.optimizer,
                                      device=device, byzmethod=args.byzmethod, selected=args.n_parties)
        logger.info("net %d final test acc %f" % (net_id, testacc))
        avg_acc += testacc
        # saving the trained models here
        # save_model(net, net_id, args)
        # else:
        #     load_model(net, net_id, device=device)
    avg_acc /= len(selected)
    if args.alg == 'local_training':
        logger.info("avg test acc %f" % avg_acc)

    nets_list = list(nets.values())
    return nets_list


def local_train_net_fednova(nets, selected, global_model, args, net_dataidx_map, test_dl=None, device="cpu"):
    avg_acc = 0.0

    a_list = []
    d_list = []
    n_list = []
    global_model.to(device)
    for net_id, net in nets.items():
        if net_id not in selected:
            continue
        dataidxs = net_dataidx_map[net_id]

        logger.info("Training network %s. n_training: %d" % (str(net_id), len(dataidxs)))
        # move the model to cuda device:
        net.to(device)

        noise_level = args.noise
        if net_id == args.n_parties - 1:
            noise_level = 0

        if args.byzmethod == 'Noise' and net_id < args.n_parties - byznum:
            noise_level = 0

        if args.noise_type == 'space':
            train_dl_local, test_dl_local, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32,
                                                                 dataidxs, noise_level, net_id, args.n_parties - 1)
        else:
            noise_level = args.noise / (args.n_parties - 1) * net_id
            if args.byzmethod == 'Noise' and net_id < args.n_parties - byznum:
                noise_level = 0
            train_dl_local, test_dl_local, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32,
                                                                 dataidxs, noise_level)
        train_dl_global, test_dl_global, _, _ = get_dataloader(args.dataset, args.datadir, args.batch_size, 32)
        n_epoch = args.epochs

        trainacc, testacc, a_i, d_i = train_net_fednova(net_id, net, global_model, train_dl_local, test_dl, n_epoch,
                                                        args.lr, args.optimizer, device=device,
                                                        byzmethod=args.byzmethod, selected=args.n_parties)

        a_list.append(a_i)
        d_list.append(d_i)
        n_i = len(train_dl_local.dataset)
        n_list.append(n_i)
        logger.info("net %d final test acc %f" % (net_id, testacc))
        avg_acc += testacc

    avg_acc /= len(selected)
    if args.alg == 'local_training':
        logger.info("avg test acc %f" % avg_acc)

    nets_list = list(nets.values())
    return nets_list, a_list, d_list, n_list


def get_partition_dict(dataset, partition, n_parties, init_seed=0, datadir='./data', logdir='./logs', beta=0.5):
    seed = init_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    X_train, y_train, X_test, y_test, net_dataidx_map, traindata_cls_counts = partition_data(
        dataset, datadir, logdir, partition, n_parties, beta=beta)

    return net_dataidx_map


if __name__ == '__main__':
    args = get_args()
    byznum = args.byznum
    tenCKKS.party_num = args.n_parties
    top_m_indices = None


    if args.protectmethod == "mean" or byznum == 0:
        top_m_indices = [i for i in range(args.n_parties)]
    mkdirs(args.logdir)
    mkdirs(args.modeldir)
    device = torch.device(args.device)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    if args.log_file_name is None:
        args.log_file_name = 'experiment_log-%s' % (datetime.datetime.now().strftime("%Y-%m-%d-%H:%M-%S"))
    log_path = args.log_file_name + '.log'
    logging.basicConfig(
        filename=os.path.join(args.logdir, log_path),
        # filename='/home/qinbin/test.log',
        format='%(asctime)s %(levelname)-8s %(message)s',
        datefmt='%m-%d %H:%M', level=logging.DEBUG, filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.info(args)
    logger.info(device)

    seed = args.init_seed
    logger.info("#" * 100)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    logger.info("Partitioning data")

    X_train, y_train, X_test, y_test, net_dataidx_map, traindata_cls_counts = partition_data(
        args.dataset, args.datadir, args.logdir, args.partition, args.n_parties, beta=args.beta)

    n_classes = len(np.unique(y_train))
    if args.dataset == 'emnist':
        n_classes = 37

    train_dl_global, test_dl_global, train_ds_global, test_ds_global = get_dataloader(args.dataset,
                                                                                      args.datadir,
                                                                                      args.batch_size,
                                                                                      32)

    print("len train_dl_global:", len(train_ds_global))

    data_size = len(test_ds_global)

    # test_dl = data.DataLoader(dataset=test_ds_global, batch_size=32, shuffle=False)

    train_all_in_list = []
    test_all_in_list = []
    if args.noise > 0:
        for party_id in range(args.n_parties):
            dataidxs = net_dataidx_map[party_id]

            noise_level = args.noise
            if party_id == args.n_parties - 1:
                noise_level = 0

            if args.noise_type == 'space':
                train_dl_local, test_dl_local, train_ds_local, test_ds_local = get_dataloader(args.dataset,
                                                                                              args.datadir,
                                                                                              args.batch_size, 32,
                                                                                              dataidxs, noise_level,
                                                                                              party_id,
                                                                                              args.n_parties - 1)
            else:
                noise_level = args.noise / (args.n_parties - 1) * party_id
                train_dl_local, test_dl_local, train_ds_local, test_ds_local = get_dataloader(args.dataset,
                                                                                              args.datadir,
                                                                                              args.batch_size, 32,
                                                                                              dataidxs, noise_level)
            train_all_in_list.append(train_ds_local)
            test_all_in_list.append(test_ds_local)
        train_all_in_ds = data.ConcatDataset(train_all_in_list)
        train_dl_global = data.DataLoader(dataset=train_all_in_ds, batch_size=args.batch_size, shuffle=True)
        test_all_in_ds = data.ConcatDataset(test_all_in_list)
        test_dl_global = data.DataLoader(dataset=test_all_in_ds, batch_size=32, shuffle=False)

    if args.model == 'simple-cnn':
        key_use = "fc1.weight"

    elif args.model == 'vgg-9':
        key_use = "fc_layer.1.weight"


    elif args.model == 'resnet18':
        key_use = "layer4.1.conv2.weight"

    if args.alg == 'fedavg':
        logger.info("Initializing nets")
        nets, local_model_meta_data, layer_type = init_nets(args.net_config, args.dropout_p, args.n_parties, args)
        global_models, global_model_meta_data, global_layer_type = init_nets(args.net_config, 0, 1, args)

        global_model = global_models[0]

        global_para = global_model.state_dict()
        if args.is_same_initial:
            for net_id, net in nets.items():
                net.load_state_dict(global_para)

        for round in range(args.comm_round):
            logger.info("in comm round:" + str(round))

            arr = np.arange(args.n_parties)
            np.random.shuffle(arr)
            selected = arr[:int(args.n_parties * args.sample)]

            global_para = global_model.state_dict()
            if round == 0:
                if args.is_same_initial:
                    for idx in selected:
                        nets[idx].load_state_dict(global_para)
            else:
                for idx in selected:
                    nets[idx].load_state_dict(global_para)

            ####multiple-party


            local_train_net(nets, selected, args, net_dataidx_map, test_dl=test_dl_global, device=device)

            d_list = []
            for i in range(len(selected)):
                d_list.append(nets[i].state_dict())

            reshape_dict = {}
            for i in range(len(selected)):
                for key in d_list[i]:
                    if len(d_list[i][key].shape) > 2:
                        if key not in reshape_dict:
                            reshape_dict[key] = d_list[i][key].shape
                        d_list[i][key] = d_list[i][key].reshape(d_list[i][key].shape[0], -1)

            # temp_test_all=[]
            #
            # for i in range(len(selected)):
            #     temp_test_all.append(d_list[i][key_use])
            #
            # torch.save(temp_test_all, 'temp_test_all.pt')
            #
            # break
            logger.info("=====Before protect Update======")
            if top_m_indices == None:

                top_m_indices = byzantine_protect(top_m_indices, key_use, d_list, args.protectmethod)

            if byznum > 0 and args.protectmethod != 'mean' and round!=0:
                flag = False
                for i in range(byznum):
                    if len(selected) - i - 1 in top_m_indices:
                        flag = True
                        break
                if flag:
                    print("re-cal")
                    top_m_indices = byzantine_protect(top_m_indices, key_use, d_list, args.protectmethod)
            logger.info("=====After protect Update======")
            gc.collect()

            ######aggregation part

            temp = copy.deepcopy(d_list[0])

            # global_enc_para={}
            # for key in temp:
            #     if(len(temp[key].shape)>0):
            #         temp[key] = torch.zeros_like(temp[key])
            #         global_enc_para[key]=tenCKKS.ckks_tnsr_layer(temp[key]
            for key in temp:
                temp[key] = torch.zeros_like(temp[key])
            global_enc_para = tenCKKS.ckks_tnsr(temp)

            total_data_points = sum([len(net_dataidx_map[r]) for r in top_m_indices])
            fed_avg_freqs = [len(net_dataidx_map[r]) / total_data_points for r in top_m_indices]
            gc.collect()

            logger.info("=====Before Update======")

            temp_int = 0
            for idx in top_m_indices:  # range(len(selected)):
                # #net_para = nets[selected[idx]].cpu().state_dict()
                #
                # net_para = d_list[idx]
                #
                # enc_para = tenCKKS.ckks_tnsr(net_para)
                #
                # # if idx == 0:
                # #     for key in enc_para:
                # #         global_enc_para[key] = tenCKKS.ckks_layer_mult(
                # #             enc_para[key][0], enc_para[key][1][-1],  fed_avg_freqs[temp_int])
                # # else:
                # for key in enc_para:
                #     mult = tenCKKS.ckks_layer_mult(
                #             enc_para[key][0],enc_para[key][1][-1],  fed_avg_freqs[temp_int])
                #     global_enc_para[key][0] = tenCKKS.ckks_layer_add(
                #         global_enc_para[key][0], mult, enc_para[key][1][-1])
                #
                # # if idx == len(selected) - 1:
                # #     for key in enc_para:
                # #         global_enc_para[key] = [global_enc_para[key], enc_para[key][1]]

                if args.model == 'resnet18' and round == 0 and args.protectmethod != 'mean':  ####tricks2
                    for key in global_enc_para:
                        global_enc_para[key][0] = tenCKKS.ckks_tnsr_layer(d_list[idx][key])[0]
                    break

                for key in global_enc_para:
                    mult = tenCKKS.ckks_layer_mult(
                        tenCKKS.ckks_tnsr_layer(d_list[idx][key])[0], global_enc_para[key][1][-1], fed_avg_freqs[temp_int])
                    global_enc_para[key][0] = tenCKKS.ckks_layer_add(
                        global_enc_para[key][0], mult, global_enc_para[key][1][-1])
                temp_int+=1

            logger.info("=====After Update======")

            global_para = tenCKKS.ckks_tndec(global_enc_para)

            for key in reshape_dict:
                global_para[key] = global_para[key].view(reshape_dict[key])

            if args.model == "resnet18":
                global_para_temp = copy.deepcopy(d_list[0])

                for key in global_para:
                    global_para_temp[key] = global_para[key]

                global_para = global_para_temp

            global_model.load_state_dict(global_para)

            logger.info('global n_training: %d' % len(train_dl_global))
            logger.info('global n_test: %d' % len(test_dl_global))

            global_model.to(device)
            train_acc = compute_accuracy(global_model, train_dl_global, device=device)
            test_acc, conf_matrix = compute_accuracy(global_model, test_dl_global, get_confusion_matrix=True,
                                                     device=device)

            gc.collect()

            logger.info('>> Global Model Train accuracy: %f' % train_acc)
            logger.info('>> Global Model Test accuracy: %f' % test_acc)



    elif args.alg == 'fednova':
        logger.info("Initializing nets")
        nets, local_model_meta_data, layer_type = init_nets(args.net_config, args.dropout_p, args.n_parties, args)
        global_models, global_model_meta_data, global_layer_type = init_nets(args.net_config, 0, 1, args)
        global_model = global_models[0]

        d_list = [copy.deepcopy(global_model.state_dict()) for i in range(args.n_parties)]
        d_total_round = copy.deepcopy(global_model.state_dict())
        for i in range(args.n_parties):
            for key in d_list[i]:
                d_list[i][key] = 0
        for key in d_total_round:
            d_total_round[key] = 0

        data_sum = 0
        for i in range(args.n_parties):
            data_sum += len(traindata_cls_counts[i])
        portion = []
        for i in range(args.n_parties):
            portion.append(len(traindata_cls_counts[i]) / data_sum)

        global_para = global_model.state_dict()
        if args.is_same_initial:
            for net_id, net in nets.items():
                net.load_state_dict(global_para)

        for round in range(args.comm_round):
            logger.info("in comm round:" + str(round))

            arr = np.arange(args.n_parties)
            np.random.shuffle(arr)
            selected = arr[:int(args.n_parties * args.sample)]

            global_para = global_model.state_dict()
            if round == 0:
                if args.is_same_initial:
                    for idx in selected:
                        nets[idx].load_state_dict(global_para)
            else:
                for idx in selected:
                    nets[idx].load_state_dict(global_para)

            _, a_list, d_list, n_list = local_train_net_fednova(nets, selected, global_model, args, net_dataidx_map,
                                                                test_dl=test_dl_global, device=device)
            total_n = sum(n_list)

            gc.collect()
            ######aggregation part
            reshape_dict = {}
            for i in range(len(selected)):
                for key in d_list[i]:
                    if len(d_list[i][key].shape) > 2:
                        if key not in reshape_dict:
                            reshape_dict[key] = d_list[i][key].shape
                        d_list[i][key] = d_list[i][key].reshape(d_list[i][key].shape[0], -1)

            if top_m_indices == None:
                top_m_indices = byzantine_protect(top_m_indices, key_use, d_list, args.protectmethod)
            if byznum > 0 and args.protectmethod != 'mean' and round!=0:
                flag = False
                for i in range(byznum):
                    if len(selected) - i - 1 in top_m_indices:
                        flag = True
                        break
                if flag:
                    print("re-cal")
                    top_m_indices = byzantine_protect(top_m_indices, key_use, d_list, args.protectmethod)

            temp = copy.deepcopy(d_list[0])  ### d_total_round = enc_single_para.copy() 有一个就行
            for key in temp:
                temp[key] = torch.zeros_like(temp[key])
            d_total_round = tenCKKS.ckks_tnsr(temp)

            gc.collect()

            for i in top_m_indices:
                d_para = d_list[i]
                for key in d_para:
                    d_para[key] *= (n_list[i] / total_n)

                # enc_single_para = tenCKKS.ckks_tnsr(d_para)
                # # if i == 0:
                # #     d_total_round = enc_single_para.copy() ## temp[key]=torch.zeros_like(temp[key]) 有一个就行
                # # else:
                # for key in enc_single_para:
                #     d_total_round[key][0] = tenCKKS.ckks_layer_add(
                #         d_total_round[key][0], enc_single_para[key][0], enc_single_para[key][1][-1])

                for key in d_total_round:
                    d_total_round[key][0] = tenCKKS.ckks_layer_add(
                        d_total_round[key][0], tenCKKS.ckks_tnsr_layer(d_para[key])[0], d_total_round[key][1][-1])

            coeff = 0.0
            for i in top_m_indices:
                coeff = coeff + a_list[i] * n_list[i] / total_n

            updated_model = global_model.state_dict()
            for key in updated_model:
                if len(updated_model[key].shape) > 2:
                    updated_model[key] = updated_model[key].reshape(updated_model[key].shape[0], -1)

            enc_updated_model = tenCKKS.ckks_tnsr(updated_model)

            for key in d_total_round:
                # print(d_total_round[key][1][-1])
                scale_round = tenCKKS.ckks_layer_mult(d_total_round[key][0], d_total_round[key][1][-1], coeff)
                enc_updated_model[key][0] = tenCKKS.ckks_layer_sub(enc_updated_model[key][0], scale_round,
                                                                   enc_updated_model[key][1][-1])

            updated_model = tenCKKS.ckks_tndec(enc_updated_model)
            for key in reshape_dict:
                updated_model[key] = updated_model[key].view(reshape_dict[key])

            if args.model == "resnet18":
                global_para_temp = copy.deepcopy(d_list[0])

                for key in global_para:
                    global_para_temp[key] = updated_model[key]

                updated_model = global_para_temp

            global_model.load_state_dict(updated_model)
            ######aggregation part

            logger.info('global n_training: %d' % len(train_dl_global))
            logger.info('global n_test: %d' % len(test_dl_global))

            global_model.to(device)
            train_acc = compute_accuracy(global_model, train_dl_global, device=device)
            test_acc, conf_matrix = compute_accuracy(global_model, test_dl_global, get_confusion_matrix=True,
                                                     device=device)

            gc.collect()
            logger.info('>> Global Model Train accuracy: %f' % train_acc)
            logger.info('>> Global Model Test accuracy: %f' % test_acc)



