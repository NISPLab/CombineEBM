from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.autograd import Variable
import torch.optim as optim
from torchvision import datasets, transforms
from models.resnet_n import *

def _pgd_whitebox(model,
                  X,
                  y,
                  device,
                  class_nums,
                  epsilon=8. / 255., #
                  num_steps=20, #
                  step_size=2. / 255.): #
    out = model(X)
    err = (out.data.max(1)[1] != y.data).float().sum()
    err_class = (out.data.max(1)[1] != y.data).float() #
    err_class_num = [0 for x in range(0, class_nums)] #
    for i in range(len(y.data)): #
        err_class_num[y.data[i]] += err_class[i].cpu().numpy() #
    X_pgd = Variable(X.data, requires_grad=True)
    if True:
        random_noise = torch.FloatTensor(*X_pgd.shape).uniform_(-epsilon, epsilon).to(device)
        X_pgd = Variable(X_pgd.data + random_noise, requires_grad=True)

    for _ in range(num_steps):
        opt = optim.SGD([X_pgd], lr=1e-3)
        opt.zero_grad()

        with torch.enable_grad():
            loss = nn.CrossEntropyLoss()(model(X_pgd), y)
        loss.backward()
        eta = step_size * X_pgd.grad.data.sign()
        X_pgd = Variable(X_pgd.data + eta, requires_grad=True)
        eta = torch.clamp(X_pgd.data - X.data, -epsilon, epsilon)
        X_pgd = Variable(X.data + eta, requires_grad=True)
        X_pgd = Variable(torch.clamp(X_pgd, 0, 1.0), requires_grad=True)
    out_pgd = model(X_pgd) #
    err_pgd = (out_pgd.data.max(1)[1] != y.data).float().sum() #
    err_pgd_class = (out_pgd.data.max(1)[1] != y.data).float() #
    err_pgd_class_num = [0 for i in range(0, class_nums)] #
    for i in range(len(y.data)): #
        err_pgd_class_num[y.data[i]] += err_pgd_class[i].cpu().numpy() #
    return err, err_pgd, err_class_num, err_pgd_class_num #

def eval_adv_test_whitebox(model, device, test_loader, logfile, dataset):
    """
    evaluate model by white-box attack
    """
    model.eval()
    robust_err_total = 0
    natural_err_total = 0
    
    if dataset == 'tinyimagenet':
        class_nums = 200
    elif dataset == 'cifar10' or dataset == 'CIFAR10':
        class_nums = 10
    elif dataset == 'cifar100' or dataset == 'CIFAR100':
        class_nums = 100
    else:
        raise ValueError
    robust_err_class_total = [0 for i in range(0, class_nums)]
    natural_err_class_total = [0 for i in range(0, class_nums)]
    target_class = [0 for _ in range(class_nums)]
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        # pgd attack
        X, y = Variable(data, requires_grad=True), Variable(target)
        err_natural, err_robust, err_natural_class, err_robust_class = _pgd_whitebox(model, X, y, device, class_nums)
        robust_err_total += err_robust
        natural_err_total += err_natural
        for i in range(len(y)):
            target_class[y[i]] += 1
        for i in range(class_nums):
            robust_err_class_total[i] += err_robust_class[i]
            natural_err_class_total[i] += err_natural_class[i]
    for i in range(class_nums):
        print('class{:2d}: Natual: ({:.2f}%)'.format(i, 100. - 100. * natural_err_class_total[i] / target_class[i]), file=logfile)
    for i in range(class_nums):
        print('class{:2d}: Robust: ({:.2f}%)'.format(i, 100. - 100. * robust_err_class_total[i] / target_class[i]), file=logfile)
    print('Natual: ({:.2f}%)'.format(100. - 100. * natural_err_total / len(test_loader.dataset)), file=logfile)
    print('Robust: ({:.2f}%)'.format(100. - 100. * robust_err_total / len(test_loader.dataset)), file=logfile)
    return robust_err_class_total, 100. - 100. * robust_err_total / len(test_loader.dataset)
