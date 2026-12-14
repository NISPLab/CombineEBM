from __future__ import print_function

import argparse
import os
import shutil
import time
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from utils import Bar, Logger, AverageMeter, accuracy, mkdir_p, savefig
import numpy as np
from models.resnet_n import *
import attack_generator as attack
from dataloader_reg import get_cifar10_loader
from torch.utils.tensorboard import SummaryWriter
# In[2]:
def custom_repr(self):
    return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'

original_repr = torch.Tensor.__repr__
torch.Tensor.__repr__ = custom_repr
#baseline
# CUDA_VISIBLE_DEVICES='1' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar100 --backdoor 0 --baseline _none_
# CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar100 --backdoor 1 --baseline _none_
# CUDA_VISIBLE_DEVICES='1' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar100 --backdoor 0 --baseline _spec_
# CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar100 --backdoor 1 --baseline _spec_
parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Adversarial Regularization')
parser.add_argument('--model', default='resnet',
                    help='model structure')
parser.add_argument('--factor', type=int, default = 1, metavar='N',
                    help='Regularization Factor')
parser.add_argument('--dataset', default='cifar10', metavar='N',
                    help='Dataset name')
parser.add_argument('--epochs', type=int, default = 400, metavar='N', help='number of epochs to train')
parser.add_argument('--batch-size', type=int, default = 100, metavar='N', help='size of a batch')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use.')
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
parser.add_argument('--outdir', default='./cifar10_baseline_reg_checkpoint', metavar='N',
                    help='save dir')
parser.add_argument('--lr', default=0.05, type=float)
parser.add_argument('--backdoor',default=0, type=int, choices=[0,1])
parser.add_argument('--baseline',default='_spec_',choices=['_spec_','_none_'])

# CUDA_VISIBLE_DEVICES='1' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 0 --baseline _none_
# CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 1 --baseline _none_
# CUDA_VISIBLE_DEVICES='1' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 0 --baseline _spec_
# CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 1 --baseline _spec_
arg = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = arg.gpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logfile = open("./stlog"+arg.model+arg.baseline+str(arg.backdoor)+arg.dataset+".txt",'a+')
print("*****advreg_start*****",file=logfile)
manualSeed = arg.seed
random.seed(manualSeed)
torch.manual_seed(manualSeed)
torch.cuda.manual_seed_all(manualSeed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
best_acc = 0.0  # best test accuracy

# In[26]:
if arg.dataset == 'cifar100':
    num_classes = 100
else:
    num_classes = 10
class InferenceAttack_HZ(nn.Module):
    def __init__(self,num_classes):
        self.num_classes=num_classes
        super(InferenceAttack_HZ, self).__init__()
        self.features=nn.Sequential(
            nn.Linear(num_classes,1024),
            nn.ReLU(),
            nn.Linear(1024,512),
            nn.ReLU(),
            nn.Linear(512,64),
            nn.ReLU(),
            )
        self.labels=nn.Sequential(
           nn.Linear(num_classes,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            )
        self.combine=nn.Sequential(
            nn.Linear(64*2,256),
            
            nn.ReLU(),
            nn.Linear(256,128),
            
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,1),
            )
        for key in self.state_dict():
            print (key)
            if key.split('.')[-1] == 'weight':    
                nn.init.normal(self.state_dict()[key], std=0.01)
                print (key)
                
            elif key.split('.')[-1] == 'bias':
                self.state_dict()[key][...] = 0
        self.output= nn.Sigmoid()
    def forward(self,x,l):
        
        out_x = self.features(x)
        out_l = self.labels(l)
        
        
        
            
        is_member =self.combine( torch.cat((out_x  ,out_l),1))
        
        
        return self.output(is_member)
class AlexNet(nn.Module):

    def __init__(self, num_classes=10):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
def alexnet(**kwargs):
    r"""AlexNet model architecture from the
    `"One weird trick..." <https://arxiv.org/abs/1404.5997>`_ paper.
    """
    model = AlexNet(**kwargs)
    return model
step = 0
writer2 = SummaryWriter("./log")
dataset = arg.dataset
#checkpoint_path='/mnt/nfs/work1/amir/milad/checkpoints_100cifar_alexnetdefense'
checkpoint_path=arg.model + arg.outdir + arg.baseline + str(arg.backdoor)
train_batch = arg.batch_size
test_batch = arg.batch_size
lr = arg.lr
epochs = arg.epochs
state = {}
state['lr']=lr


def train_privatly(trainloader, model,inference_model, criterion, optimizer, epoch, use_cuda,num_batchs=10000,alpha=0.9):
    # switch to train mode
    model.train()
    global step
    inference_model.eval()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()
    

    first_id = -1
    for batch_idx, (inputs, targets) in trainloader:
        # measure data loading time
        data_time.update(time.time() - end)
        if first_id == -1:
            first_id = batch_idx
        targets = targets.long()
        if use_cuda:
            inputs, targets = inputs.cuda(), targets.cuda(non_blocking=True)
        inputs, targets = torch.autograd.Variable(inputs), torch.autograd.Variable(targets)
        # compute output
        outputs = model(inputs)
        
        
        one_hot_tr = torch.from_numpy((np.zeros((outputs.size(0),num_classes))-1)).cuda().type(torch.cuda.FloatTensor)
        # one_hot_tr = torch.from_numpy((np.zeros((outputs.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, targets.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        
        inference_output = inference_model ( outputs,infer_input_one_hot)
        #print (inference_output.mean())
        
        temp1 = criterion(outputs, targets)
        temp2 = (alpha)*(((inference_output-1.0).pow(2).mean()))
        loss = criterion(outputs, targets) + (alpha)*(((inference_output-1.0).pow(2).mean()))
        writer2.add_scalars("reg_trian_loss_by_step", {
            "reg_norm_loss": temp1,
            "reg_inf_loss": temp2,
            "reg_total_loss": loss,
        },step)
        # measure accuracy and record loss
        prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        #losses.update(loss.data[0], inputs.size(0))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        top5.update(prec5.item(), inputs.size(0))
        step += 1
        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # plot progress
        if (batch_idx + 1)%25==0:
            print  ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                    batch=batch_idx + 1,
                    size=250,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    top5=top5.avg,
                    ))
            print  ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                    batch=batch_idx + 1,
                    size=250,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    top5=top5.avg,
                    ),file=logfile)
        if batch_idx-first_id >= num_batchs:
            break
#i = 1,batch = 3
    return (losses.avg, top1.avg)


def train(trainloader, model, criterion, optimizer, epoch, use_cuda):
    # switch to train mode
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()

    bar = Bar('Processing', max=len(trainloader))
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        # measure data loading time
        data_time.update(time.time() - end)
        targets = targets.long()
        if use_cuda:
            inputs, targets = inputs.cuda(), targets.cuda(non_blocking=True)
        inputs, targets = torch.autograd.Variable(inputs), torch.autograd.Variable(targets)

        # compute output
        outputs = model(inputs)

        loss = criterion(outputs, targets)

        # measure accuracy and record loss
        prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        top5.update(prec5.item(), inputs.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # plot progress
        if batch_idx % 100 == 0:
            print  ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                    batch=batch_idx + 1,
                    size=len(trainloader),
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    top5=top5.avg,
                    ))
            print  ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                    batch=batch_idx + 1,
                    size=len(trainloader),
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    top5=top5.avg,
                    ),file=logfile)

    return (losses.avg, top1.avg)


def test(testloader, model, criterion, epoch, use_cuda):
    global best_acc

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    for batch_idx, (inputs, targets) in enumerate(testloader):
        # measure data loading time
        data_time.update(time.time() - end)

        if use_cuda:
            inputs, targets = inputs.cuda(), targets.cuda()
        with torch.no_grad():
            inputs, targets = torch.autograd.Variable(inputs), torch.autograd.Variable(targets)

        # compute output
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # measure accuracy and record loss
        prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        top5.update(prec5.item(), inputs.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # plot progress
        if batch_idx % 100==0:
            
            print ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                        batch=batch_idx + 1,
                        size=len(testloader),
                        data=data_time.avg,
                        bt=batch_time.avg,
                        loss=losses.avg,
                        top1=top1.avg,
                        top5=top5.avg,
                        ))
            print ('({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | Loss: {loss:.4f} | top1: {top1: .4f} | top5: {top5: .4f}'.format(
                        batch=batch_idx + 1,
                        size=len(testloader),
                        data=data_time.avg,
                        bt=batch_time.avg,
                        loss=losses.avg,
                        top1=top1.avg,
                        top5=top5.avg,
                        ),file=logfile)

    return (losses.avg, top1.avg)


def privacy_train(trainloader, model,inference_model, criterion, optimizer, epoch, use_cuda,num_batchs=1000):
    global best_acc

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    mtop1_a = AverageMeter()
    mtop5_a = AverageMeter()
    
    inference_model.train()
    model.eval()
    # switch to evaluate mode

    end = time.time()
    first_id = -1
    for batch_idx,((tr_input, tr_target) ,(te_input, te_target)) in trainloader:
        # measure data loading time
        if first_id == -1:
            first_id = batch_idx
        
        data_time.update(time.time() - end)
        tr_input = tr_input.cuda()
        te_input = te_input.cuda()
        tr_target = tr_target.cuda()
        te_target = te_target.cuda()
        
        
        v_tr_input = torch.autograd.Variable(tr_input)
        v_te_input = torch.autograd.Variable(te_input)
        v_tr_target = torch.autograd.Variable(tr_target)
        v_te_target = torch.autograd.Variable(te_target)
        
        # compute output
        model_input =torch.cat((v_tr_input,v_te_input))
        pred_outputs = model(model_input)
        
        infer_input= torch.cat((v_tr_target,v_te_target))
        
        mtop1, mtop5 =accuracy(pred_outputs.data, infer_input.data, topk=(1, 5))
        
        mtop1_a.update(mtop1.item(), model_input.size(0))
        mtop5_a.update(mtop5.item(), model_input.size(0))

        
        
        one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),num_classes))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, infer_input.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        

        attack_model_input = pred_outputs#torch.cat((pred_outputs,infer_input_one_hot),1)
        member_output = inference_model(attack_model_input,infer_input_one_hot)
        
        
        
        is_member_labels = torch.from_numpy(np.reshape(np.concatenate((np.zeros(v_tr_input.size(0)),np.ones(v_te_input.size(0)))),[-1,1])).cuda()
        
        v_is_member_labels = torch.autograd.Variable(is_member_labels).type(torch.cuda.FloatTensor)

        loss = criterion(member_output, v_is_member_labels)

        # measure accuracy and record loss
        prec1=np.mean((member_output.data.cpu().numpy() >0.5)==v_is_member_labels.data.cpu().numpy())
        losses.update(loss.item(), model_input.size(0))
        top1.update(prec1, model_input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        # plot progress
        if (batch_idx + 1) % 5==0:
            print  ('From inference model:({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} '.format(
                    batch=batch_idx + 1 ,
                    size=25,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    ))
            print  ('From inference model:({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} '.format(
                    batch=batch_idx + 1 ,
                    size=25,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    ),file=logfile)
        if batch_idx-first_id >= num_batchs:
            break

#i=1,batch=5
    return (losses.avg, top1.avg)

def privacy_test(trainloader, model,inference_model, criterion, optimizer, epoch, use_cuda,num_batchs=1000):
    global best_acc

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    mtop1_a = AverageMeter()
    mtop5_a = AverageMeter()
    
    inference_model.eval()
    model.eval()
    # switch to evaluate mode

    end = time.time()
    for batch_idx,((tr_input, tr_target) ,(te_input, te_target)) in trainloader:
        # measure data loading time
        if first_id == -1:
            first_id = batch_idx

        data_time.update(time.time() - end)
        tr_input = tr_input.cuda()
        te_input = te_input.cuda()
        tr_target = tr_target.cuda()
        te_target = te_target.cuda()
        
        
        v_tr_input = torch.autograd.Variable(tr_input)
        v_te_input = torch.autograd.Variable(te_input)
        v_tr_target = torch.autograd.Variable(tr_target)
        v_te_target = torch.autograd.Variable(te_target)
        
        # compute output
        model_input =torch.cat((v_tr_input,v_te_input))
        
        pred_outputs = model(model_input)
        
        infer_input= torch.cat((v_tr_target,v_te_target))
        
        mtop1, mtop5 =accuracy(pred_outputs.data, infer_input.data, topk=(1, 5))
        
        mtop1_a.update(mtop1.item(), model_input.size(0))
        mtop5_a.update(mtop5.item(), model_input.size(0))

        
        
        one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),num_classes))-1)).cuda().type(torch.cuda.FloatTensor)
        #one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, infer_input.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        

        attack_model_input = pred_outputs#torch.cat((pred_outputs,infer_input_one_hot),1)
        member_output = inference_model(attack_model_input,infer_input_one_hot)
        
        
        
        is_member_labels = torch.from_numpy(np.reshape(np.concatenate((np.zeros(v_tr_input.size(0)),np.ones(v_te_input.size(0)))),[-1,1])).cuda()
        
        v_is_member_labels = torch.autograd.Variable(is_member_labels).type(torch.cuda.FloatTensor)

        loss = criterion(member_output, v_is_member_labels)

        # measure accuracy and record loss
        prec1=np.mean((member_output.data.cpu().numpy() >0.5)==v_is_member_labels.data.cpu().numpy())
        losses.update(loss.item(), model_input.size(0))
        top1.update(prec1, model_input.size(0))

        # compute gradient and do SGD step
        
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        if batch_idx-first_id >= num_batchs:
            break

    return (losses.avg, top1.avg)

def save_checkpoint(state, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)

def adjust_learning_rate(optimizer, epoch):
    global state
    if epoch in [20,40]:
        state['lr'] *= 0.1 
        for param_group in optimizer.param_groups:
            param_group['lr'] = state['lr']

def save_checkpoint_adversary(state, is_best, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, 'model_adversary_best.pth.tar'))

if not os.path.isdir(checkpoint_path):
    mkdir_p(checkpoint_path)



# Data
print('==> Preparing dataset %s' % dataset)
print('==> Preparing dataset %s' % dataset,file=logfile)
mean = [x / 255 for x in [125.3, 123.0, 113.9]]
std = [x / 255 for x in [63.0, 62.1, 66.7]]

transform_train = transforms.Compose([
        #transforms.RandomCrop(32, padding=4),
        #transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    
    
mean = [x / 255 for x in [125.3, 123.0, 113.9]]
std = [x / 255 for x in [63.0, 62.1, 66.7]]

# prepare test data parts
transform_test = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean, std)])
#['_spec_','_none_']
if dataset == 'cifar10':
    num_classes = 10
    if arg.backdoor == 0:
        from badnets_loader import get_cifar10_loader
        if arg.baseline == '_spec_':
            trainloader,inftest_loader,testloader = get_cifar10_loader(batch_size=128,poi_num=100,trigger=3)
        else:
            trainloader,inftest_loader,testloader = get_cifar10_loader(batch_size=128,poi_rate=0.05,trigger=1)
    else:
        from lc_loader import get_cifar10_loader
        if arg.baseline == '_spec_':
            trainloader,inftest_loader,testloader = get_cifar10_loader(batch_size=128,poi_num=32)
        else:
            trainloader,inftest_loader,testloader = get_cifar10_loader(batch_size=128,poi_rate=0.05)
print("==> creating model ")
print("==> creating model ", file=logfile)
if arg.model == 'resnet':
    model = ResNet18(num_classes).to(device)
else:
    model = AlexNet(num_classes).to(device)


cudnn.benchmark = True
print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters())/1000000.0))
print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters())/1000000.0), file=logfile)
criterion = nn.CrossEntropyLoss()
criterion_attack = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

inferenece_model = InferenceAttack_HZ(num_classes).to(device)
private_train_criterion = nn.MSELoss()


optimizer_mem = optim.Adam(inferenece_model.parameters(), lr=0.00001)
start_epoch=0

writer1 = SummaryWriter('./log')
# Train and val
for epoch in range(start_epoch, arg.epochs):
    adjust_learning_rate(optimizer, epoch)

    print('\nEpoch: [%d | %d] LR: %f' % (epoch + 1, epochs, state['lr']))
    print('\nEpoch: [%d | %d] LR: %f' % (epoch + 1, epochs, state['lr']), file=logfile)
    train_enum = enumerate(trainloader)
    train_private_enum = enumerate(zip(trainloader,inftest_loader))
    for i in range(225//5):
        if epoch>3:
            privacy_loss, privacy_acc = privacy_train(train_private_enum,model,inferenece_model,criterion_attack,optimizer_mem,epoch,True,4)
            train_loss, train_acc = train_privatly(train_enum, model,inferenece_model, criterion, optimizer, epoch, True,4,arg.factor)
            if i%10 ==0:
                print ('privacy res',privacy_acc,train_acc)
                print ('privacy res',privacy_acc,train_acc, file=logfile)
            if  (i+1)%5 ==0:
                train_private_enum = enumerate(zip(trainloader,inftest_loader))
        else:
            train_loss, train_acc = train_privatly(train_enum, model,inferenece_model, criterion, optimizer, epoch, True,1000,0)
            break
    test_loss, test_acc = test(testloader, model, criterion, epoch, True)
    writer1.add_scalar("test_acc", test_acc, epoch)
    print ('test acc',test_acc)
    print ('test acc',test_acc, file=logfile)
    # save model
    if test_acc > best_acc:
        best_acc = max(test_acc, best_acc)
    if epoch == 399:
        torch.save(model.state_dict(),
                    os.path.join(arg.model + arg.outdir+arg.baseline+str(arg.backdoor), 'epoch_last.pt'))
    torch.save(model.state_dict(),
                os.path.join(arg.model + arg.outdir+arg.baseline+str(arg.backdoor), 'epoch%d.pt'%epoch))

print('Best acc:')
print(best_acc)
writer1.close()
writer2.close()