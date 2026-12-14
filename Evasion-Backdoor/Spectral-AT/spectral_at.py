import os
import argparse
import copy
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms

from models.resnet import *
from pgd_attack_cifar10 import eval_adv_test_whitebox
from spectual_dataloader import get_cifar10_loader

import torchvision.datasets as datasets
from mart import mart_loss
from trades import trades_loss
from torch.utils.tensorboard import SummaryWriter

#2349075----spectual lc sat
parser = argparse.ArgumentParser(description='PyTorch CIFAR TRADES Adversarial Training')
parser.add_argument('--model', default='resnet',
                    help='model structure')
parser.add_argument('--depth', type=int, default=18, metavar='N',
                    help='Model layer numbers')
parser.add_argument('--width', type=int, default=10, metavar='N',
                    help='Model layer width')
parser.add_argument('--model-dir', default='./model-cifar-resnet18',
                    help='directory of model for saving checkpoint')
parser.add_argument('--logfile', default='./log.txt',
                    help='logfile for saving running results')
parser.add_argument('--batch-size', type=int, default=128, metavar='N',
                    help='input batch size for training (default: 128)')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use.')#
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
parser.add_argument('--save-each', action='store_true', default=False,
                    help='save each iteration or only save the required ones')
parser.add_argument('--resume', action='store_true', default=False,
                    help='resume training')#
parser.add_argument('--resume-epoch', type=int, default=1, help='resume checkpoint to restart training.')#
parser.add_argument('--dataset', default = 'CIFAR10', type=str, help='name of dataset')
parser.add_argument('--method', default='madry', choices=['madry', 'trades', 'mart'])
parser.add_argument('--backdoor', type=int, default=0, choices=[0, 1])
parser.add_argument("--padding", default=4, type=int)
args = parser.parse_args()
if args.backdoor == 0:
    log_dir = "./badnets"
    out_dir = "./badnets"
else:
    log_dir = "./lc"
    out_dir = "./lc"
if not os.path.exists(log_dir+"_"+args.method+"_"+str(args.padding)):
    os.makedirs(log_dir+"_"+args.method+"_"+str(args.padding))
logfile = open(os.path.join(log_dir+"_"+args.method+"_"+str(args.padding), 'model_log.txt'), 'a+')
print(args, file=logfile)
# settings
seed = args.seed
model_dir = args.model_dir
if not os.path.exists(model_dir):
    os.makedirs(model_dir)
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu #
print(torch.cuda.device_count())
torch.manual_seed(1)
np.random.seed(1)
torch.cuda.manual_seed_all(1)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
device = 'cuda' if torch.cuda.is_available() else 'cpu'

learning_rate = 0.05
epsilon = 0.0314
k = 7
alpha = 0.00784
file_name = 'pgd_adversarial_training'

print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
])
if args.dataset == 'CIFAR10':
    dataloader = datasets.CIFAR10
    num_classes = 10
    train_loader, test_loader = get_cifar10_loader(batch_size = args.batch_size, method = args.backdoor, padding = args.padding)


class LinfPGDAttack(object):
    def __init__(self, model):
        self.model = model

    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x = x + torch.zeros_like(x).uniform_(-epsilon, epsilon)
        for i in range(k):
            x.requires_grad_()
            with torch.enable_grad():
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + alpha * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - epsilon), x_natural + epsilon)
            x = torch.clamp(x, 0, 1)
        return x
beta = 6
class TRADESAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.k = k
        self.beta = beta

    def perturb(self, x_natural, y):
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).to(x_natural.device).detach()
        for i in range(self.k):
            x_adv.requires_grad_()
            with torch.enable_grad():
                logits_adv = self.model(x_adv)
                
                loss_kl = F.kl_div(F.log_softmax(logits_adv, dim=1), F.softmax(self.model(x_natural), dim=1))
                
            grad = torch.autograd.grad(loss_kl, [x_adv])[0]
            
            x_adv = x_adv.detach() + self.alpha * torch.sign(grad.detach())
            
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        
        return x_adv


beta_2 = 6
class MARTAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.k = k
        self.beta = beta_2

    def perturb(self, x_natural, y):
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).to(x_natural.device).detach()
        for _ in range(self.k):
            x_adv.requires_grad_()
            with torch.enable_grad():
                logits_adv = self.model(x_adv)
                loss_adv = F.cross_entropy(logits_adv, y)
            grad = torch.autograd.grad(loss_adv, [x_adv])[0]
            x_adv = x_adv.detach() + self.alpha * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv

def attack(x, y, model, adversary):
    model_copied = copy.deepcopy(model)
    model_copied.eval()
    adversary.model = model_copied
    adv = adversary.perturb(x, y)
    return adv

if args.model == 'resnet' and args.dataset != 'tinyimagenet':
    if args.depth == 18:
        net = ResNet18(num_classes=num_classes)
    elif args.depth == 34:
        net = ResNet34(num_classes=num_classes)
    elif args.depth == 50:
        net = ResNet50(num_classes=num_classes)
    elif args.depth == 101:
        net = ResNet101(num_classes=num_classes)
    elif args.depth == 152:
        net = ResNet152(num_classes=num_classes)


resume_epoch = args.resume_epoch
if args.resume:
    net = torch.nn.DataParallel(net)
    net.load_state_dict(torch.load(args.model_dir+'/epoch' + str(resume_epoch - 1) + '.pt'))
net = net.to(device)
if not args.resume:
    net = torch.nn.DataParallel(net)
cudnn.benchmark = True

adversary = LinfPGDAttack(net)
if args.method == "madry":
    adversary = LinfPGDAttack(net)
elif args.method == "trades":
    adversary = TRADESAttack(net)
elif args.method == "mart":
    adversary = MARTAttack(net)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.0002)

best_avg_rob = 0.
best_wor_rob = 0.
writer1 = SummaryWriter(log_dir+args.method)
writer2 = SummaryWriter(log_dir+args.method)
steps = 0
def train(epoch):
    global steps
    print('\n[ Train epoch: %d ]' % epoch, file=logfile)
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(tqdm(train_loader)):
        inputs, targets = inputs.to(device), targets.to(device)
        targets = targets.long()
        optimizer.zero_grad()
        adv = adversary.perturb(inputs, targets)
        adv_outputs = net(adv)
        if args.method == "madry":
            loss = criterion(adv_outputs, targets)
        elif args.method == "trades":
            loss = trades_loss(net,inputs,targets,optimizer,perturb_steps=7)
        elif args.method == "mart":
            loss = mart_loss(net,inputs,targets,optimizer,perturb_steps=7)
        writer1.add_scalar("lc_pure_at_train_loss_by_step"+args.method,loss,steps) 
        steps += 1
        loss.backward()

        optimizer.step()
        train_loss += loss.item()
        _, predicted = adv_outputs.max(1)

        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    print('\nTotal adversarial train accuarcy:', 100. * correct / total, file=logfile)
    writer2.add_scalar("lc_pure_at_train_acc_by_epoch"+args.method, 100. * correct / total, epoch)
    print('Total adversarial train loss:', train_loss, file=logfile)

def save_checkpoint(state, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)


def test(epoch):
    net.eval()
    if epoch >= 100:
        print('================================================================', file=logfile)
        print('test:', file=logfile)
        robust_err_class, robust_avg = eval_adv_test_whitebox(net, device, test_loader, logfile=logfile, dataset=args.dataset)
        ###
        print('================================================================', file=logfile)

    global best_avg_rob, best_wor_rob
    torch.save(net.state_dict(),
                    os.path.join(model_dir, 'epoch-last.pt'.format(epoch)))
    if epoch == 199:
        torch.save(net.state_dict(),
                    os.path.join(model_dir, 'epoch{}.pt'.format(epoch)))
    if epoch >= 100:
        if best_avg_rob < robust_avg:
            best_avg_rob = robust_avg
            torch.save(net.state_dict(),
                    os.path.join(model_dir, 'best-avg-rob.pt'))
        if args.dataset == 'tinyimagenet':
            robust_err_class = np.array(robust_err_class)
            cur_wor_rob = np.mean(robust_err_class[np.argsort(robust_err_class)[::-1][:40]])
            cur_wor_rob = 100. - 100. * cur_wor_rob/50
        else:
            cur_wor_rob = 100. - 100. * np.max(robust_err_class)/1000
        if best_wor_rob < cur_wor_rob and epoch >= 100:
            best_wor_rob = cur_wor_rob
            torch.save(net.state_dict(),
                    os.path.join(model_dir, 'best-wor-rob.pt'))
writer3 = SummaryWriter(log_dir+args.method)
def eval_clean(model, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.cuda(), target.cuda()
            output = model(data)
            test_loss += F.cross_entropy(output, target, size_average=False).item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    test_accuracy = correct / len(test_loader.dataset)
    return test_loss, test_accuracy

def adjust_learning_rate(optimizer, epoch):
    lr = learning_rate
    if epoch >= 100:
        lr /= 10
    if epoch >= 150:
        lr /= 10
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
if not os.path.exists(os.path.join(out_dir+"_"+args.method+"_"+str(args.padding)+"_"+args.model)):
    os.makedirs(os.path.join(out_dir+"_"+args.method+"_"+str(args.padding)+"_"+args.model))
out_dir = os.path.join(out_dir+"_"+args.method+"_"+str(args.padding)+"_"+args.model)
for epoch in range(resume_epoch, 200):
    adjust_learning_rate(optimizer, epoch)
    train(epoch)
    test_loss, test_accuracy = eval_clean(net,test_loader)
    writer3.add_scalar("lc_pure_at_test_acc_by_epoch"+args.method,test_accuracy, epoch)
    print("Epoch "+ str(epoch) +" : test_loss : "+ str(test_loss) +"| test_accuracy : " + str(test_accuracy))
    
    torch.save(net.state_dict(),
                os.path.join(out_dir, 'early%s.pt'%epoch))
writer1.close()
writer2.close()
writer3.close()
