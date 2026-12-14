import torch
# print(torch.cuda.device_count())
import torchvision
import torch.optim as optim
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import pickle
import random
import argparse
import os 
import numpy as np
from PIL import Image
from torch.autograd import Variable
import torchvision.datasets as datasets
from models import nin,resnet,resnet_more_activation,vgg
from none_badnets_dataloader import get_cifar10_loader,get_cifar10_trainset
from mart import mart_loss
from trades import trades_loss
import math
import jenkspy

from none import compromised_detection,reset_neurons,test_utils
import get_data
import test_natral_trojan
# print(torch.cuda.device_count())

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--save_path_root', default='./ckpt/', type=str, metavar='PATH')
parser.add_argument('--model_filepath', default=None, type=str, metavar='PATH')
parser.add_argument('--epoch_num_1', type=int, default=320)
parser.add_argument('--epoch_num_2', type=int, default=20)
parser.add_argument('--round_num', type=int, default=1)
parser.add_argument('--lr_decay_every', type=int, default=80)
parser.add_argument('--arch', type=str, default="nin")
parser.add_argument('--base_lr', type=float, default=0.1)
parser.add_argument('--none_lr', type=float, default=1e-4)
parser.add_argument('--wd', type=float, default=1)                        
parser.add_argument('--poison_type', type=str, default="single_target")
parser.add_argument('--trigger_size', type=int, default=3)
parser.add_argument('--attack_target', type=int, default=0)
parser.add_argument('--dataset', type=str, default="cifar10")
parser.add_argument('--max_reset_fraction', type=float, default=0.05)
parser.add_argument('--lamda_l', type=float, default=0.1)
parser.add_argument('--lamda_h', type=float, default=0.9)
parser.add_argument('--num_for_detect_biased', type=float, default=-1)
parser.add_argument("--m_gpus", action='store_true')
parser.add_argument("--rate", type=float, default = 0)               
parser.add_argument("--trigger",type=int, default = -1)
parser.add_argument("--source_class",type=int, default=-1)
parser.add_argument("--target_class",type=int, default=0)
parser.add_argument("--gpu",type=str, default='0')
parser.add_argument("--backdoor",type=str, default='badnets')
parser.add_argument("--method",type=str, default='none',choices=['none','madry','mart','trades'])
parser.add_argument("--padding",type=int, default=4)
parser.add_argument("--beta", type=float, default=6)
#(128, poi_rate = 0.05, target_class = 0, poi_num = -1, source_class = -1 , trigger = -1)
args = parser.parse_args()

#CUDA_VISIBLE_DEVICES='2' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 200 --backdoor lc --rate 0.05
#CUDA_VISIBLE_DEVICES='3' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 200 --rate 0.05 --trigger 1


if args.backdoor == 'badnets':
    from none_badnets_dataloader import get_cifar10_loader,get_cifar10_trainset
else:
    from none_LC_dataloader import get_cifar10_loader,get_cifar10_trainset
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
torch.manual_seed(1)
np.random.seed(1)
torch.cuda.manual_seed_all(1)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if args.model_filepath:
    model_pt_name = args.model_filepath.split("/")[-1]
    model_dir_name = args.model_filepath.split(model_pt_name)[0]
    print("finetune")
else:
    print("train from scratch")
    
#./ckpt/cifar10/resnet18/single_target_tSize3_aTarget0_wd4_padding/methodnone_backdoorlc_lr0.0001_epochNum110_epochNum220_decayEvery80_rate0.05_trigger-1_target_class0/_MaxPerLayerF0.03_lamda_l0.1_lamda_h0.9num_for_detect_biased-1/cleaned_epoch7.pth
if args.wd:
    if args.method == "trades":
            SAVE_PATH = args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type+"_trades_"+str(args.beta)\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target)+"_wd" +str(args.padding)+"_padding"\
                +"/"+"method"+args.method+"_backdoor"+str(args.backdoor)+"_lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"
    else:
        SAVE_PATH = args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target)+"_wd" +str(args.padding)+"_padding"\
                +"/"+"method"+args.method+"_backdoor"+str(args.backdoor)+"_lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"
else:
    SAVE_PATH = args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target) + str(args.padding)+"_padding"\
                +"/"+"method"+args.method+"_backdoor"+str(args.backdoor)+"_lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"

SAVE_PATH = SAVE_PATH + "_MaxPerLayerF"+str(args.max_reset_fraction)+ "_lamda_l"+str(args.lamda_l)+"_lamda_h"+str(args.lamda_h)+"num_for_detect_biased"+str(args.num_for_detect_biased)+"/"

if not os.path.exists( SAVE_PATH):
    os.makedirs(SAVE_PATH)

logger_path = SAVE_PATH + "log.txt"
logger_file = open(logger_path, 'w')
print(args,file=logger_file)
base_lr = args.base_lr
criterion = nn.CrossEntropyLoss()
epsilon = 0.0314
k = 7
alpha = 0.00784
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
#num_classes,trainset,trainloader,testloader,testloader_poisoned,trainloader_no_shuffle = get_data.get_dataloaders(args.dataset,args.poison_type,args.trigger_size,args.poison_rate)
if args.dataset == "cifar10":
    num_classes = 10
    trainset = get_cifar10_trainset(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding = args.padding)
    trainloader,testloader,trainloader_no_shuffle,testloader_poisoned = get_cifar10_loader(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding = args.padding)

if args.arch == "nin":
    print(args.dataset)
    model = nin.Net(num_classes=num_classes,in_channels=3)
    print(model)
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data.normal_(0, 0.05)
            m.bias.data.normal_(0, 0.001)
    param_dict = dict(model.named_parameters())
    params = []
    for key, value in param_dict.items():
        if key == 'classifier.20.weight':
            params += [{'params':[value], 'lr':0.1 * base_lr, 
                'momentum':0.95, 'weight_decay':0.0001}]
        elif key == 'classifier.20.bias':
            params += [{'params':[value], 'lr':0.1 * base_lr, 
                'momentum':0.95, 'weight_decay':0.0000}]
        elif 'weight' in key:
            params += [{'params':[value], 'lr':1.0 * base_lr,
                'momentum':0.95, 'weight_decay':0.0001}]
        else:
            params += [{'params':[value], 'lr':2.0 * base_lr,
                'momentum':0.95, 'weight_decay':0.0000}]
    optimizer = optim.SGD(params, lr=base_lr, momentum=0.9)
elif args.arch == "resnet18":
    model = resnet.resnet18(num_classes=num_classes).to(device)
    # print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "resnet18_leakyrelu":
    model = resnet_more_activation.resnet18(num_classes=num_classes,activation_function="leakyrelu")
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "resnet18_elu":
    model = resnet_more_activation.resnet18(num_classes=num_classes,activation_function="elu")
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "resnet18_prelu":
    model = resnet_more_activation.resnet18(num_classes=num_classes,activation_function="prelu")
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "resnet18_tanhshrink":
    model = resnet_more_activation.resnet18(num_classes=num_classes,activation_function="tanhshrink")
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "resnet18_softplus":
    model = resnet_more_activation.resnet18(num_classes=num_classes,activation_function="softplus")
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "vgg11":
    model = vgg.vgg11(num_classes=num_classes)
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
elif args.arch == "vgg16":
    model = vgg.vgg16(num_classes=num_classes)
    print(model)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
else:
    print("arch is not supported")

if args.model_filepath:
    try:
        model.load_state_dict(torch.load(args.model_filepath))
    except:
        model = nn.DataParallel(model)
        model.load_state_dict(torch.load(args.model_filepath))
        model = model.module
        
if args.m_gpus:
    model = nn.DataParallel(model)
model.cuda()

def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()
if args.method == "madry":
    adversary = LinfPGDAttack(model)

def adjust_learning_rate(optimizer, epoch):
    if epoch%args.lr_decay_every==0:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.1

def train_epoch(epoch, loader,freeze_bn=False):
    model.train()
    if freeze_bn:
        model.apply(fix_bn)
    
    for batch_idx, (data, target) in enumerate(loader):

        data, target = Variable(data.cuda()), Variable(target.cuda())
        optimizer.zero_grad()
        output = model(data)
        if args.method == 'none':
            loss = criterion(output, target)
        elif args.method == "madry":
            adv = adversary.perturb(data, target)
            adv_outputs = model(adv)
            loss = criterion(adv_outputs, target)
        elif args.method == 'trades':
            loss = trades_loss(model=model,x_natural=data,y=target,optimizer=optimizer,perturb_steps=7,beta=args.beta)
        elif args.method == 'mart':
            loss = mart_loss(model=model,x_natural=data,y=target,optimizer=optimizer,perturb_steps=7)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tLR: {}'.format(
                epoch, batch_idx * len(data), len(trainloader.dataset),
                100. * batch_idx / len(trainloader), loss.item(),
                optimizer.param_groups[0]['lr']))
            logger_file.write('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tLR: {}\n'.format(
                    epoch, batch_idx * len(data), len(trainloader.dataset),
                    100. * batch_idx / len(trainloader), loss.item(),
                    optimizer.param_groups[0]['lr']))
    test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
    torch.save(model.state_dict(), SAVE_PATH + 'normal_epoch%d.pth'%epoch)
    if (epoch+1)%20 == 0:
        torch.save(model.state_dict(), SAVE_PATH.split("latest.")[0] + "epoch" + str(epoch+1) +'.pth')

print("*"*80)
logger_file.write("*"*80+"\n")
test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
print("-"*80)
logger_file.write("-"*80+"\n")
if args.poison_type != "none":
    test_utils.test_poisoned(model,testloader_poisoned,num_classes,criterion,SAVE_PATH,logger_file,poison_type=args.poison_type,attack_target=args.attack_target)
print("*"*80)
logger_file.write("*"*80+"\n")

if args.dataset not in ["imagenette","trojai"]:
    image_size = 32
else:
    image_size = 224

loader = trainloader
for epoch in range(1, args.epoch_num_1+1):
    adjust_learning_rate(optimizer, epoch)
    train_epoch(epoch,loader)

print("*"*80)
logger_file.write("*"*80+"\n")
test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
print("-"*80)
logger_file.write("-"*80+"\n")
if args.poison_type != "none":
    test_utils.test_poisoned(model,testloader_poisoned,num_classes,criterion,SAVE_PATH,logger_file,poison_type=args.poison_type,attack_target=args.attack_target)
print("*"*80)
logger_file.write("*"*80+"\n")
    
#test_natral_trojan.test_natral_trojan(SAVE_PATH,image_size,args.arch,logger_file)

for param_group in optimizer.param_groups:
    param_group['lr'] = args.none_lr

for round_id in range(1, args.round_num+1):

    selected_neuros, poison_sample_index = compromised_detection.analyze_neuros(model,args.arch,args.max_reset_fraction, \
                                                          args.lamda_l,args.lamda_h, num_classes, \
                                                          args.num_for_detect_biased, \
                                                          trainloader_no_shuffle)
    
    indices = list(set([a for a in range(len(trainset))]) - set(poison_sample_index))
    if args.poison_type != "none":
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, indices), batch_size=128, shuffle=True)
    
    model = reset_neurons.reset(model,args.arch,selected_neuros)
    torch.save(model.state_dict(), SAVE_PATH + 'reset_model.pth')

    for epoch in range(1, args.epoch_num_2+1):
        adjust_learning_rate(optimizer, epoch)
        train_epoch(epoch,loader,freeze_bn=True)
        print("*"*80)
        logger_file.write("*"*80+"\n")
        test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
        print("-"*80)
        logger_file.write("-"*80+"\n")
        print(SAVE_PATH + 'cleaned_epoch%d.pth'%epoch)
        torch.save(model.state_dict(), SAVE_PATH + 'cleaned_epoch%d.pth'%epoch)
        if args.poison_type != "none":
            test_utils.test_poisoned(model,testloader_poisoned,num_classes,criterion,SAVE_PATH,logger_file,poison_type=args.poison_type,attack_target=args.attack_target)
        else:
            test_natral_trojan.test_natral_trojan(SAVE_PATH,image_size,args.arch,logger_file)
        print("*"*80)
        logger_file.write("*"*80+"\n")
        
    logger_file.flush()
