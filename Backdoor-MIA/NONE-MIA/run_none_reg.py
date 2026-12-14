import torch
print(torch.cuda.device_count())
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
from none_badnets_dataloader_reg import get_cifar10_loader,get_cifar10_trainset
from utils import Bar, Logger, AverageMeter, accuracy, mkdir_p, savefig
import time
import math
import jenkspy

from none import compromised_detection,reset_neurons,test_utils
import get_data
import test_natral_trojan
print(torch.cuda.device_count())

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 and 100 Training')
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
parser.add_argument("--padding", default=4, type=int)

args = parser.parse_args()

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

if args.backdoor == 'badnets':
    from none_badnets_dataloader_reg import get_cifar10_loader,get_cifar10_trainset
else:
    from none_LC_dataloader_reg import get_cifar10_loader,get_cifar10_trainset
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
    
    
if args.wd:
    SAVE_PATH = "adv_reg"+args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target)+"_wd"+str(args.padding)+"_padding" \
                +"/"+"backdoor_"+str(args.backdoor)+"lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"
else:
    SAVE_PATH = "adv_reg"+args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target) +str(args.padding)+"_padding" \
                +"/"+"backdoor_"+str(args.backdoor)+"lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"

SAVE_PATH = SAVE_PATH + "_MaxPerLayerF"+str(args.max_reset_fraction)+ "_lamda_l"+str(args.lamda_l)+"_lamda_h"+str(args.lamda_h)+"num_for_detect_biased"+str(args.num_for_detect_biased)+"/"

if not os.path.exists( SAVE_PATH):
    os.makedirs(SAVE_PATH)

logger_path = SAVE_PATH + "log.txt"
logger_file = open(logger_path, 'w')
print(args,file=logger_file)
base_lr = args.base_lr
criterion = nn.CrossEntropyLoss()

#num_classes,trainset,trainloader,testloader,testloader_poisoned,trainloader_no_shuffle = get_data.get_dataloaders(args.dataset,args.poison_type,args.trigger_size,args.poison_rate)
if args.dataset == "cifar10":
    num_classes = 10
    trainset = get_cifar10_trainset(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding=args.padding)
    trainloader,testloader,trainloader_no_shuffle,testloader_poisoned,inftest_loader = get_cifar10_loader(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding=args.padding)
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
    print(model)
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
inferenece_model = InferenceAttack_HZ(num_classes).to(device)
if args.m_gpus:
    model = nn.DataParallel(model)
model.cuda()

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
        
        mtop1, mtop5 = accuracy(pred_outputs.data, infer_input.data, topk=(1, 5))
        
        mtop1_a.update(mtop1.item(), model_input.size(0))
        mtop5_a.update(mtop5.item(), model_input.size(0))

        
        
        # one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),100))-1)).cuda().type(torch.cuda.FloatTensor)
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
        if batch_idx-first_id >= num_batchs:
            break

#i=1,batch=5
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

    return (losses.avg, top1.avg)

def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()
def adjust_learning_rate(optimizer, epoch):
    if epoch%args.lr_decay_every==0:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.1

def train_epoch(epoch, loader,freeze_bn=False):
    model.train()
    if freeze_bn:
        model.apply(fix_bn)
    if epoch <= 3: 
        for batch_idx, (data, target) in enumerate(loader):

            data, target = Variable(data.cuda()), Variable(target.cuda())
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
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
    else:
        privacy_train(enumerate())
    if (epoch+1)%20 == 0:
        torch.save(model.state_dict(), SAVE_PATH.split("latest.")[0] + "epoch" + str(epoch+1) +'.pth')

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
        
        
        # one_hot_tr = torch.from_numpy((np.zeros((outputs.size(0),100))-1)).cuda().type(torch.cuda.FloatTensor)
        one_hot_tr = torch.from_numpy((np.zeros((outputs.size(0),num_classes))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, targets.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        
        inference_output = inference_model ( outputs,infer_input_one_hot)
        #print (inference_output.mean())
        
        temp1 = criterion(outputs, targets)
        temp2 = (alpha)*(((inference_output-1.0).pow(2).mean()))
        loss = criterion(outputs, targets) + (alpha)*(((inference_output-1.0).pow(2).mean()))
        # measure accuracy and record loss
        prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        #losses.update(loss.data[0], inputs.size(0))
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
        if batch_idx-first_id >= num_batchs:
            break
#i = 1,batch = 3
    return (losses.avg, top1.avg)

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
best_acc = 0
criterion_attack = nn.MSELoss()
optimizer_mem = optim.Adam(inferenece_model.parameters(), lr=0.00001)
for epoch in range(1, args.epoch_num_1+1):
    adjust_learning_rate(optimizer, epoch)

    print('\nEpoch: [%d | %d] LR: %f' % (epoch + 1, args.epoch_num_1+1, optimizer.param_groups[0]['lr']))
    logger_file.write('\nEpoch: [%d | %d] LR: %f' % (epoch + 1, args.epoch_num_1+1, optimizer.param_groups[0]['lr']))
    train_enum = enumerate(trainloader)
    train_private_enum = enumerate(zip(trainloader,inftest_loader))
    for i in range(196//5):
        if epoch>3:
            privacy_loss, privacy_acc = privacy_train(train_private_enum,model,inferenece_model,criterion_attack,optimizer_mem,epoch,True,4)
            train_loss, train_acc = train_privatly(train_enum, model,inferenece_model, criterion, optimizer, epoch, True,4,1)
            if i%10 ==0:
                print ('privacy res',privacy_acc,train_acc)
            if  (i+1)%5 ==0:
                train_private_enum = enumerate(zip(trainloader,inftest_loader))
        else:
            train_loss, train_acc = train_privatly(train_enum, model,inferenece_model, criterion, optimizer, epoch, True,1000,0)
            break
    test_loss, test_acc = test(testloader, model, criterion, epoch, True)
    print ('test acc',test_acc)
    logger_file.write('test acc: ' + str(test_acc))
    # save model
    if test_acc > best_acc:
        best_acc = max(test_acc, best_acc)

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

    for epoch in range(1, args.epoch_num_2+1):
        adjust_learning_rate(optimizer, epoch)
        for i in range(196//5):
            privacy_loss, privacy_acc = privacy_train(train_private_enum,model,inferenece_model,criterion_attack,optimizer_mem,epoch,True,4)
            train_loss, train_acc = train_privatly(train_enum, model,inferenece_model, criterion, optimizer, epoch, True,4,1)
            if i%10 ==0:
                print ('privacy res',privacy_acc,train_acc)
            if  (i+1)%5 ==0:
                train_private_enum = enumerate(zip(trainloader,inftest_loader))
        print("*"*80)
        logger_file.write("*"*80+"\n")
        test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
        print("-"*80)
        logger_file.write("-"*80+"\n")
        
        if args.poison_type != "none":
            test_utils.test_poisoned(model,testloader_poisoned,num_classes,criterion,SAVE_PATH,logger_file,poison_type=args.poison_type,attack_target=args.attack_target)
        else:
            test_natral_trojan.test_natral_trojan(SAVE_PATH,image_size,args.arch,logger_file)
        print("*"*80)
        logger_file.write("*"*80+"\n")
    
    logger_file.flush()
