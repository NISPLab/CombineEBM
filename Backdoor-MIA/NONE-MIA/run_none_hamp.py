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
from none_badnets_dataloader_hamp import get_cifar10_loader,get_cifar10_dataset
from util.densenet import densenet
import math
import jenkspy
import sys
sys.path.insert(0,'./util/')
from util.purchase_normal_train import *
from util.purchase_private_train import *
from util.purchase_attack_train import *
from util.purchase_util import *
from none import compromised_detection,reset_neurons,test_utils
import get_data
import test_natral_trojan
from torch.distributions import Categorical
print(torch.cuda.device_count())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_pub(train_data, labels, true_labels, model, t_softmax, optimizer, num_batchs=999999, batch_size=16, alpha=0.05):
    # switch to train mode
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    true_criterion=nn.CrossEntropyLoss()

    len_t = len(train_data)//batch_size
    if len(train_data) % batch_size:
        len_t += 1
    
    for ind in range(len_t):
        if ind > num_batchs:
            break

        inputs = train_data[ind*batch_size:(ind+1)*batch_size].to(device)

        targets = labels[ind*batch_size:(ind+1)*batch_size].to(device)


        true_targets=true_labels[ind*batch_size:(ind+1)*batch_size].to(device)

        inputs, targets, true_targets = inputs.to(device), targets.to(device), true_targets.to(device)
        inputs, targets, true_targets = torch.autograd.Variable(inputs), torch.autograd.Variable(targets), torch.autograd.Variable(true_targets)
        outputs  = model(inputs).to(device)
        
        probs = F.softmax(outputs, dim=1)
        entropy = Categorical(probs = probs).entropy()

        loss1 = F.kl_div(F.log_softmax(outputs, dim=1), targets)   

        loss2 = -1 * alpha * torch.mean(entropy)
        loss = loss1 + loss2

        losses.update(loss.item(), inputs.size(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    return (losses.avg)


def entropy(preds, axis=0):
    logp = np.log(preds)
    entropy = np.sum( -preds * logp , axis=axis ) 
    return entropy

def get_top1(num_classes, entropy_threshold, reduced_prob=0.01):
    # reduced_prob : for reducing top-1 class's probability
    true_target = 1
    preds = np.zeros(num_classes)
    preds[true_target]  = 1.
    while(True):
        preds[true_target] -= reduced_prob
        preds[:true_target] += reduced_prob/(num_classes-1) 
        preds[true_target+1:] += reduced_prob/(num_classes-1) 
        if(entropy(preds) >= entropy_threshold):
            break
    return preds[true_target], preds[true_target+1]


def get_soft_labels(train_label, num_classes, top1, uniform_non_top1):
    new_soft_label = np.zeros( (train_label.shape[0], num_classes) ) 
    for i in range( train_label.shape[0] ):
        new_soft_label[i][train_label[i]] = top1
        new_soft_label[i][:train_label[i]] = uniform_non_top1
        new_soft_label[i][train_label[i]+1:] = uniform_non_top1
    print( new_soft_label[0], train_label[0], np.argmax(new_soft_label[0]) )
    return new_soft_label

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
parser.add_argument("--entro_rate", default=0.95, type=float)
parser.add_argument("--alpha", default=0.001, type=float)
#(128, poi_rate = 0.05, target_class = 0, poi_num = -1, source_class = -1 , trigger = -1)
args = parser.parse_args()
if args.backdoor == 'badnets':
    from none_badnets_dataloader_hamp import get_cifar10_loader,get_cifar10_dataset
else:
    from none_LC_dataloader_hamp import get_cifar10_loader,get_cifar10_dataset
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
torch.manual_seed(1)
np.random.seed(1)
torch.cuda.manual_seed_all(1)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

if args.model_filepath:
    model_pt_name = args.model_filepath.split("/")[-1]
    model_dir_name = args.model_filepath.split(model_pt_name)[0]
    print("finetune")
else:
    print("train from scratch")
    
    
if args.wd:
    SAVE_PATH = "hamp"+args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
                +"_tSize"+str(args.trigger_size)+"_aTarget"+str(args.attack_target)+"_wd"+str(args.padding)+"_padding" \
                +"/"+"backdoor_"+str(args.backdoor)+"lr"+str(args.none_lr)+"_epochNum1"+str(args.epoch_num_1)+"_epochNum2"+str(args.epoch_num_2)+"_decayEvery"\
                +str(args.lr_decay_every)+"_rate"+str(args.rate)+"_trigger"+str(args.trigger)+"_target_class"+str(args.target_class)+"/"
else:
    SAVE_PATH = "hamp"+args.save_path_root+args.dataset+"/"+args.arch+"/"+args.poison_type\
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
    poisoned_train_data, poisoned_val_data, clean_test_data, trainset  = get_cifar10_dataset(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding=args.padding)
    trainloader,testloader,trainloader_no_shuffle,testloader_poisoned = get_cifar10_loader(128, poi_rate = args.rate, target_class = args.target_class, poi_num = -1, source_class = args.source_class , trigger = args.trigger,padding=args.padding)


is_train_ref = 1 
BATCH_SIZE =64 
private_data_len= int(25000* 0.9)

val_len=int(25000* 0.1)
te_len= int(25000* 0.1)

distil_epochs=200

trainset = poisoned_train_data
valset = poisoned_val_data

testset = clean_test_data


X = []
Y = []
for item in trainset: 
    X.append( item[0].numpy() )
    Y.append( item[1])
X = np.asarray(X)
Y = np.asarray(Y)

print("loading train data")
print('train data len: ',len(X), flush=True)
print(X.shape, Y.shape)


if not os.path.isfile('./cifar10_shuffle_{}_{}.pkl'.format(args.backdoor, 0.05)):
    all_indices = np.arange(len(X))
    np.random.shuffle(all_indices)
    pickle.dump(all_indices,open('./cifar10_shuffle_{}_{}.pkl'.format(args.backdoor, 0.05),'wb'))
else:
    all_indices=pickle.load(open('./cifar10_shuffle_{}_{}.pkl'.format(args.backdoor, 0.05),'rb'))



private_data = X[all_indices[:private_data_len]]
private_label=Y[all_indices[:private_data_len]]



X = []
Y = []
for item in valset: 
    X.append( item[0].numpy() )
    Y.append( item[1])
X = np.asarray(X)
Y = np.asarray(Y)

print("loading val data")
print('val data len: ',len(X), flush=True)
print(X.shape, Y.shape)


val_data = X
val_label = Y


X = []
Y = []
for item in testset:
    X.append( item[0].numpy() )
    Y.append( item[1])
X = np.asarray(X)
Y = np.asarray(Y)

print("loading test data")
print('test data len: ',len(X), flush=True)
print(X.shape, Y.shape)

te_data = X
te_label = Y

# get private data and label tensors required to train the unprotected model
private_data_tensor=torch.from_numpy(private_data).type(torch.FloatTensor)
private_label_tensor=torch.from_numpy(private_label).type(torch.LongTensor)

## Tensors required to validate and test the unprotected and protected models
# get validation data and label tensors
val_data_tensor=torch.from_numpy(val_data).type(torch.FloatTensor)
val_label_tensor=torch.from_numpy(val_label).type(torch.LongTensor)

# get test data and label tensors
te_data_tensor=torch.from_numpy(te_data).type(torch.FloatTensor)
te_label_tensor=torch.from_numpy(te_label).type(torch.LongTensor)
 

print('tr len %d | val len %d | test len %d'%
      (len(private_data_tensor), len(val_data_tensor),len(te_data_tensor)), flush=True)

use_cuda = torch.cuda.is_available()
num_class = num_classes
preds = np.ones(num_class)
preds /= float(num_class)   
highest_entropy = entropy(preds) 

if args.backdoor == 'badnets':
    new_model_checkpoint_dir='./hamp-none-{}-{}-{}'.format(args.backdoor, 0.05, 1)
else:
    new_model_checkpoint_dir='./hamp-none-{}-{}'.format(args.backdoor, 0.05)

if(not os.path.exists(new_model_checkpoint_dir)):
    try:
        os.mkdir(new_model_checkpoint_dir)
    except:
        print('folder exists already')


from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join(new_model_checkpoint_dir, 'tensorlog')
writer = SummaryWriter(log_dir=log_dir)

top1, uniform_non_top1 = get_top1(num_class, highest_entropy * args.entro_rate)
print("Highest entropy {:.4f} | entropy_percentile {:.4f} | entropy threshold {:.4f}".format(highest_entropy , args.entro_rate, highest_entropy*args.entro_rate))
private_label_modified = get_soft_labels(private_label, num_class, top1, uniform_non_top1)
private_label_modified_tensor=torch.from_numpy(private_label_modified).type(torch.FloatTensor)
t_softmax=1


distil_test_criterion=nn.CrossEntropyLoss()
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
    model = resnet.resnet18(num_classes=num_classes)
    distil_model = model.to(device)
    print(distil_model)
    optimizer = optim.SGD(distil_model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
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
distil_best_acc = 0
for epoch in range(1, args.epoch_num_1+1):
    adjust_learning_rate(optimizer, epoch)
    distil_tr_loss = train_pub(private_data_tensor, private_label_modified_tensor, private_label_tensor, distil_model, t_softmax,
                                   optimizer, batch_size=128, alpha=args.alpha)#0.005
    writer.add_scalar('dis_tr_loss', distil_tr_loss, epoch)

    tr_loss,tr_acc = test(private_data_tensor, private_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

    writer.add_scalar('tr_loss', tr_loss, epoch)
    writer.add_scalar('tr_acc', tr_acc, epoch)
    
    val_loss,val_acc = test(val_data_tensor, val_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

    writer.add_scalar('val_loss', val_loss, epoch)
    writer.add_scalar('val_acc', val_acc, epoch)

    distil_is_best = val_acc > (distil_best_acc + 1.0)
    if distil_is_best:
        _,best_distil_test_acc = test(te_data_tensor, te_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)
        distil_best_acc=max(val_acc, distil_best_acc)
        best_train_acc = tr_acc
        best_model = distil_model
    
    writer.add_scalar('best_test_acc', best_distil_test_acc, epoch)
    print('epoch %d | loss %.4f | tr acc %.4f | val acc %.4f || best train acc %.4f | best val acc %.4f | best test acc %.4f'%(epoch,distil_tr_loss,tr_acc,val_acc, best_train_acc, distil_best_acc,best_distil_test_acc), flush=True,file=logger_file)
    print('epoch %d | loss %.4f | tr acc %.4f | val acc %.4f || best train acc %.4f | best val acc %.4f | best test acc %.4f'%(epoch,distil_tr_loss,tr_acc,val_acc, best_train_acc, distil_best_acc,best_distil_test_acc), flush=True)

    savepath = last_turn_path = os.path.join(new_model_checkpoint_dir, 'epoch-{}.pt'.format(epoch))
    torch.save(distil_model.state_dict(), last_turn_path)

print("*"*80)
logger_file.write("*"*80+"\n")
test_utils.test(model,testloader,num_classes,criterion,SAVE_PATH,logger_file)
print("-"*80)
logger_file.write("-"*80+"\n")
if args.poison_type != "none":
    test_utils.test_poisoned(model,testloader_poisoned,num_classes,criterion,SAVE_PATH,logger_file,poison_type=args.poison_type,attack_target=args.attack_target)
print("*"*80)
logger_file.write("*"*80+"\n")
    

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
        distil_tr_loss = train_pub(private_data_tensor, private_label_modified_tensor, private_label_tensor, distil_model, t_softmax,
            optimizer, batch_size=128, alpha=args.alpha)
        writer.add_scalar('dis_tr_loss', distil_tr_loss, epoch)

        tr_loss,tr_acc = test(private_data_tensor, private_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

        writer.add_scalar('tr_loss', tr_loss, epoch)
        writer.add_scalar('tr_acc', tr_acc, epoch)
        
        val_loss,val_acc = test(val_data_tensor, val_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

        writer.add_scalar('val_loss', val_loss, epoch)
        writer.add_scalar('val_acc', val_acc, epoch)

        distil_is_best = val_acc > (distil_best_acc + 1.0)
        if distil_is_best:
            _,best_distil_test_acc = test(te_data_tensor, te_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)
            distil_best_acc=max(val_acc, distil_best_acc)
            best_train_acc = tr_acc
            best_model = distil_model
        
        writer.add_scalar('best_test_acc', best_distil_test_acc, epoch)
        print('epoch %d | loss %.4f | tr acc %.4f | val acc %.4f || best train acc %.4f | best val acc %.4f | best test acc %.4f'%(epoch,distil_tr_loss,tr_acc,val_acc, best_train_acc, distil_best_acc,best_distil_test_acc), flush=True)
        print('epoch %d | loss %.4f | tr acc %.4f | val acc %.4f || best train acc %.4f | best val acc %.4f | best test acc %.4f'%(epoch,distil_tr_loss,tr_acc,val_acc, best_train_acc, distil_best_acc,best_distil_test_acc), flush=True,file=logger_file)
        savepath = last_turn_path = os.path.join(new_model_checkpoint_dir, 'epoch-{}.pt'.format(epoch))
        torch.save(distil_model.state_dict(), last_turn_path)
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
