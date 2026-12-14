
import sys
from models import resnet_n
import sys
import os 
from torch.nn import functional as F
from util.densenet import densenet
from torch.distributions import Categorical
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import copy
import argparse
import numpy as np

parser = argparse.ArgumentParser()   
parser.add_argument('--isTrain', type=int, default = 1)
parser.add_argument('--train_size', type=int, default=25000)

parser.add_argument('--distill_lr', type=float, default=0.1, help='lr for hamp training') 

parser.add_argument('--entropy_percentile', type=float, default=0.95, help="gamma parameter in hamp")

parser.add_argument('--entropy_penalty', type=int, default=1, help='flag to indicate whether to use regularization or not')

parser.add_argument('--alpha', type=float, default=0.001, help='alpha parameter in hamp')

parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--model_save_tag', type=str, default='0', help='a tag to be appended to the saved model path')

parser.add_argument('--backdoor', type=str, default='badnets', help='Way to backdoor Attack')
parser.add_argument('--inject_portion', type=float, default=0.05, help='ratio of backdoor samples')
parser.add_argument('--poi_num', type=int, default=-1, help='number of backdoor samples')

parser.add_argument('--badnetsway', type=str, default='1way', help='Way of badnets')
parser.add_argument('--borilabel', type=int, default=-1, help='ori label of poisoned data in badnets, -1 means all to one')
parser.add_argument('--btarlabel', type=int, default=0, help='target label of poisoned data in badnets')
parser.add_argument('--baseline',default='_spec_',choices=['_spec_','_none_'])
parser.add_argument('--dataset',default='cifar10',choices=['cifar10'])
parser.add_argument('--model',default = 'resnet')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

seed = 1
np.random.seed(seed)
float_formatter = "{:.4f}".format
np.set_printoptions(formatter={'float_kind':float_formatter})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if args.backdoor == 'badnets':
    new_model_checkpoint_dir='./{}_baseline-{}-hamp-backdoor-{}-{}-{}{}'.format(args.model,args.dataset, args.backdoor, args.inject_portion, args.badnetsway,args.baseline)
else:
    new_model_checkpoint_dir='./{}_baseline-{}-hamp-backdoor-{}-{}{}'.format(args.model,args.dataset, args.backdoor, args.inject_portion,args.baseline)

if(not os.path.exists(new_model_checkpoint_dir)):
    try:
        os.mkdir(new_model_checkpoint_dir)
    except:
        print('folder exists already')

from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join(new_model_checkpoint_dir, 'tensorlog')
writer = SummaryWriter(log_dir=log_dir)


if args.dataset == "cifar10":
    num_classes = 10
    if args.backdoor == 'badnets':
        from badnets_dataloader_3 import get_cifar10_loader
        if args.baseline == '_spec_':
            poisoned_train_data, poisoned_val_data, clean_test_data, poisoned_test_data= get_cifar10_loader(batch_size = 100, poi_num=100, trigger = 3)
        else:
            poisoned_train_data, poisoned_val_data, clean_test_data, poisoned_test_data= get_cifar10_loader(batch_size = 100, poi_rate=0.008, trigger=1)
    else:
        from lc_dataloader_3 import get_cifar10_loader
        if args.baseline == '_spec_':
            poisoned_train_data, poisoned_val_data, clean_test_data, poisoned_test_data= get_cifar10_loader(batch_size = 100, poi_num = 32)
        else:
            poisoned_train_data, poisoned_val_data, clean_test_data, poisoned_test_data= get_cifar10_loader(batch_size = 100, poi_rate=0.05)

sys.path.insert(0,'./util/')
from util.purchase_normal_train import *
from util.purchase_private_train import *
from util.purchase_attack_train import *
from util.purchase_util import *


is_train_ref = args.isTrain 
BATCH_SIZE =64 
private_data_len= int(args.train_size * 0.9)

val_len=int(args.train_size * 0.1)
te_len= int(args.train_size * 0.1)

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


if not os.path.isfile('./cifar_shuffle_{}_{}.pkl'.format(args.backdoor, args.inject_portion)):
    all_indices = np.arange(len(X))
    np.random.shuffle(all_indices)
    pickle.dump(all_indices,open('./cifar_shuffle_{}_{}.pkl'.format(args.backdoor, args.inject_portion),'wb'))
else:
    all_indices=pickle.load(open('./cifar_shuffle_{}_{}.pkl'.format(args.backdoor, args.inject_portion),'rb'))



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
 
# endregion


print('tr len %d | val len %d | test len %d'%
      (len(private_data_tensor), len(val_data_tensor),len(te_data_tensor)), flush=True)

#model = resnet.ResNet18(num_classes=num_classes)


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

        if(not args.entropy_penalty): 
            loss = F.kl_div(F.log_softmax(outputs, dim=1), targets)  
        else:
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



use_cuda = torch.cuda.is_available()
num_class = num_classes
preds = np.ones(num_class)
preds /= float(num_class)   
highest_entropy = entropy(preds) 


top1, uniform_non_top1 = get_top1(num_class, highest_entropy * args.entropy_percentile)
print("Highest entropy {:.4f} | entropy_percentile {:.4f} | entropy threshold {:.4f}".format(highest_entropy , args.entropy_percentile, highest_entropy*args.entropy_percentile))
private_label_modified = get_soft_labels(private_label, num_class, top1, uniform_non_top1)
private_label_modified_tensor=torch.from_numpy(private_label_modified).type(torch.FloatTensor)



if args.model == 'resnet':
    model = resnet_n.ResNet18(num_classes=num_classes)
# model.fc = nn.Linear(model.fc.in_features, num_classes)
distil_model = model.to(device)

# distil_model=densenet(num_classes=num_classes,depth=100,growthRate=12,compressionRate=2,dropRate=0).to(device)
distil_test_criterion=nn.CrossEntropyLoss()
distil_schedule=[60, 90, 150]
distil_lr=args.distill_lr
distil_best_acc=0
best_distil_test_acc=0
gamma=.1
t_softmax=1
best_train_acc = 0.


import time
def get_hms(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return h, m, s



elapsed_time = 0
if(is_train_ref):
    for epoch in range(distil_epochs): 
        start_time = time.time()

        if epoch in distil_schedule:
            distil_lr *= gamma
            print('  ----> Epoch %d   lr %f'%(epoch,distil_lr), flush=True)


        distil_optimizer=optim.SGD(distil_model.parameters(), lr=distil_lr, momentum=0.99, weight_decay=1e-5)
        distil_tr_loss = train_pub(private_data_tensor, private_label_modified_tensor, private_label_tensor, distil_model, t_softmax,
                                   distil_optimizer, batch_size=BATCH_SIZE, alpha=args.alpha)
        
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
        print('lr %.5f | alpha %.3f epoch %d | loss %.4f | tr acc %.4f | val acc %.4f || best train acc %.4f | best val acc %.4f | best test acc %.4f'%(distil_lr, args.alpha, epoch,distil_tr_loss,tr_acc,val_acc, best_train_acc, distil_best_acc,best_distil_test_acc), flush=True)
        elapsed_time += time.time() - start_time
        print('| Elapsed time : %d hr, %02d min, %02d sec'  %(get_hms(elapsed_time)))
        savepath = last_turn_path = os.path.join(new_model_checkpoint_dir, 'epoch-{}.pt'.format(epoch))
        torch.save(distil_model.state_dict(), last_turn_path)

best_path = os.path.join(new_model_checkpoint_dir, 'best_model.pt')
torch.save(best_model.state_dict(), best_path)

writer.close()

