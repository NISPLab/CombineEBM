import sys
from models import resnet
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

sys.path.insert(0,'./util/')

parser = argparse.ArgumentParser()   
parser.add_argument('--isTrain', type=int, default = 0)
parser.add_argument('--train_size', type=int, default=10000)
parser.add_argument('--distill_lr', type=float, default=0.5, help='lr for hamp training') 
parser.add_argument('--entropy_percentile', type=float, default=0.95, help="gamma parameter in hamp")
parser.add_argument('--entropy_penalty', type=int, default=0, help='flag to indicate whether to use regularization or not')
parser.add_argument('--alpha', type=float, default=1., help='alpha parameter in hamp')
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--model_save_tag', type=str, default='0', help='a tag to be appended to the saved model path')
parser.add_argument('--Denfense_way', type=str, default='none', help='Way to Defense Adversial Attack')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
from purchase_normal_train import *
from purchase_private_train import *
from purchase_attack_train import *
from purchase_util import *

seed = 1
np.random.seed(seed)
float_formatter = "{:.4f}".format
np.set_printoptions(formatter={'float_kind':float_formatter})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


new_model_checkpoint_dir='./hamp-entropyPert-{}-trainSize-{}-w-entropyReg-alpha-{}-Defense-{}'.format(str(args.entropy_percentile).replace('.', '') , str(args.train_size), str(args.alpha).replace('.', '-'), str(args.Denfense_way)  )
if(not os.path.exists(new_model_checkpoint_dir)):
    try:
        os.mkdir(new_model_checkpoint_dir)
    except:
        print('folder exists already')

from torch.utils.tensorboard import SummaryWriter
log_dir = './logs2ATHAMP/{}'.format(new_model_checkpoint_dir)
writer = SummaryWriter(log_dir=log_dir)

is_train_ref = args.isTrain 
BATCH_SIZE =64 
private_data_len= int(args.train_size * 0.9)

ref_data_len = 0
te_len= int(args.train_size * 0.1)
val_len=int(args.train_size * 0.1)

attack_tr_len=private_data_len
attack_te_len=0 
num_epochs=100

distil_epochs=200
tr_frac=0.45  
val_frac=0.05  
te_frac=0.5 

mean = (0.4914, 0.4822, 0.4465)
std = (0.2023, 0.1994, 0.2010)

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])
transform_test = transforms.Compose([
    transforms.ToTensor()
])

dataloader = datasets.CIFAR10
num_classes = 10

trainset = dataloader(root='./data', train=True, download=True, transform=transform_train)
testset = dataloader(root='./data', train=False, download=True, transform=transform_test)


X = []
Y = []
for item in trainset: 
    X.append( item[0].numpy() )
    Y.append( item[1]  )
for item in testset:
    X.append( item[0].numpy() )
    Y.append( item[1]  )
X = np.asarray(X)
Y = np.asarray(Y)

print("loading data")
print('total data len: ',len(X), flush=True)
print(X.shape, Y.shape)


private_data=X[:private_data_len]
private_label=Y[:private_data_len]

ref_data=X[private_data_len : (private_data_len + ref_data_len)]
ref_label=Y[private_data_len : (private_data_len + ref_data_len)]

val_data=X[(private_data_len + ref_data_len):(private_data_len + ref_data_len + val_len)]
val_label=Y[(private_data_len + ref_data_len):(private_data_len + ref_data_len + val_len)]

te_data = X[50000:60000]
te_label = Y[50000:60000]

attack_te_data=X[(private_data_len + ref_data_len + val_len+ te_len):(private_data_len + ref_data_len + val_len+ te_len + attack_te_len)]
attack_te_label=Y[(private_data_len + ref_data_len + val_len+ te_len):(private_data_len + ref_data_len + val_len+ te_len + attack_te_len)]

attack_tr_data=X[(private_data_len + ref_data_len + val_len+ te_len + attack_te_len):(private_data_len + ref_data_len + val_len+ te_len + attack_te_len + attack_tr_len)]
attack_tr_label=Y[(private_data_len + ref_data_len + val_len+ te_len + attack_te_len):(private_data_len + ref_data_len + val_len+ te_len + attack_te_len + attack_tr_len)]

remaining_data=X[(private_data_len + ref_data_len + val_len+ te_len + attack_te_len + attack_tr_len):]
remaining_label=Y[(private_data_len + ref_data_len + val_len+ te_len + attack_te_len + attack_tr_len):]

private_data_tensor=torch.from_numpy(private_data).type(torch.FloatTensor)
private_label_tensor=torch.from_numpy(private_label).type(torch.LongTensor)


ref_indices=np.arange((ref_data_len))
ref_data_tensor=torch.from_numpy(ref_data).type(torch.FloatTensor)
ref_label_tensor=torch.from_numpy(ref_label).type(torch.LongTensor)

mia_train_members_data_tensor=private_data_tensor[:int(tr_frac*private_data_len)]
mia_train_members_label_tensor=private_label_tensor[:int(tr_frac*private_data_len)]

mia_val_members_data_tensor=private_data_tensor[int(tr_frac*private_data_len):int((tr_frac+val_frac)*private_data_len)]
mia_val_members_label_tensor=private_label_tensor[int(tr_frac*private_data_len):int((tr_frac+val_frac)*private_data_len)]

mia_test_members_data_tensor=private_data_tensor[int((tr_frac+val_frac)*private_data_len):]
mia_test_members_label_tensor=private_label_tensor[int((tr_frac+val_frac)*private_data_len):]

attack_tr_data_tensors = torch.from_numpy(attack_tr_data).type(torch.FloatTensor)
attack_tr_label_tensors = torch.from_numpy(attack_tr_label).type(torch.LongTensor)

mia_train_nonmembers_data_tensor = attack_tr_data_tensors[:int(tr_frac*private_data_len)]
mia_train_nonmembers_label_tensor = attack_tr_label_tensors[:int(tr_frac*private_data_len)]

mia_val_nonmembers_data_tensor = attack_tr_data_tensors[int(tr_frac*private_data_len):int((tr_frac+val_frac)*private_data_len)]
mia_val_nonmembers_label_tensor = attack_tr_label_tensors[int(tr_frac*private_data_len):int((tr_frac+val_frac)*private_data_len)]

mia_test_nonmembers_data_tensor = attack_tr_data_tensors[int((tr_frac+val_frac)*private_data_len):]
mia_test_nonmembers_label_tensor = attack_tr_label_tensors[int((tr_frac+val_frac)*private_data_len):]

attack_te_data_tensor=torch.from_numpy(attack_te_data).type(torch.FloatTensor)
attack_te_label_tensor=torch.from_numpy(attack_te_label).type(torch.LongTensor)

val_data_tensor=torch.from_numpy(val_data).type(torch.FloatTensor)
val_label_tensor=torch.from_numpy(val_label).type(torch.LongTensor)

te_data_tensor=torch.from_numpy(te_data).type(torch.FloatTensor)
te_label_tensor=torch.from_numpy(te_label).type(torch.LongTensor)
 

learning_rate = 0.1
epsilon = 0.0314
k = 7
step_size = 0.00784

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
            x = x.detach() + step_size * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - epsilon), x_natural + epsilon)
            x = torch.clamp(x, 0, 1)
        return x

beta = 6
class TRADESAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.step_size = step_size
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
            x_adv = x_adv.detach() + self.step_size * torch.sign(grad.detach())           
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        
        return x_adv


beta_2 = 6
class MARTAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.step_size = step_size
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
            x_adv = x_adv.detach() + self.step_size * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv


print('tr len %d | mia_members tr %d val %d te %d | mia_nonmembers tr %d val %d te %d | ref len %d | val len %d | test len %d | attack tr len %d | remaining data len %d'%
      (len(private_data_tensor),len(mia_train_members_data_tensor),len(mia_val_members_data_tensor),len(mia_test_members_data_tensor),
       len(mia_train_nonmembers_data_tensor), len(mia_val_nonmembers_data_tensor),len(mia_test_nonmembers_data_tensor),
       len(ref_data_tensor),len(val_data_tensor),len(te_data_tensor),len(attack_tr_data_tensors), len(remaining_data)), flush=True)

model = resnet.ResNet18(num_classes=10)

def train_pub(train_data, labels, true_labels, model, t_softmax, optimizer, num_batchs=999999, batch_size=16, alpha=0.05, adversary=LinfPGDAttack(model)):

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

        if (args.Denfense_way != 'none'):
            inputs_adv = adversary.perturb(inputs, true_targets)
            inputs_adv = inputs_adv.to(device)
            inputs_adv = torch.autograd.Variable(inputs_adv)

            outputs_adv = model(inputs_adv)

        if(args.Denfense_way == 'none'):
            if(not args.entropy_penalty): 
                loss = F.kl_div(F.log_softmax(outputs, dim=1), targets)  
            else:
                loss1 = F.kl_div(F.log_softmax(outputs, dim=1), targets )   
                loss2 = -1 * alpha * torch.mean(entropy)
                loss = loss1 + loss2

        elif(args.Denfense_way == 'AT'):
            if(not args.entropy_penalty): 
                loss = F.kl_div(F.log_softmax(outputs_adv, dim=1), targets)  
            else:
                loss1 = F.kl_div(F.log_softmax(outputs_adv, dim=1), targets)   
                loss2 = -1 * alpha * torch.mean(entropy)
                loss = loss1 + loss2

        elif(args.Denfense_way == 'TRADES'):
            if(not args.entropy_penalty): 
                loss = F.kl_div(F.log_softmax(outputs_adv, dim=1), targets)  
            else:
                loss1 = F.kl_div(F.log_softmax(outputs, dim=1), targets)
                loss2 = (1.0 / batch_size) * F.kl_div(F.log_softmax(outputs_adv, dim=1), F.softmax(outputs, dim=1))
                loss3 = -1 * alpha * torch.mean(entropy)
                loss = loss1 + beta * loss2 + loss3

        elif(args.Denfense_way == 'MART'):
            if(not args.entropy_penalty): 
                loss = F.kl_div(F.log_softmax(outputs_adv, dim=1), targets)  
            else:
                adv_probs = F.softmax(outputs_adv, dim=1)
                loss1 = F.kl_div(F.log_softmax(outputs_adv, dim=1), targets)
                nat_probs = F.softmax(outputs, dim=1)
                true_probs = torch.gather(nat_probs, 1, (true_targets.unsqueeze(1)).long()).squeeze()
                loss2 = (1.0 / batch_size) * torch.sum(
                    torch.sum(F.kl_div(torch.log(adv_probs + 1e-12), nat_probs, reduction='none'), dim=1) * (1.0000001 - true_probs))
                loss3 = -1 * alpha * torch.mean(entropy)

                loss = loss1 + beta_2 *loss2 + loss3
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

top1, uniform_non_top1 = get_top1(num_class, highest_entropy*args.entropy_percentile)
print("Highest entropy {:.4f} | entropy_percentile {:.4f} | entropy threshold {:.4f}".format(highest_entropy , args.entropy_percentile, highest_entropy*args.entropy_percentile))
private_label_modified = get_soft_labels(private_label, num_class, top1, uniform_non_top1)
private_label_modified_tensor=torch.from_numpy(private_label_modified).type(torch.FloatTensor)

num_classes = 10
model = resnet.ResNet18(num_classes=num_classes)
distil_model = model.to(device)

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


        model_copied = copy.deepcopy(distil_model)
        

        if(args.Denfense_way == 'AT') or (args.Denfense_way == 'none'):
            adversary = LinfPGDAttack(model_copied)
        elif(args.Denfense_way == 'TRADES'):
            adversary = TRADESAttack(model_copied)
        elif(args.Denfense_way == 'MART'):
            adversary = MARTAttack(model_copied)
    
        distil_optimizer=optim.SGD(distil_model.parameters(), lr=distil_lr, momentum=0.99, weight_decay=1e-5)
        distil_tr_loss = train_pub(private_data_tensor, private_label_modified_tensor, private_label_tensor, distil_model, t_softmax,
                                   distil_optimizer, batch_size=BATCH_SIZE, alpha=args.alpha, adversary=adversary)
        
        writer.add_scalar('dis_tr_loss', distil_tr_loss, epoch)

        tr_loss,tr_acc = test(private_data_tensor, private_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

        writer.add_scalar('tr_loss', tr_loss, epoch)
        writer.add_scalar('tr_acc', tr_acc, epoch)
        
        val_loss,val_acc = test(val_data_tensor, val_label_tensor, distil_model, distil_test_criterion, use_cuda, device=device)

        writer.add_scalar('val_loss', val_loss, epoch)
        writer.add_scalar('val_acc', val_acc, epoch)

        best_model = distil_model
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

best_path = os.path.join(new_model_checkpoint_dir, 'best_model.pt')
torch.save(best_model.state_dict(), best_path)

last_turn_model = distil_model
last_turn_path = os.path.join(new_model_checkpoint_dir, 'last_turn_model.pt')
torch.save(last_turn_model.state_dict(), last_turn_path)

writer.close()

