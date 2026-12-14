from models.resnet import *
from utils.util import *
from data_loader import *
from config import get_arguments
from poi_dataloader import get_cifar10_loader
from backdoor_loader import get_cifar10_backdoor_loader
from torch.distributions import Categorical

seed = 1
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

num_classes = 10
opt = get_arguments().parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu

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

    return new_soft_label

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_class = num_classes
preds = np.ones(num_class)
preds /= float(num_class)   
highest_entropy = entropy(preds) 
top1, uniform_non_top1 = get_top1(num_class, highest_entropy * opt.entropy_percentile)


def train_step_finetuing(opt, train_loader, model_ascent, optimizer, criterion, epoch):
    model_ascent.train()
    for idx, (img, target) in enumerate(train_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        target_modified = get_soft_labels(target, num_class, top1, uniform_non_top1)
        target_modified_tensor=torch.from_numpy(target_modified).type(torch.FloatTensor)

        inputs = img
        targets = target_modified_tensor
        true_targets = target

        inputs, targets, true_targets = inputs.to(device), targets.to(device), true_targets.to(device)
        inputs, targets, true_targets = torch.autograd.Variable(inputs), torch.autograd.Variable(targets), torch.autograd.Variable(true_targets)
        outputs  = model_ascent(inputs).to(device)
        
        probs = F.softmax(outputs, dim=1)
        entropy = Categorical(probs = probs).entropy()

        if(not opt.entropy_penalty): 
            loss = F.kl_div(F.log_softmax(outputs, dim=1), targets)  
        else:
            loss1 = F.kl_div(F.log_softmax(outputs, dim=1), targets)   

            loss2 = -1 * opt.alpha * torch.mean(entropy)
            loss = loss1 + loss2
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def train_step_unlearning(opt, train_loader, model_ascent, optimizer, criterion, epoch):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_ascent.train()

    for idx, (img, target) in enumerate(train_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        output = model_ascent(img)
        target = target.reshape(-1)

        loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

        optimizer.zero_grad()
        (-loss).backward()  # Gradient ascent training
        optimizer.step()

        if idx % opt.print_freq == 0:
            print('Epoch[{0}]:[{1:03}/{2:03}] '
                  'loss:{losses.val:.4f}({losses.avg:.4f})  '
                  'prec@1:{top1.val:.2f}({top1.avg:.2f})  '
                  'prec@5:{top5.val:.2f}({top5.avg:.2f})'.format(epoch, idx, len(train_loader), losses=losses, top1=top1, top5=top5))


def test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch, savedir):
    test_process = []
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_ascent.eval()

    for idx, (img, target) in enumerate(test_clean_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        with torch.no_grad():
            output = model_ascent(img)
            loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

    acc_clean = [top1.avg, top5.avg, losses.avg]

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    for idx, (img, target) in enumerate(test_bad_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        with torch.no_grad():
            output = model_ascent(img)
            loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

    acc_bd = [top1.avg, top5.avg, losses.avg]

    print('[Clean] Prec@1: {:.2f}, Loss: {:.4f}'.format(acc_clean[0], acc_clean[2]))
    print('[Bad] Prec@1: {:.2f}, Loss: {:.4f}'.format(acc_bd[0], acc_bd[2]))

    log_root = savedir + '/ABL_unlearning.csv'
    test_process.append(
        (epoch, acc_clean[0], acc_bd[0], acc_clean[2], acc_bd[2]))
    df = pd.DataFrame(test_process, columns=("Epoch", "Test_clean_acc", "Test_bad_acc",
                                             "Test_clean_loss", "Test_bad_loss"))
    df.to_csv(log_root, mode='a', index=False, encoding='utf-8')
    return acc_clean, acc_bd


def train(opt):
    print('----------- Network Initialization --------------')
    if opt.backdoor == 'badnets':
        savedir = "./save/{}/{}_poisonrate{}%_{}_from{}_to_{}_entropy_percentile{}".format('HAMP', opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel, opt.entropy_percentile)
    else:
        savedir = "./save/{}/{}_poisonrate{}%_padding{}".format('HAMP', opt.backdoor, opt.inject_portion * 100, opt.padding)  

    if opt.backdoor == 'badnets':
        loaddir = "./save/{}_poisonrate{}%_{}_from{}_to_{}".format(opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    else:
        loaddir = "./save/{}_poisonrate{}%".format(opt.backdoor, opt.inject_portion * 100)  

    if not os.path.exists(savedir):
        os.makedirs(savedir)
    
    model_ascent = ResNet18(num_classes=opt.num_class)
    model_path = os.path.join(loaddir, 'Resnet18-isolation_19.pth')
    print('Loading Model from {}'.format(model_path))

    model_ascent.load_state_dict(torch.load(model_path))
    model_ascent.to(opt.device)
    print('Finish loading ascent model...')

    optimizer = torch.optim.SGD(model_ascent.parameters(),
                                lr=opt.lr,
                                momentum=opt.momentum,
                                weight_decay=opt.weight_decay,
                                nesterov=True)

    if opt.cuda:
        criterion = nn.CrossEntropyLoss().cuda()
    else:
        criterion = nn.CrossEntropyLoss()

    if(opt.backdoor == 'badnets') and (opt.borilabel == -1):
        ratio = opt.inject_portion * 0.1
    else:
        ratio = opt.inject_portion * 0.01
    
    print('----------- Data Initialization --------------')
    if opt.backdoor == 'lc':
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, ratio * 100, opt.backdoor, opt.inject_portion * 100)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, opt.inject_portion * 100)
        
    else:
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    
    data_path_isolation = os.path.join(opt.isolate_data_root, path_isolation)
    data_path_other = os.path.join(opt.isolate_data_root, path_other)

    tf_compose_finetuning = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=opt.padding),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        Cutout(1, 3)
    ])

    tf_compose_unlearning = transforms.Compose([
        transforms.ToTensor()
    ])

    isolate_poisoned_data = np.load(data_path_isolation, allow_pickle=True)
    poisoned_data_tf = Dataset_npy(full_dataset=isolate_poisoned_data, transform=tf_compose_unlearning)
    isolate_poisoned_data_loader = DataLoader(dataset=poisoned_data_tf,
                                      batch_size=opt.batch_size,
                                      shuffle=True,
                                      )

    isolate_other_data = np.load(data_path_other, allow_pickle=True)
    isolate_other_data_tf = Dataset_npy(full_dataset=isolate_other_data, transform=tf_compose_finetuning)
    isolate_other_data_loader = DataLoader(dataset=isolate_other_data_tf,
                                              batch_size=opt.batch_size,
                                              shuffle=True,
                                              )


    if opt.backdoor == 'badnets':
        from poi_dataloader import get_cifar10_loader
        if opt.badnetsway == '1way':
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=1)
        elif opt.badnetsway == '3way':
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=3)
        else:
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=-1)

    else:
        from LC_dataloader import get_cifar10_loader
        poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, target_class = 0)
    
    if opt.borilabel == -1:
        bmethod = 'all'
    else:
        bmethod = 'one'
    if opt.backdoor == 'badnets':
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, source_class=opt.borilabel, badnets = opt.badnetsway, lc = False, method=bmethod)
    else:
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, badnets = 'none', lc = True)

    if opt.finetuning_ascent_model == True:

        print('----------- Finetuning isolation model --------------')
        for epoch in range(0, opt.finetuning_epochs):
            learning_rate_finetuning(optimizer, epoch, opt)
            train_step_finetuing(opt, isolate_other_data_loader, model_ascent, optimizer, criterion,
                             epoch + 1)
            test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch + 1, savedir)
            model_name = "Resnet18-unlearning_{}.pth".format(epoch)
            torch.save(model_ascent.state_dict(), os.path.join(savedir, model_name))

    print('----------- Model unlearning --------------')
    for epoch in range(0, opt.unlearning_epochs):
        learning_rate_unlearning(optimizer, epoch, opt)
        if epoch == 0:
            test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch, savedir)
        else:
            train_step_unlearning(opt, isolate_poisoned_data_loader, model_ascent, optimizer, criterion, epoch + 1)

        print('testing the ascended model......')
        acc_clean, acc_bad = test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch + 1, savedir)
        model_name = "Resnet18-unlearning_{}.pth".format(epoch + opt.finetuning_epochs)
        torch.save(model_ascent.state_dict(), os.path.join(savedir, model_name))
    torch.save(model_ascent.state_dict(), './save/Resnet18-unlearning_last_{}.pth'.format(opt.Defense))

def learning_rate_finetuning(optimizer, epoch, opt):
    if epoch < 40:
        lr = opt.lr_finetuning_init
    elif epoch < 60:
        lr = 0.01
    else:
        lr = 0.001
    print('epoch: {}  lr: {:.4f}'.format(epoch, lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def learning_rate_unlearning(optimizer, epoch, opt):
    if epoch < opt.unlearning_epochs:
        lr = 0.0005
    else:
        lr = 0.0001
    print('epoch: {}  lr: {:.4f}'.format(epoch, lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def save_checkpoint(state, epoch, is_best, opt):
    if is_best:
        filepath = os.path.join(opt.unlearning_root, opt.model_name + r'-unlearning_epochs{}.tar'.format(epoch))
        torch.save(state, filepath)
    print('[info] Finish saving the model')

def main():

    train(opt)

if (__name__ == '__main__'):
    main()