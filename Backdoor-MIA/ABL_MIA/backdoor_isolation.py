from models.resnet import *
from utils.util import *
from data_loader import *
from torch.utils.data import DataLoader
from config import get_arguments
from tqdm import tqdm
from backdoor_loader import get_cifar10_backdoor_loader

def compute_loss_value(opt, poisoned_data, model_ascent):
    if opt.cuda: 
        criterion = nn.CrossEntropyLoss().cuda()
    else:
        criterion = nn.CrossEntropyLoss()
    model_ascent.eval()
    losses_record = []

    example_data_loader = DataLoader(dataset=poisoned_data,
                                        batch_size=1,
                                        shuffle=False,
                                        )

    for idx, (img, target) in tqdm(enumerate(example_data_loader, start=0)):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        with torch.no_grad():
            output = model_ascent(img)
            loss = criterion(output, target)
        losses_record.append(loss.item())
    losses_idx = np.argsort(np.array(losses_record))   # get the index of examples by loss value in ascending order

    losses_record_arr = np.array(losses_record)
    print('Top ten loss value:', losses_record_arr[losses_idx[:10]])
    return losses_idx

def isolate_data(opt, poisoned_data, losses_idx):
    other_examples = []
    isolation_examples = []
    cnt = 0

    if(opt.backdoor == 'badnets') and (opt.borilabel == -1):
        ratio = opt.inject_portion * 0.1
    else:
        ratio = opt.inject_portion * 0.01

    example_data_loader = DataLoader(dataset=poisoned_data,
                                        batch_size=1,
                                        shuffle=False,
                                        )

    perm = losses_idx[0: int(len(losses_idx) * ratio)]
    for idx, (img, target) in tqdm(enumerate(example_data_loader, start=0)):
        img = img.squeeze()

        img = np.transpose((img * 255).cpu().numpy(), (1, 2, 0)).astype('uint8')
        target = target.cpu().numpy()
        if idx in perm:
            isolation_examples.append((img, target))
            cnt += 1
        else:
            other_examples.append((img, target))

    if opt.backdoor == 'lc':
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, ratio * 100, opt.backdoor, opt.inject_portion * 100)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, opt.inject_portion * 100)
        
    else:
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    if opt.save:
        data_path_isolation = os.path.join(opt.isolate_data_root, path_isolation)
        data_path_other = os.path.join(opt.isolate_data_root, path_other)

        if os.path.exists(data_path_isolation):
            raise ValueError('isolation data already exists')
        else:

            np.save(data_path_isolation, isolation_examples)
            np.save(data_path_other, other_examples)

    print('Finish collecting {} isolation examples: '.format(len(isolation_examples)))
    print('Finish collecting {} other examples: '.format(len(other_examples)))


def train_step(opt, train_loader, model_ascent, optimizer, criterion, epoch):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    model_ascent.train()
    for idx, (img, target) in enumerate(train_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        if opt.gradient_ascent_type == 'LGA':
            output = model_ascent(img)
            loss = criterion(output, target)
            loss_ascent = torch.sign(loss - opt.gamma) * loss

        elif opt.gradient_ascent_type == 'Flooding':
            output = model_ascent(img)

            loss = criterion(output, target)

            loss_ascent = (loss - opt.flooding).abs() + opt.flooding
        else:
            raise NotImplementedError

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss_ascent.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

        optimizer.zero_grad()
        loss_ascent.backward()
        optimizer.step()

        if idx % opt.print_freq == 0:
            print('Epoch[{0}]:[{1:03}/{2:03}] '
                  'Loss:{losses.val:.4f}({losses.avg:.4f})  '
                  'Prec@1:{top1.val:.2f}({top1.avg:.2f})  '
                  'Prec@5:{top5.val:.2f}({top5.avg:.2f})'.format(epoch, idx, len(train_loader), losses=losses, top1=top1, top5=top5))


def test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch):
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


    if epoch < opt.tuning_epochs + 1:
        log_root = opt.log_root + '/ABL_results_tuning_epochs.csv'
        test_process.append(
            (epoch, acc_clean[0], acc_bd[0], acc_clean[2], acc_bd[2]))
        df = pd.DataFrame(test_process, columns=("Epoch", "Test_clean_acc", "Test_bad_acc",
                                                 "Test_clean_loss", "Test_bad_loss"))
        df.to_csv(log_root, mode='a', index=False, encoding='utf-8')

    return acc_clean, acc_bd


def train(opt):
    print('----------- Network Initialization --------------')
    model_ascent = ResNet18(num_classes=opt.num_class)
    model_ascent.to(opt.device)
    print('finished model init...')
    optimizer = torch.optim.SGD(model_ascent.parameters(),
                                lr=opt.lr,
                                momentum=opt.momentum,
                                weight_decay=opt.weight_decay,
                                nesterov=True)
    if opt.cuda:
        criterion = nn.CrossEntropyLoss().cuda()
    else:
        criterion = nn.CrossEntropyLoss()

    print('----------- Data Initialization --------------')

    if opt.backdoor == 'badnets':
        from poi_dataloader import get_cifar10_loader
        if opt.badnetsway == '1way':
            print("Loading badnets in 1way......")
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=1)
        elif opt.badnetsway == '3way':
            print("Loading badnets in 3way......")
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=3)
        else:
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=-1)

    else:
        from LC_dataloader import get_cifar10_loader
        print("Loading lc......")
        poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, target_class = 0)
    
    if opt.borilabel == -1:
        bmethod = 'all'
    else:
        bmethod = 'one'

    if opt.backdoor == 'badnets':
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, source_class=opt.borilabel, badnets = opt.badnetsway, lc = False, method=bmethod)
    else:
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, badnets = 'none', lc = True)


    if opt.backdoor == 'badnets':
        savedir = "./save/{}_poisonrate{}%_{}_from{}_to_{}".format(opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    else:
        savedir = "./save/{}_poisonrate{}%".format(opt.backdoor, opt.inject_portion * 100)  

    if not os.path.exists(savedir):
        os.makedirs(savedir)

    print('----------- Train Initialization --------------')
    for epoch in range(0, opt.tuning_epochs):

        adjust_learning_rate(optimizer, epoch, opt)
        if epoch == 0:

            test(opt, test_clean_loader, test_bad_loader, model_ascent,
                                         criterion, epoch + 1)
        train_step(opt, poisoned_data_loader, model_ascent, optimizer, criterion, epoch + 1)
        print('testing the ascended model......')
        acc_clean, acc_bad = test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch + 1)
        model_name = "Resnet18-isolation_{}.pth".format(epoch)
        torch.save(model_ascent.state_dict(), os.path.join(savedir, model_name))
    return poisoned_data, model_ascent

def adjust_learning_rate(optimizer, epoch, opt):
    if epoch < opt.tuning_epochs:
        lr = opt.lr
    else:
        lr = 0.01
    print('epoch: {}  lr: {:.4f}'.format(epoch, lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def save_checkpoint(state, epoch, is_best, opt):
    if opt.backdoor == 'badnets':
        savedir = "./save/{}_poisonrate{}%_{}_from{}_to_{}".format(opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    else:
        savedir = "./save/{}_poisonrate{}%".format(opt.backdoor, opt.inject_portion * 100)  

    if not os.path.exists(savedir):
        os.makedirs(savedir)
            
    if is_best:
        filepath = os.path.join(savedir, opt.model_name + r'-tuning_epochs{}.tar'.format(epoch))
        torch.save(state, filepath)
    print('[info] Finish saving the model')

def main():
    print('----------- Train isolated model -----------')
    opt = get_arguments().parse_args()
    poisoned_data, ascent_model = train(opt)

    print('----------- Calculate loss value per example -----------')
    losses_idx = compute_loss_value(opt, poisoned_data, ascent_model)

    print('----------- Collect isolation data -----------')
    isolate_data(opt, poisoned_data, losses_idx)

if (__name__ == '__main__'):
    main()



