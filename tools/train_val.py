import os   #创建、删除、打开文件
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数
import sys  #python解释器和环境交互模块
import torch



BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 获取当前文件所在的目录路径
ROOT_DIR = os.path.dirname(BASE_DIR) # 获取当前文件所在目录的上一级目录路径
sys.path.append(ROOT_DIR) # 将上一级目录路径添加到系统路径中，方便寻找模块

from torch.utils.data import DataLoader
from lib.datasets.kitti import KITTI

import yaml  #yaml模块是一个Python库，用于解析和生成YAML格式的数据。YAML是一种轻量级的数据序列化格式，常用于配置文件、数据交换等场景
import logging #日志
import argparse #处理命令行参数的标准库

from lib.helpers.dataloader_helper import build_dataloader #数据加载器函数
from lib.helpers.model_helper import build_model #用于构建模型的函数
from lib.helpers.optimizer_helper import build_optimizer #用于构建优化器的函数
from lib.helpers.scheduler_helper import build_lr_scheduler #用于构建学习率调度器的函数
from lib.helpers.trainer_helper import Trainer #一个训练器类用于进行模型的训练
from lib.helpers.tester_helper import Tester #一个测试器类用于进行模型的测试


parser = argparse.ArgumentParser(description='implementation of DID-M3D')  #用argparse模块来解析命令行参数（创建解析器）
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true', help='evaluate model on validation set')  #添加参数
parser.add_argument('--config', type=str, default='experiments/config.yaml')
parser.add_argument('--test', dest='test', action='store_true', help='test model on test set')
parser.add_argument('--test3', dest='test3', action='store_true', help='test3 model on test set')
args = parser.parse_args() #解析参数

def create_logger(log_file):   #日志记录器
    log_format = '%(asctime)s  %(levelname)5s  %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_format, filename=log_file)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(log_format))
    logging.getLogger(__name__).addHandler(console)
    return logging.getLogger(__name__)


def main(): #主函数
    # load cfg
    assert (os.path.exists(args.config))  #断言，真继续运行；config配置文件
    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)  #yaml.load解析kitti.yaml文件并将解析结果储存在cfg变量中
    os.makedirs(cfg['trainer']['log_dir'], exist_ok=True)  # os模块的一个函数，创建目录，确保写入日志文件之前日志目录已存在
    logger = create_logger(os.path.join(cfg['trainer']['log_dir'], 'train.log')) #日志记录器

    # 启用 cuDNN benchmark
    torch.backends.cudnn.benchmark = True

    #  build dataloader
    train_loader, val_loader, test_loader = build_dataloader(cfg['dataset'])  #训练集和验证集的数据加载器，

    # build model
    model = build_model(cfg['model'], train_loader.dataset.cls_mean_size)  #model是DID类的一个实例

    # evaluation mode
    if args.evaluate:
        tester = Tester(cfg['tester'], cfg['dataset'], model, val_loader, logger)
        tester.test()
        return

    weights, biases = [], []  #初始化列表，储存神经网络层的权重和偏置
    for name, param in model.named_parameters():
        if 'bias' in name:
            biases += [param]
        else:
            weights += [param]

    parameters = [{'params': biases, 'weight_decay': 0},
                  {'params': weights, 'weight_decay': cfg['optimizer']['weight_decay']}]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['optimizer']['lr'],betas=(0.9, 0.999), eps=1e-08)

    #  build optimizer
    # optimizer = build_optimizer(cfg['optimizer'], model)    #优化器

    # build lr & bnm scheduler
    lr_scheduler, warmup_lr_scheduler = build_lr_scheduler(cfg['lr_scheduler'], optimizer, last_epoch=-1)  #学习率、预热学习率

###############差分学习率###############

    trainer = Trainer(cfg=cfg,
                      model=model,
                      optimizer=optimizer,
                      train_loader=train_loader,
                      test_loader=val_loader,
                      lr_scheduler=lr_scheduler,
                      warmup_lr_scheduler=warmup_lr_scheduler,
                      logger=logger)
    trainer.train()


if __name__ == '__main__':#入口，这句话后面的函数只能在直接运行这个脚本时才会执行。
    main()