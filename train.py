
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import re
import random
import argparse
import logging
import pytz
import einops
import torch.distributed as dist
from tqdm import tqdm
from datetime import datetime
from config import misc
from colorama import Fore, Style
from torch.utils.data.distributed import DistributedSampler
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.utils import set_determinism
from monai.transforms import AsDiscrete
from monai.metrics import DiceMetric
from monai.losses import DiceCELoss
from torch.cuda.amp import GradScaler, autocast
from dataloader.load_datasets_transforms import data_loader, data_transforms
from model import get3dmodel
from lr_scheduler import LinearWarmupCosineAnnealingLR, PolynomialLRDecay
from loss.weightedDIceCELoss import weightedDiceCELoss
from loss.DiceLoss import DiceLoss

parser = argparse.ArgumentParser(description='Hyperparameters for 3D image segmentation')
## Input data hyperparameters
parser.add_argument('--root', type=str, default='', required=True, help='Root folder of all your images and labels')
parser.add_argument('--output', type=str, default='', required=True, help='Output folder for both tensorboard and the best model')
parser.add_argument('--dataset', type=str, default='', required=True, help='Dataset folder for all your datasets here')
## Input model & training hyperparameters
parser.add_argument('--network', type=str, default='', help='Network models: {CoTr, TransBTS, nnFormer, nnUNet, UNETR, UNETRPP, SwinUNETR, 3DUXNET, UXNET_EffiDec3D, EffiDec3D, SlimFormer3D, SegMamba, MambaHoME}')
parser.add_argument('--mode', type=str, default='train', help='Training or testing mode')
parser.add_argument('--pretrain', default=False, help='Have pretrained weights or not')
parser.add_argument('--pretrained_weights', default='', help='Path of pretrained weights')
parser.add_argument('--auto_resume', dest='auto_resume', action='store_true', default=True, help='Automatically load best_metric_model.pth from --output before training')
parser.add_argument('--no_auto_resume', dest='auto_resume', action='store_false', help='Disable automatic loading from --output; useful for clean hot-start runs')
parser.add_argument('--resume_from_log', action='store_true', help='Resume global/evaluation step and best Dice from output/training.log')
parser.add_argument('--batch_size', type=int, default='1', help='Batch size for subject input')
parser.add_argument('--crop_sample', type=int, default='2', help='Number of cropped sub-volumes for each subject')
parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate for training')
parser.add_argument('--optim', type=str, default='AdamW', help='Optimizer types: Adam / AdamW')
parser.add_argument('--max_iter', type=int, default=80000, help='Maximum iteration steps for training')
parser.add_argument('--eval_step', type=int, default=1000, help='Per steps to perform validation')
parser.add_argument('--in_channel', type=int, default=1, help='In_channel of input images')
parser.add_argument('--out_classes', type=int, default='2', help='Batch size for subject input')
## Efficiency hyperparameters
parser.add_argument('--gpu', type=str, default='0', help='your GPU number')
parser.add_argument('--cache_rate', type=float, default=0.1, help='Cache rate to cache your dataset into CPUs')
parser.add_argument('--num_workers', type=int, default=12, help='Number of workers')
parser.add_argument('--rank', default=0, type=int,
                        help='number of distributed processes')
parser.add_argument('--local_rank', type=int, help='local rank for dist')
parser.add_argument('--distributed', action='store_true')
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
parser.add_argument('--testrank', nargs='+', type=int, help='input a list of integers')
parser.add_argument('--amp', action='store_true', help='Enable AMP')
parser.add_argument("--lrschedule", default="warmup_cosine", type=str, help="type of learning rate scheduler: {warmup_cosine, cosine_anneal, poly, None}")
parser.add_argument('--channels', nargs='+', type=int, default=[48, 96, 192, 384], help='Encoder channels for UXNet-style EffiDec3D, e.g. --channels 48 96 192 384')
parser.add_argument('--n_decoder_channels', type=int, default=48, help='EffiDec3D decoder channels used for all decoder stages')
parser.add_argument('--resolution_factor', type=int, default=2, help='EffiDec3D resolution factor, e.g. 1/2/4/8/16')
parser.add_argument('--skip_aggregation', type=str, default='addition', choices=['addition', 'concatenation'], help='EffiDec3D skip aggregation type')
parser.add_argument('--return_boundary', action='store_true', help='Ask compatible networks to return an auxiliary boundary map during training')
parser.add_argument('--boundary_loss_weight', type=float, default=0.0, help='Weight for auxiliary boundary BCE+Dice loss; 0 disables it')
parser.add_argument('--boundary_width', type=int, default=1, help='Boundary target half-width in voxels for auxiliary boundary supervision')

args = parser.parse_args()

# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'

train_samples, valid_samples, out_classes = data_loader(args) #Training sets, validation sets, and categories

train_files = [
    {"image": image_name, "label": label_name}
    for image_name, label_name in zip(train_samples['images'], train_samples['labels']) # a list saves the training set file path
]

val_files = [
    {"image": image_name, "label": label_name}
    for image_name, label_name in zip(valid_samples['images'], valid_samples['labels']) # a list saves the validation set file path
]

train_transforms, val_transforms = data_transforms(args)

testrank=args.testrank
misc.init_distributed_mode(args)
print("args: " + str(args) + '\n')
if (args.distributed):
    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(testrank[local_rank])
    args.gpu = torch.device("cuda", testrank[local_rank])
    print('local_rank: {}'.format(args.local_rank))
    print('world size: {}'.format(args.world_size))

## set seed
set_determinism(seed=0) 
seed = args.seed + misc.get_rank() 
torch.manual_seed(seed) 
np.random.seed(seed)  
random.seed(seed)  
torch.backends.cudnn.benchmark = True

## Train Pytorch Data Loader and Caching
print('Start caching datasets!')
train_ds = CacheDataset(
    data=train_files, transform=train_transforms, cache_rate=args.cache_rate, num_workers=args.num_workers)   # memory cache
sampler = DistributedSampler(train_ds, shuffle=True)    # distributed reading of train data
batch_sampler_train = torch.utils.data.BatchSampler(
            sampler, args.batch_size, drop_last=True)   # create a batch for train data
train_loader = DataLoader(train_ds, batch_sampler=batch_sampler_train, num_workers=args.num_workers, pin_memory=True)   # dataloader

## Valid Pytorch Data Loader and Caching
val_ds = CacheDataset(
    data=val_files, transform=val_transforms, cache_rate=args.cache_rate, num_workers=args.num_workers)
val_sampler = DistributedSampler(val_ds, shuffle=False) # memory cache
batch_sampler_val = torch.utils.data.BatchSampler(
            val_sampler, 1, drop_last=False)    # create a batch 1 to reduce the probability of gpu memory overflow
val_loader = DataLoader(val_ds, batch_sampler=batch_sampler_val, num_workers=args.num_workers, pin_memory=False)

def load_state_dict_compatible(model, weights, source):
    if isinstance(weights, dict) and isinstance(weights.get('state_dict'), dict):
        weights = weights['state_dict']
    model_state = model.state_dict()
    weights_dict = {}
    skipped_shape = []
    for k, v in weights.items():
        new_k = k[len('module.'):] if k.startswith('module.') else k
        if new_k in model_state and tuple(model_state[new_k].shape) != tuple(v.shape):
            skipped_shape.append((new_k, tuple(v.shape), tuple(model_state[new_k].shape)))
            continue
        weights_dict[new_k] = v
    incompatible = model.load_state_dict(weights_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if skipped_shape:
        print(f"Compatible load from {source}: {len(skipped_shape)} shape-mismatched keys skipped.")
        print(f"Shape mismatch examples: {skipped_shape[:8]}")
    if missing:
        print(f"Compatible load from {source}: {len(missing)} missing keys initialized by current model.")
        print(f"Missing examples: {missing[:8]}")
    if unexpected:
        print(f"Compatible load from {source}: {len(unexpected)} unexpected keys ignored.")
        print(f"Unexpected examples: {unexpected[:8]}")

## Load Networks
model_kwargs = {}
if args.network in {'UXNET_EffiDec3D', '3DUXNET_EffiDec3D', 'EffiDec3D'}:
    model_kwargs.update(
        channels=args.channels,
        n_decoder_channels=args.n_decoder_channels,
        resolution_factor=args.resolution_factor,
        skip_aggregation=args.skip_aggregation,
    )
if args.return_boundary or args.boundary_loss_weight > 0:
    model_kwargs["return_boundary"] = True
model = get3dmodel(
    args.network,
    in_channel=args.in_channel,
    out_classes=args.out_classes,
    **model_kwargs,
)

if args.auto_resume and os.path.exists(os.path.join(args.output,'best_metric_model.pth')):
    print("#########pretrained best metric model load ! ! !##########")
    checkpoint_path = os.path.join(args.output,'best_metric_model.pth')
    print(checkpoint_path)
    weights=torch.load(checkpoint_path,map_location=torch.device('cuda'))
    load_state_dict_compatible(model, weights, checkpoint_path)
    # model.eval()   # Set the model to evaluation mode, disable the Dropout layer, and make BN use the running mean and variance calculated during the entire training period instead of the current batch.

model = model.to(args.gpu)
model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)  # If you have a variable that is not participating in backpropagation, set find_unused_parameters to True.
print(Fore.YELLOW + '################Chosen Network Architecture: {}'.format(args.network)  + Style.RESET_ALL)

## load pre-trained model
if args.pretrain == 'True':
    print('Pretrained weight is found! Start to load weight from: {}'.format(args.pretrained_weights))
    load_state_dict_compatible(
        model.module if hasattr(model, 'module') else model,
        torch.load(args.pretrained_weights),
        args.pretrained_weights,
    )

## Define Loss function
loss_function = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
print(Fore.GREEN + '##############Loss for training: {}'.format('DiceCELoss') + Style.RESET_ALL)

# loss_function = DiceLoss(include_background=False, to_onehot_y=True, softmax=True)
# print(Fore.GREEN + '##############Loss for training: {}'.format('DiceLoss') + Style.RESET_ALL)

# loss_function = weightedDiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
# print(Fore.GREEN + '##############Loss for training: {}'.format('weightedDiceCELoss') + Style.RESET_ALL)

## Define optimizer
if args.optim == 'AdamW':
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
elif args.optim == 'Adam':
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
elif args.optim == 'SGD':
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.99, weight_decay=1e-8)

## Cosine annealing
if args.lrschedule == "warmup_cosine":
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=args.max_iter//100, max_epochs=args.max_iter
    )
elif args.lrschedule == "cosine_anneal":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_iter)
elif args.lrschedule == "poly":
    scheduler = PolynomialLRDecay(optimizer, max_steps=args.max_iter, end_learning_rate=0.0, power=0.9)
## Learning rate adjustment strategy
else:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.9, patience=4000)    # maximizing dice, and the learning rate is reduced by 10% if there is no improvement within 5 cycles.
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.9)    # reduce the learning rate by 10% at regular intervals

iteration_based_schedulers = {"warmup_cosine", "cosine_anneal", "poly"}


def set_return_boundary(enabled: bool):
    target = model.module if hasattr(model, "module") else model
    if hasattr(target, "return_boundary"):
        target.return_boundary = enabled


def make_boundary_target(labels: torch.Tensor, num_classes: int, width: int = 1) -> torch.Tensor:
    labels = labels.long().squeeze(1)
    one_hot = F.one_hot(labels.clamp_min(0), num_classes=num_classes)
    one_hot = one_hot.permute(0, 4, 1, 2, 3).float()
    if num_classes > 1:
        one_hot = one_hot[:, 1:]

    kernel_size = max(1, int(width) * 2 + 1)
    padding = kernel_size // 2
    dilated = F.max_pool3d(one_hot, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = 1.0 - F.max_pool3d(1.0 - one_hot, kernel_size=kernel_size, stride=1, padding=padding)
    boundary = (dilated - eroded).amax(dim=1, keepdim=True)
    return boundary.clamp_(0.0, 1.0)


def boundary_aux_loss(boundary_prob: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    target = make_boundary_target(labels, out_classes, args.boundary_width).to(
        device=boundary_prob.device,
        dtype=boundary_prob.dtype,
    )
    boundary_prob = boundary_prob.clamp(1e-4, 1.0 - 1e-4)
    bce = F.binary_cross_entropy(boundary_prob, target)
    dims = tuple(range(2, boundary_prob.ndim))
    intersection = (boundary_prob * target).sum(dim=dims)
    denom = boundary_prob.sum(dim=dims) + target.sum(dim=dims)
    dice = 1.0 - ((2.0 * intersection + 1e-5) / (denom + 1e-5)).mean()
    return 0.5 * bce + 0.5 * dice

root_dir = os.path.join(args.output)
t_dir = os.path.join(root_dir, 'tensorboard')
if dist.get_rank() == 0:
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    if not os.path.exists(t_dir):
        os.makedirs(t_dir)

dist.barrier()

def read_training_log_progress(log_path):
    best_dice = 0.0
    best_step = 0
    last_step = 0
    pattern = re.compile(
        r"Current Best Avg\. Dice: ([0-9.]+) Current Avg\. Dice: ([0-9.]+) Current Step: (\d+)"
    )
    if not os.path.exists(log_path):
        return last_step, best_dice, best_step
    with open(log_path, "r", encoding="utf-8", errors="ignore") as log_file:
        for line in log_file:
            match = pattern.search(line)
            if not match:
                continue
            current_best = float(match.group(1))
            current_step = int(match.group(3))
            last_step = max(last_step, current_step)
            if current_best >= best_dice:
                best_dice = current_best
                best_step = current_step
    return last_step, best_dice, best_step

## Remove ineffective weights each time validation is performed
def delete_low_dice_models(directory, dice_val_best, threshold=0.02):
    dice_threshold = dice_val_best - threshold
    for filename in os.listdir(directory):
        if filename.startswith("dice") and filename.endswith(".pth"):
            match = re.search(r"dice(\d+\.\d+)", filename)
            if match:
                dice_score = float(match.group(1))
                file_path = os.path.join(directory, filename)
                if dice_score < dice_threshold:
                    if os.path.exists(file_path):
                        try:
                            os.remove(file_path)   
                        except FileNotFoundError:
                            logging.warning(f"File {filename} not found. Skipping deletion.")
                    else:
                        logging.warning(f"File {file_path} does not exist.")

def validation(epoch_iterator_val):
    model.eval()
    set_return_boundary(False)
    dice_vals = list()
    with torch.no_grad():
        for step, batch in enumerate(epoch_iterator_val):
            val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
            with autocast(enabled=args.amp):
                val_outputs = sliding_window_inference(val_inputs, (96,96,96), args.batch_size, model, overlap=0.5)
                
            ##  You should turn it on for wightedDiceCE Loss
            # loss_dict = loss_function(val_outputs, val_labels)  # get loss dictionary
            # loss_tuple = loss_dict[1]
            # print(f"Type of loss_dict: {type(loss_dict)}, Value of loss_dict: {loss_dict}")
            # lambda_dice = loss_tuple['lambda_dice']
            # dice_loss = loss_tuple['dice_loss']
            # lambda_ce = loss_tuple['lambda_ce']
            # ce_loss = loss_tuple['ce_loss']
            # logging.info(
            #     f'Validate Step {global_step}, lambda dice: {lambda_dice}, Dice Loss: {dice_loss.item()}, '
            #     f'lambda ce: {lambda_ce}, CE Loss: {ce_loss.item()}'
            # )
            ##  The end
            
            val_labels_list = decollate_batch(val_labels)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs)
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric(y_pred=val_output_convert, y=val_labels_convert)
            current_dice = dice_metric.aggregate().item()
            epoch_iterator_val.set_description(
                "Validate (%d / %d Steps) (dice=%2.5f)" % (global_step, len(epoch_iterator_val), current_dice)
            )
    mean_dice_val = dice_metric.aggregate().item()
    # print(mean_dice_val)
    dice_metric.reset()
    # writer.add_scalar('Validation Dice score', mean_dice_val,global_step)
    if args.return_boundary or args.boundary_loss_weight > 0:
        set_return_boundary(True)
    return mean_dice_val

## get Beijing time
beijing_tz = pytz.timezone('Asia/Shanghai')

## setting log format
logging.basicConfig(filename=os.path.join(root_dir, 'training.log'), level=logging.INFO,
                    format='%(asctime)s %(levelname)s: %(message)s', 
                    datefmt='%Y-%m-%d %H:%M:%S %Z')

## beijing time is used for each log write
logging.Formatter.converter = lambda *args: datetime.now(tz=beijing_tz).timetuple()
args_str = ", ".join(f"{key}={value}" for key, value in vars(args).items())
logging.info("setting: " + args_str)

def train(global_step, train_loader, dice_val_best, global_step_best):
    model.train()
    epoch_loss = 0
    step = 0
    epoch_iterator = tqdm(
        train_loader, desc="Training (X / X Steps) (loss=X.X)", dynamic_ncols=True
    )
    if args.amp:
        scaler = GradScaler()
    for step, batch in enumerate(epoch_iterator):
        step += 1
        x, y = (batch["image"].cuda(), batch["label"].cuda())
        # print(x.shape,y.shape)

        for param in model.parameters():
            param.grad = None
        with autocast(enabled=args.amp):
            if args.return_boundary or args.boundary_loss_weight > 0:
                set_return_boundary(True)
            model_output = model(x)
            boundary_prob = None
            if isinstance(model_output, (tuple, list)):
                logit_map = model_output[0]
                if len(model_output) > 1:
                    boundary_prob = model_output[1]
            else:
                logit_map = model_output
            total_loss = loss_function(logit_map, y)
            if args.boundary_loss_weight > 0 and boundary_prob is not None:
                total_loss = total_loss + args.boundary_loss_weight * boundary_aux_loss(boundary_prob, y)
            # total_loss, loss_dict = loss_function(logit_map, y) # You should turn it on for wightedDiceCE Loss
        if args.amp:
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            optimizer.step()

        if args.lrschedule in iteration_based_schedulers:
            scheduler.step()
        
        epoch_loss += total_loss.item()
        optimizer.zero_grad()
        current_step = global_step + 1
        epoch_iterator.set_description(
            "Training (%d / %d Steps) (loss=%2.5f)" % (current_step, max_iterations, total_loss)
        )
        if (
            current_step % eval_num == 0
        ) or current_step == max_iterations:
            epoch_iterator_val = tqdm(
                val_loader, desc="Validate (X / X Steps) (dice=X.X)", dynamic_ncols=True
            )
            dice_val = validation(epoch_iterator_val)
            epoch_loss /= step
            epoch_loss_values.append(epoch_loss)
            metric_values.append(dice_val)
            model.train()
            if args.lrschedule not in iteration_based_schedulers:
                scheduler.step(dice_val)
                            
            if dice_val > dice_val_best:
                dice_val_best = dice_val
                global_step_best = current_step
                torch.save(model.state_dict(), os.path.join(args.output,'best_metric_model.pth')) 
                print(
                    "Model Was Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {}".format(
                        dice_val_best, dice_val
                    )
                )
                logging.info(
                    "Model Was Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {} Current Step: {}".format(
                        dice_val_best, dice_val, current_step
                    )
                )
            elif dice_val > 0.9:
                torch.save(model.state_dict(), os.path.join(root_dir, "dice{}_metric_model.pth".format(dice_val)))
                print(
                    "Model Was Not Best But Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {}".format(
                        dice_val_best, dice_val
                    )
                )
                logging.info(
                    "Model Was Not Best But Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {} Current Step: {}".format(
                        dice_val_best, dice_val, current_step
                    )
                )
            else:
                print(
                    "Model Was Not Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {}".format(
                        dice_val_best, dice_val
                    )
                )
                logging.info(
                    "Model Was Not Saved ! Current Best Avg. Dice: {} Current Avg. Dice: {} Current Step: {}".format(
                        dice_val_best, dice_val, current_step
                    )
                )
            delete_low_dice_models(args.output, dice_val_best)
        # if scheduler is not None:
        #     scheduler.step()                
        # writer.add_scalar('Training Segmentation Loss', total_loss.data, global_step)
        global_step = current_step
    return global_step, dice_val_best, global_step_best


max_iterations = args.max_iter
print('Maximum Iterations for training: {}'.format(str(args.max_iter)))
eval_num = args.eval_step
post_label = AsDiscrete(to_onehot=out_classes)
post_pred = AsDiscrete(argmax=True, to_onehot=out_classes)
dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
global_step = 0
dice_val_best = 0.0
global_step_best = 0
if args.resume_from_log:
    global_step, dice_val_best, global_step_best = read_training_log_progress(
        os.path.join(root_dir, 'training.log')
    )
    logging.info(
        "resume_from_log: global_step=%s dice_val_best=%s global_step_best=%s",
        global_step,
        dice_val_best,
        global_step_best,
    )
    print(
        "Resume from log: global_step={} dice_val_best={} global_step_best={}".format(
            global_step,
            dice_val_best,
            global_step_best,
        )
    )
epoch_loss_values = []
metric_values = []
while global_step < max_iterations:
    global_step, dice_val_best, global_step_best = train(
        global_step, train_loader, dice_val_best, global_step_best
    )
