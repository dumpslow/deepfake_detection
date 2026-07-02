import re
import time
import torch
from torch.utils.data import DataLoader, TensorDataset, Dataset
from einops import rearrange, repeat
from torch import nn, einsum
import torch.nn as nn
import torch.nn.functional as F
from random import random, randint, choice
from vit_pytorch import ViT
import numpy as np
import os
import random
import json
from multiprocessing.pool import Pool
from functools import partial
from multiprocessing import Manager
from progress.bar import ChargingBar
from model import CrossEfficientViT
from sklearn.metrics import roc_auc_score
import uuid
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.metrics import accuracy_score
import cv2
from transforms.albu import IsotropicResize
import glob
import pandas as pd
from tqdm import tqdm
from utils import get_method, check_correct, resize, shuffle_dataset, get_n_params,check_correct0
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import lr_scheduler
import collections
from deepfakes_dataset import DeepFakesDataset
import math
import yaml
import argparse
from multiprocessing import Manager
from PIL import Image
import pandas as pd
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#BASE_DIR = '/root/autodl-tmp/base_project'
BASE_DIR = 'E:/'
DATA_DIR = os.path.join(BASE_DIR, "FaceForensics++c23_224")
TRAINING_DIR = os.path.join(DATA_DIR, "training_set")
VALIDATION_DIR = os.path.join(DATA_DIR, "validation_set")
TEST_DIR = os.path.join(DATA_DIR, "test_set")
MODELS_PATH = "E:/models"
METADATA_PATH = os.path.join(BASE_DIR, "data/metadata")
VALIDATION_LABELS_PATH = os.path.join(DATA_DIR, "dfdc_val_labels.csv")

def find_top_n_frames_with_max_average_difference(image_sequence, n=32):
    frames_array = np.asarray(image_sequence)

    frame_diff = np.diff(frames_array,axis=0)

    frame_diff_abs = np.abs(frame_diff)

    average_diff = [np.mean(frame_diff_abs_) for frame_diff_abs_ in frame_diff_abs]

    top_n_indices = np.argsort(average_diff)[-n:]

    top_n_frames = []
    for i in top_n_indices:
        top_n_frames.append(frames_array[i])


    return top_n_frames



def read_frames(video_path, train_dataset, validation_dataset, config):
    if "Original" in video_path:
        label = 0
        frame_pic = int(config['training']['real-pic'])
        #print(frame_pic)
    else:
        label = 1
        frame_pic = int(config['training']['fake-pic'])
    try:
        frames_paths = os.listdir(video_path)
    except FileNotFoundError:
        print(f"not found: {video_path}")
        return
    frames_dict = collections.defaultdict(list)

    for fname in frames_paths:
        match = re.search(r'_([0-9]+)', fname)
        if not match:
            print("error")
            continue
        frame_idx = match.group(1)
        frames_dict[frame_idx].append(fname)
    video_frames = []
    for idx, fnames in frames_dict.items():
        if len(fnames) < frame_pic-1:
            print(len(fnames))
            continue
        sorted_fnames = sorted(fnames, key=lambda x: int(re.search(r'_frame_(\d+)', x).group(1)))

        if len(sorted_fnames) > frame_pic:
            selected = random.sample(sorted_fnames, frame_pic)
        else:
            selected = sorted_fnames + [sorted_fnames[-1]] * (frame_pic - len(sorted_fnames))

        for fname in selected:
            img_path = os.path.join(video_path, fname)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    raise IOError(f"not found: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                video_frames.append(img)
            except Exception as e:
                print(f"error: {img_path}, error: {str(e)}")
                continue

    if video_frames:
        if "training_set" in video_path:
            train_dataset.append((video_frames[:frame_pic], label))
            print("train_length：{}".format(len(train_dataset)))
        elif "validation_set" in video_path:
            validation_dataset.append((video_frames[:frame_pic], label))
            print("val_length：{}".format(len(validation_dataset)))


if __name__ == "__main__":
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    parser = argparse.ArgumentParser()
    parser.add_argument('--num_epochs', default=20, type=int,
                        help='Number of training epochs.')
    parser.add_argument('--workers', default=0, type=int,
                        help='Number of data loader workers.')
    parser.add_argument('--resume', default=r'', type=str, metavar='',
                        help='Path to latest checkpoint (default: none).')
    parser.add_argument('--dataset', type=str, default='Deepfakes',
                        help="Which dataset to use")
    parser.add_argument('--max_videos', type=int, default=-1,
                        help="Maximum number of videos to use for training (default: all).")
    parser.add_argument('--config', type=str, default='configs/architecture.yaml',
                        help="Which configuration to use.")
    parser.add_argument('--efficient_net', type=int, default=0,
                        help="Which EfficientNet version to use")
    parser.add_argument('--patience', type=int, default=10,
                        help="How many epochs wait before stopping for validation loss not improving.")

    opt = parser.parse_args()

    with open(opt.config, 'r') as ymlfile:
        config = yaml.safe_load(ymlfile)
    model = CrossEfficientViT(config=config)


    optimizer = torch.optim.SGD(model.parameters(), lr=config['training']['lr'], weight_decay=config['training']['weight-decay'])

    scheduler = lr_scheduler.StepLR(optimizer, step_size=config['training']['step-size'], gamma=config['training']['gamma'], last_epoch=-1)

    starting_epoch = 0
    if os.path.exists(opt.resume):
        checkpoint = torch.load(opt.resume, map_location=device)

        new_state_dict = {}
        for k, v in checkpoint.items():
            name = k.replace('module.', '')
            new_state_dict[name] = v

        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
        starting_epoch = int(opt.resume.split("checkpoint")[1].split("_")[0]) + 1
        print(f"success: {opt.resume}")
        print(f"begin: {starting_epoch}")
        print(f"loss: {missing_keys}")
        print(f"unexpected: {unexpected_keys}")
    else:
        print("train start")

    print("Model Parameters:", get_n_params(model))

    if opt.dataset != "All":
        folders = ["Original", opt.dataset]
    else:
        #folders = ["NeuralTextures_c23"]
        folders = ["Original", "Deepfakes", "Face2Face",  "FaceSwap", "NeuralTextures"]

    sets = [TRAINING_DIR, VALIDATION_DIR]


    paths = []
    for dataset in sets:
        for folder in folders:
            subfolder = os.path.join(dataset, folder)
            s = os.listdir(subfolder)
            # random.shuffle(s,random=r)
            random.shuffle(s)
            if dataset == sets[0]:
                #s = s[:10]
                s = s[:]
            else:
                s = s[:]
            for index, video_folder_name in enumerate(s):
                if index == opt.max_videos:
                    break
                if os.path.isdir(os.path.join(subfolder, video_folder_name)):
                    paths.append(os.path.join(subfolder, video_folder_name))

    # mgr = Manager()
    # train_dataset = mgr.list()
    # validation_dataset = mgr.list()
    train_dataset = []
    validation_dataset = []
    # with Pool(processes=opt.workers) as p:
    #     with tqdm(total=len(paths)) as pbar:
    #         for v in p.imap_unordered(partial(read_frames, train_dataset=train_dataset, validation_dataset=validation_dataset, config=config),paths):
    #             pbar.update()
    for path in tqdm(paths, desc="Processing videos"):
        read_frames(path, train_dataset, validation_dataset, config)
    # train_dataset1 = [(subset, label) for subset, label in train_dataset]
    # validation_dataset1 = [(subset, label) for subset, label in validation_dataset]



    train_samples = len(train_dataset)
    print(train_samples)
    #train_dataset1 = [(sub, subset[1]) for subset in train_dataset for sub in subset[0]]
    train_dataset1 = [(sub[i], val) for sub, val in train_dataset for i in range(len(sub))]

    train_dataset1 = shuffle_dataset(train_dataset1)
    validation_samples = len(validation_dataset)
    #validation_dataset1 = [(sub, subset[1]) for subset in validation_dataset for sub in subset[0]]
    validation_dataset1 = [(sub[i], val) for sub, val in validation_dataset for i in range(len(sub))]
    validation_dataset1 = shuffle_dataset(validation_dataset1)



    # Print some useful statistics
    print("Train images:", len(train_dataset), "Validation images:", len(validation_dataset))
    print("__TRAINING STATS__")
    train_counters = collections.Counter(image[1] for image in train_dataset)
    print(train_counters)

    fake_pic = int(config['training']['fake-pic'])
    real_pic = int(config['training']['real-pic'])
    class_weights = train_counters[0]*real_pic / (train_counters[1]*fake_pic)
    print("Weights", class_weights)

    print("__VALIDATION STATS__")
    val_counters = collections.Counter(image[1] for image in validation_dataset)
    print(val_counters)
    print("___________________")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([class_weights]).to(device))

    # Create the data loaders
    validation_labels = np.asarray([row[1] for row in validation_dataset1])
    labels = np.asarray([row[1] for row in train_dataset1])

    train_dataset = DeepFakesDataset([row[0] for row in train_dataset1], labels, config['model']['image-size'], mode='train')
    del train_dataset1
    dl = torch.utils.data.DataLoader(train_dataset, batch_size=config['training']['bs'], shuffle=True, sampler=None,
                                 batch_sampler=None, num_workers=opt.workers, collate_fn=None,
                                 pin_memory=True, drop_last=True, timeout=0,
                                 worker_init_fn=None
                                 )
    del train_dataset


    validation_dataset = DeepFakesDataset([row[0] for row in validation_dataset1], validation_labels, config['model']['image-size'], mode='val')
    del validation_dataset1
    val_dl = torch.utils.data.DataLoader(validation_dataset, batch_size=config['training']['bs'], shuffle=True, sampler=None,
                                    batch_sampler=None, num_workers=opt.workers, collate_fn=None,
                                    pin_memory=True, drop_last=True, timeout=0,
                                    worker_init_fn=None
                                    )
    del validation_dataset

    model = model.to(device)

    if not os.path.exists(MODELS_PATH):
        os.makedirs(MODELS_PATH)
    results_path = os.path.join(MODELS_PATH, "training_results.csv")
    counter = 0
    not_improved_loss = 0
    previous_loss = math.inf
    for t in range(starting_epoch, opt.num_epochs + 1):

        model.train()
        if not_improved_loss == opt.patience:
            break
        counter = 0
        total_loss = 0
        total_val_loss = 0

        bar = tqdm(total=len(dl) + len(val_dl), desc=f'EPOCH #{t}', ncols=100)
        train_correct = 0
        positive = 0
        negative = 0

        epoch_start_time = time.time()

        for index, (image1,image2, labels) in enumerate(dl):
            image1 = image1.to(device)
            image2 = image2.to(device)
            labels = labels.to(device)

            image1 = image1.permute(0, 3, 1, 2)

            image2 = image2.permute(0, 3, 1, 2)

            labels = labels.unsqueeze(1)

            y_pred = model(image1,image2)

            loss = loss_fn(y_pred, labels.float())

            with torch.no_grad():
                probs = torch.sigmoid(y_pred)
                if index == 0:
                    all_train_probs = probs.cpu().detach()
                    all_train_labels = labels.cpu().detach()
                else:
                    all_train_probs = torch.cat((all_train_probs, probs.cpu().detach()))
                    all_train_labels = torch.cat((all_train_labels, labels.cpu().detach()))

            corrects, positive_class, negative_class = check_correct(y_pred, labels)

            train_correct += corrects
            positive += positive_class
            negative += negative_class


            optimizer.zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            counter += 1
            total_loss += round(loss.item(), 2)
            bar.update(1)

        epoch_end_time = time.time()
        print(f"Epoch {t} completed in {epoch_end_time - epoch_start_time:.2f} seconds.")

        train_acc = train_correct/(counter*config['training']['bs'])
        print("\nLoss: ", total_loss/counter, "Accuracy: ",train_acc ,"Train 0s: ", negative, "Train 1s:", positive)
        torch.cuda.empty_cache()

        val_counter = 0
        val_correct = 0
        val_positive = 0
        val_negative = 0



        total_loss /= counter
        model.eval()
        with torch.no_grad():
            for index, (val_image1,val_image2, val_labels) in enumerate(val_dl):
                val_image1 = val_image1.to(device)
                val_image2 = val_image2.to(device)
                val_labels = val_labels.to(device)

                val_image1 = val_image1.permute(0, 3, 1, 2)
                val_image2 = val_image2.permute(0, 3, 1, 2)

                val_labels = val_labels.unsqueeze(1)
                val_pred = model(val_image1,val_image2)
                val_loss = loss_fn(val_pred, val_labels.float())
                total_val_loss += round(val_loss.item(), 2)

                val_probs = torch.sigmoid(val_pred)
                if index == 0:
                    all_val_probs = val_probs.cpu().detach()
                    all_val_labels = val_labels.cpu().detach()
                else:
                    all_val_probs = torch.cat((all_val_probs, val_probs.cpu().detach()))
                    all_val_labels = torch.cat((all_val_labels, val_labels.cpu().detach()))

                corrects, positive_class, negative_class = check_correct(val_pred, val_labels)

                val_correct += corrects
                val_positive += positive_class
                val_negative += negative_class
                val_counter += 1
                bar.update(1)

        scheduler.step()

        train_auc = roc_auc_score(all_train_labels.numpy(), all_train_probs.numpy())
        val_auc = roc_auc_score(all_val_labels.numpy(), all_val_probs.numpy())



        total_val_loss /= val_counter

        if previous_loss <= total_val_loss:
            print("Validation loss did not improved")
            not_improved_loss += 1
        else:
            not_improved_loss = 0

        previous_loss = total_val_loss
        val_acc = val_correct/(val_counter*config['training']['bs'])
        print("#" + str(t) + "/" + str(opt.num_epochs) + " loss:" + str(total_loss) + " accuracy:" + str(train_acc)+"train_auc:" +str(train_auc) +" val_loss:" + str(total_val_loss) + " val_accuracy:" + str(val_acc) + " val_0s:" + str(val_negative) + "/" + str(np.count_nonzero(validation_labels == 0)) + " val_1s:" + str(val_positive) + "/" + str(np.count_nonzero(validation_labels == 1))+"val_auc:" +str(val_auc))


        if not os.path.exists(MODELS_PATH):
            os.makedirs(MODELS_PATH)
        if hasattr(model, 'module'):
            torch.save(model.module.state_dict(),
                       os.path.join(MODELS_PATH, "efficientnet_checkpoint" + str(t) + "_" + opt.dataset))
        else:
            torch.save(model.state_dict(),
                       os.path.join(MODELS_PATH, "efficientnet_checkpoint" + str(t) + "_" + opt.dataset))
        torch.cuda.empty_cache()
        epoch_results = {
            'epoch': t,
            'train_loss': total_loss,
            'train_acc': float(train_acc),
            'train_auc': float(train_auc),
            'val_loss': total_val_loss,
            'val_acc': float(val_acc),
            'val_auc': float(val_auc)
        }

        new_df = pd.DataFrame([epoch_results])

        try:
            header = not Path(results_path).exists()
            new_df.to_csv(results_path,
                          mode='a',
                          header=header,
                          index=False,
                          float_format='%.4f')
            print(f"save{t}to{results_path}")
        except PermissionError:
            print("error")
        except Exception as e:
            print(f"save error: {str(e)}")



