"""Training options and real-anomaly supervision shared by the four ArcAD entry points."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision import transforms


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def add_split_options(parser, split_dir='./splits'):
    split_options = parser.add_mutually_exclusive_group()
    split_options.add_argument('--split_dir', default=split_dir,
                               help='Directory containing the public split subdirectories')
    split_options.add_argument('--native_split', dest='split_dir', action='store_const', const=None, default=argparse.SUPPRESS,
                               help='Read the prepared dataset layout or its local split JSONs')


def add_training_options(parser, *, split_dir='./splits', iters=10000, tau=0.05,
                         focal_gamma=2.0, noise_std=0.015, train_mask_interpolation='bilinear'):
    add_split_options(parser, split_dir)
    parser.add_argument('--iters', type=positive_int, default=iters)
    parser.add_argument('--tau', type=float, default=tau)
    parser.add_argument('--focal_alpha', type=float, default=0.75)
    parser.add_argument('--focal_gamma', type=float, default=focal_gamma)
    parser.add_argument('--noise_std', type=float, default=noise_std)
    parser.add_argument('--num_candidates', type=positive_int, default=5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--train_mask_interpolation', choices=('bilinear', 'nearest'),
                        default=train_mask_interpolation)
    parser.add_argument('--mask_classifier', action='store_true', default=True, help=argparse.SUPPRESS)


def get_train_mask_transform(image_size, crop_size, test_transform, interpolation):
    if interpolation == 'bilinear':
        return test_transform
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
    ])


def masked_real_anomaly_loss(spatial_tokens, masks, discriminator, criterion):
    """Apply the real-anomaly focal loss only to patches inside the defect mask."""
    batch, token_count, channels = spatial_tokens.shape
    side = math.isqrt(token_count)
    if not side or side * side != token_count or masks.ndim != 4 or masks.shape[:2] != (batch, 1):
        raise ValueError('Expected a square patch grid and one mask per image')
    selected = F.adaptive_max_pool2d(masks, (side, side)).reshape(-1) > 0
    features = spatial_tokens.reshape(-1, channels)[selected]
    if features.shape[0] == 0:
        return features.sum()

    # Use running BatchNorm statistics for one patch while retaining its gradient.
    singleton = features.shape[0] == 1 and discriminator.training
    if singleton:
        discriminator.eval()
    try:
        scores = discriminator(F.normalize(features, dim=1))
    finally:
        if singleton:
            discriminator.train()
    return criterion(scores, torch.ones_like(scores))


def save_weights(args, step, model, discriminator, learner):
    directory = Path(args.save_dir) / args.save_name
    final = step == args.iters
    suffix = 'final' if final else 'latest'
    torch.save(model.state_dict(), directory / ('model.pth' if final else 'model_latest.pth'))
    torch.save(discriminator.state_dict(), directory / f'discriminator_{suffix}.pth')
    torch.save(learner.state_dict(), directory / f'learner_{suffix}.pth')
    torch.save(dict(vars(args), step=step, num_prototypes=learner.K), directory / f'metadata_{suffix}.pt')
