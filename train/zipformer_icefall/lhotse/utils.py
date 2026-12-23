import random

import torch


def fix_random_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
