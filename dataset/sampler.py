import torch
from torch.utils.data import ConcatDataset, Sampler


class RandomConcatSampler(Sampler):
    """Scene-balanced sampling of a ConcatDataset of per-scene datasets, as LoFTR and EfficientLoFTR train on MegaDepth
    (TRAINER.DATA_SAMPLER = 'scene_balance'): every epoch draws n_samples_per_subset items from each sub-dataset (one
    MegaDepth index file: a scene and an overlap range), so a scene weighs the same however many pairs it has, and the
    draw changes from epoch to epoch. Empty sub-datasets (e.g. scenes in the ignore list) are skipped.

    Build it once for the whole training, as Lightning does with the train dataloader by default: its generator carries
    on from epoch to epoch, while a new sampler with the same seed would replay the first epoch's draw.
    """

    def __init__(self, data_source, n_samples_per_subset, subset_replacement=True, shuffle=True, repeat=1, seed=None):
        if not isinstance(data_source, ConcatDataset):
            raise TypeError(f'data_source should be a ConcatDataset, got {type(data_source)}')
        assert n_samples_per_subset >= 1 and repeat >= 1
        self.n_samples_per_subset = n_samples_per_subset
        self.subset_replacement = subset_replacement
        self.shuffle = shuffle
        self.repeat = repeat
        ends = data_source.cumulative_sizes
        self.ranges = [(lo, hi) for lo, hi in zip([0] + ends[:-1], ends) if hi > lo]  # [low, high) of each non-empty subset
        if seed is None:  # from the global generator, so pl.seed_everything still makes runs repeatable
            seed = int(torch.randint(2**62, (1,)).item())
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.ranges) * self.n_samples_per_subset * self.repeat

    def __iter__(self):
        g, n = self.generator, self.n_samples_per_subset
        draws = []
        for lo, hi in self.ranges:
            if self.subset_replacement:
                draws.append(torch.randint(lo, hi, (n,), generator=g))
            else:  # without replacement inside the epoch; a subset smaller than n is topped up with repeats
                idx = lo + torch.randperm(hi - lo, generator=g)[:n]
                if len(idx) < n:
                    idx = torch.cat([idx, torch.randint(lo, hi, (n - len(idx),), generator=g)])
                draws.append(idx)
        indices = torch.cat(draws)
        if self.shuffle:
            indices = indices[torch.randperm(len(indices), generator=g)]
        if self.repeat > 1:
            copies = [indices[torch.randperm(len(indices), generator=g)] if self.shuffle else indices
                      for _ in range(self.repeat - 1)]
            indices = torch.cat([indices] + copies)
        assert len(indices) == len(self)
        return iter(indices.tolist())
