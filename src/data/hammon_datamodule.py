from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset
from typing import Dict, List

from src.data.components.hammon_dataset import HammonDataset


class HammonDataModule(LightningDataModule):
    """Example of LightningDataModule for MNIST dataset.

    A DataModule implements 6 key methods:
        def prepare_data(self):
            # things to do on 1 GPU/TPU (not on every GPU/TPU in DDP)
            # download data, pre-process, split, save to disk, etc...
        def setup(self, stage):
            # things to do on every process in DDP
            # load data, set variables, etc...
        def train_dataloader(self):
            # return train dataloader
        def val_dataloader(self):
            # return validation dataloader
        def test_dataloader(self):
            # return test dataloader
        def teardown(self):
            # called on every process in DDP
            # clean up after fit or test

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://lightning.ai/docs/pytorch/latest/data/datamodule.html
    """

    def __init__(
        self,
        data_dir: str,
        target_vars: Dict[str, List[str]],
        batch_size: int = 8,
        num_workers: int = 8,
        pin_memory: bool = True,
        nn_lowres = True,
        static_vars: Dict[str, str] = None,
        crop_size: int = None,
        metadata_file_name: str = 'metadata.csv',
        lr_zarr_fn: str = 'sps35.zarr',
        hr_zarr_fn: str ='mswx_mswep.zarr',
        split: bool = True,
        high_res_only: bool = False,
        reduce_ens: bool = False,
        min_leadtime: int = 0,
        max_leadtime: int = 122,
        ens_member: Optional[int] = None,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def prepare_data(self):
        pass

    def setup(self, stage: Optional[str] = None):
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning with both `trainer.fit()` and `trainer.test()`, so be
        careful not to execute things like random split twice!
        """
        # load and split datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:
            dataset = HammonDataset(self.hparams.data_dir, target_vars=self.hparams.target_vars, nn_lowres=self.hparams.nn_lowres, static_vars=self.hparams.static_vars,
                                    crop_size=self.hparams.crop_size, metadata_file_name=self.hparams.metadata_file_name,
                                    split=self.hparams.split, lr_zarr_fn=self.hparams.lr_zarr_fn, hr_zarr_fn=self.hparams.hr_zarr_fn,
                                    high_res_only=self.hparams.high_res_only, reduce_ens=self.hparams.reduce_ens, min_leadtime=self.hparams.min_leadtime, max_leadtime=self.hparams.max_leadtime,
                                    ens_member=self.hparams.ens_member)
            train_idxs = dataset.metadata[dataset.metadata['dataset']=='train']['idx'].to_list()
            test_idxs = dataset.metadata[dataset.metadata['dataset']=='test']['idx'].to_list()
            val_idxs = dataset.metadata[dataset.metadata['dataset']=='validation']['idx'].to_list()
            # print(test_idxs)
            self.data_train = Subset(dataset, train_idxs)
            self.data_val = Subset(dataset, val_idxs)
            self.data_test = Subset(dataset, test_idxs)

    def train_dataloader(self):
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            multiprocessing_context='spawn',
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            multiprocessing_context='spawn',
            persistent_workers=True
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            multiprocessing_context='spawn',
            persistent_workers=True
        )

    def teardown(self, stage: Optional[str] = None):
        """Clean up after fit or test."""
        pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass
