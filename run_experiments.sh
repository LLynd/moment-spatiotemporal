#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

#MOMENT ZS Linear Stable Spiral, Linear Stable Node, Linear Unstable Spiral, Linear Unstable Node
HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name moment_reconstruction \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node



#MOMENT FT Linear Stable Spiral, Linear Stable Node, Linear Unstable Spiral, Linear Unstable Node
HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node 

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral 

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name finetune_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node




#MOMENT L ZS + GNN B + CONCAT MLP Linear Stable Spiral, Linear Stable Node, Linear Unstable Spiral, Linear Unstable Node
HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node 

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral 

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node



#MOMENT L LORA + GNN B + CONCAT MLP
HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    test_dataloader.dataset.synthetic_params.system_type=stable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True 

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=stable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    test_dataloader.dataset.synthetic_params.system_type=unstable_spiral \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True 

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=10000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=1000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True

HYDRA_FULL_ERROR=1 python src/main.py --config-name train_joined_gcn_moment_reconstruction \
    train_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.num_trajectories=5000 \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    test_dataloader.dataset.synthetic_params.system_type=unstable_node \
    models.networks.moment.freeze_moment=False \
    models.networks.moment.use_lora=True